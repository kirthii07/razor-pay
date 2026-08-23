"""
matching_engine.py
-------------------
Rule-based reconciliation core.

Pass 1 (exact match):  txn_id + amount + date all match exactly -> MATCHED
Pass 2 (fuzzy match):  txn_id matches but amount/date/fee are within tolerance
                       -> MATCHED, but flagged with a lower confidence score
Pass 3 (unmatched):    everything left over gets classified into an
                       exception type with a human-readable reason.

This module has NO LLM calls in it on purpose — it's the deterministic,
auditable first pass. The LLM (llm_classifier.py) only gets involved for the
genuinely ambiguous leftovers, which keeps the system cheap, fast, and
explainable for the 90%+ of cases that don't need it.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import pandas as pd

AMOUNT_TOLERANCE = 1.0   # ₹1 - treat as rounding noise
DATE_TOLERANCE_DAYS = 2  # bank/settlement processing lag we consider "normal"
FEE_TOLERANCE = 0.5      # ₹0.50 fee rounding tolerance


@dataclass
class MatchResult:
    txn_id: str
    status: str                     # "matched" | "exception"
    exception_type: Optional[str] = None
    confidence: float = 1.0
    reason: str = ""
    settlement_row: Optional[dict] = None
    ledger_row: Optional[dict] = None


def _to_date(s):
    return datetime.strptime(s, "%Y-%m-%d")


def reconcile(settlements_df: pd.DataFrame, ledger_df: pd.DataFrame) -> list[MatchResult]:
    results: list[MatchResult] = []

    settlement_by_id = {row["txn_id"]: row for _, row in settlements_df.iterrows()}
    ledger_rows_by_id: dict[str, list[dict]] = {}
    for _, row in ledger_df.iterrows():
        ledger_rows_by_id.setdefault(row["txn_id"], []).append(row.to_dict())

    matched_ledger_ids = set()

    # --- Pass 1 & 2: walk every settlement record, try to find its ledger counterpart ---
    for txn_id, s_row in settlement_by_id.items():
        candidates = ledger_rows_by_id.get(txn_id, [])

        if len(candidates) == 0:
            results.append(MatchResult(
                txn_id=txn_id, status="exception", exception_type="missing_in_ledger",
                confidence=1.0, reason="Transaction exists in settlement but has no corresponding ledger entry.",
                settlement_row=s_row.to_dict(), ledger_row=None,
            ))
            continue

        if len(candidates) > 1:
            # duplicate booking in the ledger
            results.append(MatchResult(
                txn_id=txn_id, status="exception", exception_type="duplicate_in_ledger",
                confidence=1.0,
                reason=f"Ledger has {len(candidates)} entries for this txn_id; expected 1.",
                settlement_row=s_row.to_dict(), ledger_row=candidates[0],
            ))
            matched_ledger_ids.add(txn_id)
            continue

        l_row = candidates[0]
        matched_ledger_ids.add(txn_id)

        amount_diff = round(abs(s_row["amount"] - l_row["amount"]), 2)
        fee_diff = round(abs(s_row["fee"] - l_row["fee"]), 2)
        date_diff = abs((_to_date(s_row["date"]) - _to_date(l_row["date"])).days)

        if amount_diff == 0 and fee_diff == 0 and date_diff == 0:
            results.append(MatchResult(
                txn_id=txn_id, status="matched", confidence=1.0,
                reason="Exact match on amount, fee, and date.",
                settlement_row=s_row.to_dict(), ledger_row=l_row,
            ))
            continue

        # Not an exact match -> figure out WHY, in priority order
        if amount_diff > AMOUNT_TOLERANCE:
            results.append(MatchResult(
                txn_id=txn_id, status="exception", exception_type="amount_mismatch",
                confidence=round(max(0.3, 1 - amount_diff / max(s_row["amount"], 1)), 2),
                reason=f"Settlement amount ₹{s_row['amount']} vs ledger ₹{l_row['amount']} (diff ₹{amount_diff}).",
                settlement_row=s_row.to_dict(), ledger_row=l_row,
            ))
        elif fee_diff > FEE_TOLERANCE:
            results.append(MatchResult(
                txn_id=txn_id, status="exception", exception_type="fee_discrepancy",
                confidence=0.7,
                reason=f"Settlement fee ₹{s_row['fee']} vs ledger fee ₹{l_row['fee']} (diff ₹{fee_diff}).",
                settlement_row=s_row.to_dict(), ledger_row=l_row,
            ))
        elif date_diff > DATE_TOLERANCE_DAYS:
            results.append(MatchResult(
                txn_id=txn_id, status="exception", exception_type="timing_lag",
                confidence=0.6,
                reason=f"Date differs by {date_diff} days (settlement {s_row['date']} vs ledger {l_row['date']}), beyond the {DATE_TOLERANCE_DAYS}-day tolerance.",
                settlement_row=s_row.to_dict(), ledger_row=l_row,
            ))
        else:
            # within tolerance on everything -> fuzzy matched, but log the drift
            results.append(MatchResult(
                txn_id=txn_id, status="matched", confidence=0.85,
                reason=f"Matched within tolerance (amount diff ₹{amount_diff}, date diff {date_diff}d, fee diff ₹{fee_diff}).",
                settlement_row=s_row.to_dict(), ledger_row=l_row,
            ))

    # --- Pass 3: anything left in the ledger that was never claimed by a settlement row ---
    for txn_id, rows in ledger_rows_by_id.items():
        if txn_id not in matched_ledger_ids:
            for l_row in rows:
                results.append(MatchResult(
                    txn_id=txn_id, status="exception", exception_type="missing_in_settlement",
                    confidence=1.0,
                    reason="Transaction exists in ledger but has no corresponding settlement entry.",
                    settlement_row=None, ledger_row=l_row,
                ))

    return results


def summarize(results: list[MatchResult]) -> dict:
    total = len(results)
    matched = [r for r in results if r.status == "matched"]
    exceptions = [r for r in results if r.status == "exception"]

    by_type: dict[str, int] = {}
    for r in exceptions:
        by_type[r.exception_type] = by_type.get(r.exception_type, 0) + 1

    return {
        "total_records": total,
        "matched": len(matched),
        "exceptions": len(exceptions),
        "match_rate_pct": round(100 * len(matched) / total, 2) if total else 0.0,
        "exceptions_by_type": by_type,
        "avg_confidence_on_matched": round(
            sum(r.confidence for r in matched) / len(matched), 3
        ) if matched else 0.0,
    }
