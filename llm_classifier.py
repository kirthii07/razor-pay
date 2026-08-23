"""
llm_classifier.py
------------------
Adds LLM reasoning ONLY on top of exceptions the rule engine already flagged
with confidence below LLM_CONFIDENCE_THRESHOLD. This keeps cost and latency
low - the rule engine handles the ~90% of cases that are deterministic, and
the LLM is reserved for genuinely ambiguous cases where a plain-English
explanation and a recommended action add real value.

For every such exception, the LLM is asked to return:
  - root_cause: a plain-English best guess at why this happened
  - recommended_action: one of AUTO_RESOLVE / ESCALATE_TO_FINANCE / NEEDS_MERCHANT_INPUT
  - audit_note: a one-line note suitable for an audit trail

Requires ANTHROPIC_API_KEY as an environment variable. If it's not set, this
module degrades gracefully (returns a clear "not evaluated" note) so the rest
of the pipeline still runs end to end without crashing - the demo should never
hard-fail just because a key isn't configured in someone else's environment.
"""

import os
import json
from matching_engine import MatchResult

LLM_CONFIDENCE_THRESHOLD = 0.75
MODEL = "claude-sonnet-4-5"  # swap for whatever the buildathon environment provides

SYSTEM_PROMPT = """You are a financial reconciliation assistant reviewing exceptions \
flagged by a rule-based matching engine between Razorpay settlement records and a \
merchant's internal ledger. For each exception you are given, respond with STRICT JSON \
only, no prose, no markdown fences, in this exact shape:
{"root_cause": "<one sentence, plain English>", \
"recommended_action": "AUTO_RESOLVE" | "ESCALATE_TO_FINANCE" | "NEEDS_MERCHANT_INPUT", \
"audit_note": "<one sentence suitable for a compliance audit trail>"}
Rules:
- AUTO_RESOLVE only if the discrepancy is clearly explainable and low-risk (e.g. tiny \
rounding, well within normal bank processing lag).
- ESCALATE_TO_FINANCE if money is actually missing or mismatched in a way that needs a \
human finance decision.
- NEEDS_MERCHANT_INPUT if the ledger side looks like a merchant-side data entry issue.
- Never invent facts not present in the record. If genuinely unclear, say so and choose \
ESCALATE_TO_FINANCE."""


def _client():
    """Lazily create the Anthropic client so import doesn't fail without a key."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    import anthropic
    return anthropic.Anthropic(api_key=api_key)


def classify_exception(result: MatchResult) -> dict:
    client = _client()
    if client is None:
        return {
            "root_cause": "LLM not evaluated (no ANTHROPIC_API_KEY set in this environment).",
            "recommended_action": "ESCALATE_TO_FINANCE",
            "audit_note": "Rule-engine confidence was below threshold; LLM review was skipped.",
        }

    record_summary = {
        "txn_id": result.txn_id,
        "exception_type": result.exception_type,
        "rule_engine_reason": result.reason,
        "rule_engine_confidence": result.confidence,
        "settlement_row": result.settlement_row,
        "ledger_row": result.ledger_row,
    }

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=300,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(record_summary, default=str)}],
        )
        text = "".join(block.text for block in response.content if hasattr(block, "text"))
        return json.loads(text)
    except Exception as e:  # noqa: BLE001 - demo-grade: never let one bad call kill the run
        return {
            "root_cause": f"LLM call failed: {e}",
            "recommended_action": "ESCALATE_TO_FINANCE",
            "audit_note": "LLM review failed; defaulting to manual escalation for safety.",
        }


def enrich_low_confidence_exceptions(results: list[MatchResult]) -> dict[str, dict]:
    """Returns {txn_id: llm_output} only for exceptions below the confidence threshold."""
    enriched = {}
    for r in results:
        if r.status == "exception" and r.confidence < LLM_CONFIDENCE_THRESHOLD:
            enriched[r.txn_id] = classify_exception(r)
    return enriched


if __name__ == "__main__":
    import pandas as pd
    from matching_engine import reconcile

    settlements = pd.read_csv("data/razorpay_settlements.csv")
    ledger = pd.read_csv("data/merchant_ledger.csv")
    results = reconcile(settlements, ledger)

    low_conf = [r for r in results if r.status == "exception" and r.confidence < LLM_CONFIDENCE_THRESHOLD]
    print(f"{len(low_conf)} exception(s) below confidence threshold {LLM_CONFIDENCE_THRESHOLD} -> sending to LLM")

    enriched = enrich_low_confidence_exceptions(results)
    for txn_id, out in enriched.items():
        print(f"\n{txn_id}:")
        print(json.dumps(out, indent=2))
