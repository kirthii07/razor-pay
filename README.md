# Settlement Reconciliation Agent

**Track:** AI Finance Controller — Razorpay AI Buildathon 2026

An agent that reconciles Razorpay settlement records against a merchant's internal
ledger, classifies every mismatch by type, and reports an honest match rate and
exception list — including the cases it could not auto-resolve.

## Problem

A merchant's internal ledger and Razorpay's settlement records should agree, but in
practice they drift: rounding differences, delayed bank processing, duplicate
bookings, missed entries, fee miscalculations. Someone on the finance team currently
reconciles this by hand. This agent closes that loop.

## Architecture

```
generate_data.py          matching_engine.py           llm_classifier.py
┌─────────────────┐       ┌──────────────────────┐     ┌───────────────────────┐
│ Synthetic        │──┬──▶│ Pass 1: exact match   │     │ Only called for       │
│ settlement CSV   │  │   │ Pass 2: fuzzy match   │     │ exceptions with       │
│ + ledger CSV     │  │   │  (amount/date/fee     │────▶│ confidence < 0.75.    │
│ + ground-truth   │  │   │   tolerance bands)    │     │ Returns root cause +  │
│ mismatch log     │  │   │ Pass 3: classify      │     │ recommended action +  │
└─────────────────┘  │   │  leftovers by type    │     │ audit note (JSON).    │
                      │   └──────────┬────────────┘     │ Degrades gracefully   │
                      │              │                   │ with no API key.      │
                      │              ▼                   └───────────┬───────────┘
                      │   ┌──────────────────────┐                   │
                      │   │ summarize()           │                   │
                      │   │ match rate, exception  │◀─────────────────┘
                      │   │ breakdown, confidence  │
                      │   └──────────┬────────────┘
                      │              │
                      │              ▼
                      │   ┌──────────────────────┐
                      └──▶│ evaluate.py            │
                          │ scores engine output   │
                          │ against ground truth:  │
                          │ precision / recall / F1│
                          └──────────┬────────────┘
                                     │
                                     ▼
                          ┌──────────────────────┐
                          │ app.py (Streamlit)    │
                          │ dashboard: tables,    │
                          │ metrics, exception     │
                          │ list, LLM review UI    │
                          └──────────────────────┘
```

**Design decision:** the rule engine (deterministic, auditable) handles matching
first. The LLM is only invoked for the minority of exceptions the rule engine is
genuinely unsure about (confidence < 0.75) — it adds plain-English root-cause
reasoning and a recommended action (auto-resolve / escalate to finance / needs
merchant input), rather than doing the matching itself. This keeps the core
money-matching logic explainable and cheap, and reserves the LLM for judgment calls.

## Exception types detected

| Type | Meaning |
|---|---|
| `amount_mismatch` | Settlement and ledger amounts differ beyond tolerance |
| `fee_discrepancy` | Fee recorded differs beyond tolerance |
| `timing_lag` | Dates differ by more than the allowed processing-lag window |
| `missing_in_ledger` | Present in settlement, never booked in the ledger |
| `missing_in_settlement` | Present in ledger, payout not yet in settlement |
| `duplicate_in_ledger` | Same transaction booked more than once |

## Honest accuracy (scored against injected ground truth)

Run `python3 evaluate.py` to reproduce. On the included synthetic dataset (80 base
transactions, 28 deliberately broken):

- **Precision: 100%** — every exception the engine raised was a real problem (zero
  false positives in this run).
- **Recall: 82.1%** — it caught 23 of 28 injected issues.
- **F1: 90.2%**
- **The 5 misses are disclosed, not hidden** — all 5 were small timing/amount drifts
  that fell inside the tolerance bands (e.g. a 1-day date shift, a ₹0.64 amount
  drift). That's a tolerance-tuning trade-off, not a silent failure: tightening
  `DATE_TOLERANCE_DAYS` or `AMOUNT_TOLERANCE` in `matching_engine.py` would catch
  them, at the cost of more false positives on genuinely clean transactions.

These numbers come from `evaluate.py` comparing engine output against the
ground-truth log `data/injected_mismatches.csv`, not from manual inspection.

## Setup

```bash
pip install -r requirements.txt

# 1. Generate synthetic data (reproducible, seeded)
python3 generate_data.py

# 2. Run the matching engine standalone
python3 -c "
import pandas as pd
from matching_engine import reconcile, summarize
s = pd.read_csv('data/razorpay_settlements.csv')
l = pd.read_csv('data/merchant_ledger.csv')
print(summarize(reconcile(s, l)))
"

# 3. Score against ground truth
python3 evaluate.py

# 4. (Optional) enable LLM review of ambiguous exceptions
export ANTHROPIC_API_KEY=sk-ant-...

# 5. Launch the dashboard
streamlit run app.py
```

## What this does NOT do (scope, stated honestly)

- Does not connect to a live Razorpay account or real bank feeds — uses synthetic
  CSVs by design, per the track brief ("50+ record batch of synthetic data").
- Tolerance bands (`AMOUNT_TOLERANCE`, `DATE_TOLERANCE_DAYS`, `FEE_TOLERANCE` in
  `matching_engine.py`) are illustrative starting points, not tuned against real
  production data.
- The LLM step recommends an action; it does not execute anything (no auto-refunds,
  no auto-corrections) — kept read-only/advisory for this demo.

## Files

- `generate_data.py` — synthetic settlement + ledger data with injected mismatches
- `matching_engine.py` — exact + fuzzy matching, exception classification
- `llm_classifier.py` — LLM reasoning for low-confidence exceptions (graceful
  fallback without an API key)
- `evaluate.py` — precision/recall/F1 against ground truth
- `app.py` — Streamlit dashboard
