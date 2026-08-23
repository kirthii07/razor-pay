"""
generate_data.py
-----------------
Creates two synthetic CSVs that simulate the real-world reconciliation problem:

1. razorpay_settlements.csv  -> what Razorpay says it paid out to the merchant
2. merchant_ledger.csv       -> what the merchant's own internal books show

Both start from the same underlying set of transactions, then we deliberately
inject mismatches so the matching engine has real work to do. Every injected
mismatch is logged to injected_mismatches.csv so we have ground truth to score
the agent's accuracy against later (this is what lets us report HONEST metrics
instead of a cherry-picked demo).
"""

import random
import csv
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)  # reproducible dataset

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

NUM_TRANSACTIONS = 80  # >50 as required by the track brief
START_DATE = datetime(2026, 8, 1)

STATUSES = ["captured", "captured", "captured", "captured", "refunded"]


def make_base_transactions(n):
    txns = []
    for i in range(n):
        txn_id = f"pay_{100000 + i}"
        amount = round(random.uniform(199, 45999), 2)
        fee_pct = 0.02  # Razorpay standard 2% fee (simplified for demo)
        fee = round(amount * fee_pct, 2)
        date = START_DATE + timedelta(days=random.randint(0, 20))
        status = random.choice(STATUSES)
        txns.append({
            "txn_id": txn_id,
            "amount": amount,
            "fee": fee,
            "net_amount": round(amount - fee, 2),
            "date": date.strftime("%Y-%m-%d"),
            "status": status,
        })
    return txns


def build_settlement_and_ledger(base_txns):
    settlements = []
    ledger = []
    injected = []

    for t in base_txns:
        settlements.append(dict(t))
        ledger.append(dict(t))

    # --- Inject mismatches on a subset of transactions ---
    n = len(base_txns)
    indices = list(range(n))
    random.shuffle(indices)

    # 1. Amount mismatch (rounding / manual entry error) - 6 records
    for idx in indices[0:6]:
        drift = round(random.uniform(0.5, 15.0), 2)
        ledger[idx]["amount"] = round(ledger[idx]["amount"] + drift, 2)
        ledger[idx]["net_amount"] = round(ledger[idx]["amount"] - ledger[idx]["fee"], 2)
        injected.append({"txn_id": ledger[idx]["txn_id"], "type": "amount_mismatch",
                          "detail": f"ledger amount drifted by {drift}"})

    # 2. Missing in ledger (merchant hasn't recorded it yet) - 5 records
    missing_in_ledger_ids = set()
    for idx in indices[6:11]:
        missing_in_ledger_ids.add(ledger[idx]["txn_id"])
        injected.append({"txn_id": ledger[idx]["txn_id"], "type": "missing_in_ledger",
                          "detail": "present in settlement, absent from ledger"})
    ledger = [r for r in ledger if r["txn_id"] not in missing_in_ledger_ids]

    # 3. Missing in settlement (payout not yet processed / delayed) - 5 records
    missing_in_settlement_ids = set()
    for idx in indices[11:16]:
        missing_in_settlement_ids.add(settlements[idx]["txn_id"])
        injected.append({"txn_id": settlements[idx]["txn_id"], "type": "missing_in_settlement",
                          "detail": "present in ledger, absent from settlement"})
    settlements = [r for r in settlements if r["txn_id"] not in missing_in_settlement_ids]

    # 4. Duplicate entry in ledger (double booking) - 4 records
    for idx in indices[16:20]:
        txn_id = base_txns[idx]["txn_id"]
        match = next((r for r in ledger if r["txn_id"] == txn_id), None)
        if match:
            dup_row = dict(match)
            ledger.append(dup_row)
            injected.append({"txn_id": txn_id, "type": "duplicate_in_ledger",
                              "detail": "same transaction booked twice in ledger"})

    # 5. Timing lag (date shifted by a few days - e.g. bank processing delay) - 5 records
    for idx in indices[20:25]:
        shift = random.choice([1, 2, 3])
        d = datetime.strptime(ledger[idx]["date"], "%Y-%m-%d") + timedelta(days=shift)
        ledger[idx]["date"] = d.strftime("%Y-%m-%d")
        injected.append({"txn_id": ledger[idx]["txn_id"], "type": "timing_lag",
                          "detail": f"ledger date shifted by +{shift}d"})

    # 6. Fee discrepancy (merchant recorded a different fee/net amount) - 5 records
    for idx in indices[25:30]:
        wrong_fee = round(ledger[idx]["fee"] + random.uniform(1, 8), 2)
        ledger[idx]["fee"] = wrong_fee
        ledger[idx]["net_amount"] = round(ledger[idx]["amount"] - wrong_fee, 2)
        injected.append({"txn_id": ledger[idx]["txn_id"], "type": "fee_discrepancy",
                          "detail": f"ledger fee recorded as {wrong_fee}"})

    random.shuffle(settlements)
    random.shuffle(ledger)
    return settlements, ledger, injected


def write_csv(rows, path, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    base = make_base_transactions(NUM_TRANSACTIONS)
    settlements, ledger, injected = build_settlement_and_ledger(base)

    fieldnames = ["txn_id", "amount", "fee", "net_amount", "date", "status"]
    write_csv(settlements, DATA_DIR / "razorpay_settlements.csv", fieldnames)
    write_csv(ledger, DATA_DIR / "merchant_ledger.csv", fieldnames)
    write_csv(injected, DATA_DIR / "injected_mismatches.csv", ["txn_id", "type", "detail"])

    print(f"Base transactions: {NUM_TRANSACTIONS}")
    print(f"Settlement rows written: {len(settlements)}")
    print(f"Ledger rows written: {len(ledger)}")
    print(f"Injected mismatch events (ground truth): {len(injected)}")
    print(f"Files written to: {DATA_DIR}")
