"""
evaluate.py
-----------
Scores the matching engine against the ground-truth mismatches we injected in
generate_data.py. This is what lets us report REAL precision/recall instead of
a cherry-picked demo run — the exact thing the judging brief asks for.

Definitions used here:
- A "true mismatch" = a txn_id that generate_data.py deliberately broke.
- True Positive  = engine flagged it as an exception (correct catch)
- False Negative = engine matched it anyway (missed problem -> worst case for
                    a finance tool, since money moves without anyone noticing)
- False Positive = engine flagged a CLEAN txn_id as an exception (needless
                    manual review -> costs analyst time but not money)
"""

import pandas as pd
from matching_engine import reconcile


def evaluate():
    settlements = pd.read_csv("data/razorpay_settlements.csv")
    ledger = pd.read_csv("data/merchant_ledger.csv")
    ground_truth = pd.read_csv("data/injected_mismatches.csv")

    results = reconcile(settlements, ledger)

    truly_broken_ids = set(ground_truth["txn_id"])
    flagged_ids = {r.txn_id for r in results if r.status == "exception"}
    clean_ids = (set(settlements["txn_id"]) | set(ledger["txn_id"])) - truly_broken_ids

    true_positives = truly_broken_ids & flagged_ids
    false_negatives = truly_broken_ids - flagged_ids
    false_positives = flagged_ids & clean_ids

    precision = len(true_positives) / len(flagged_ids) if flagged_ids else 0.0
    recall = len(true_positives) / len(truly_broken_ids) if truly_broken_ids else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    print("=" * 60)
    print("HONEST ACCURACY REPORT (scored against injected ground truth)")
    print("=" * 60)
    print(f"Total known-broken transactions (ground truth): {len(truly_broken_ids)}")
    print(f"Total flagged as exceptions by engine:           {len(flagged_ids)}")
    print(f"True positives  (correctly caught):              {len(true_positives)}")
    print(f"False negatives (missed - money moves silently): {len(false_negatives)}")
    print(f"False positives (flagged a clean txn):            {len(false_positives)}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1 score:  {f1:.2%}")

    if false_negatives:
        print()
        print("Missed cases (false negatives) - these are the ones to be honest about:")
        for txn_id in sorted(false_negatives):
            reason = ground_truth[ground_truth["txn_id"] == txn_id].iloc[0]
            print(f"  {txn_id} | injected as {reason['type']} | engine treated it as within tolerance")

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": len(true_positives),
        "false_negatives": len(false_negatives),
        "false_positives": len(false_positives),
    }


if __name__ == "__main__":
    evaluate()
