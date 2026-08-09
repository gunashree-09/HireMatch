import pandas as pd
import numpy as np

from sklearn.metrics import ndcg_score

print("=" * 60)
print("Ranking Evaluation")
print("=" * 60)

# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv("data/training_pairs.csv")

# --------------------------------------------------
# Convert labels to relevance scores
#
# Good Fit = 2
# Potential Fit = 1
# No Fit = 0
# --------------------------------------------------

label_map = {
    "Good Fit": 2,
    "Potential Fit": 1,
    "No Fit": 0
}

df["relevance"] = df["label"].map(label_map)

# --------------------------------------------------
# MRR
# --------------------------------------------------

mrr_scores = []

# --------------------------------------------------
# Precision@10
# --------------------------------------------------

precision_scores = []

# --------------------------------------------------
# NDCG@10
# --------------------------------------------------

ndcg_scores = []

# --------------------------------------------------
# Evaluate resume by resume
# --------------------------------------------------

for resume_id, group in df.groupby("resume_id"):

    # ----------------------------------------
    # Predicted ranking
    # ----------------------------------------

    group = group.sort_values(
        "combined_score",
        ascending=False
    )

    # ----------------------------------------
    # Ground truth
    # ----------------------------------------

    true_rel = group["relevance"].values

    pred_scores = group["combined_score"].values

    # ========================================
    # Precision@10
    # ========================================

    top10 = true_rel[:10]

    relevant = np.sum(top10 >= 1)

    precision_scores.append(
        relevant / 10
    )

    # ========================================
    # MRR
    # ========================================

    rr = 0

    for i, rel in enumerate(top10):

        if rel == 2:

            rr = 1 / (i + 1)

            break

    mrr_scores.append(rr)

    # ========================================
    # NDCG@10
    # ========================================

    ndcg = ndcg_score(
        [true_rel],
        [pred_scores],
        k=10
    )

    ndcg_scores.append(ndcg)

# --------------------------------------------------
# Final Results
# --------------------------------------------------

print("\nResults")
print("-" * 50)

print(f"MRR           : {np.mean(mrr_scores):.4f}")

print(f"Precision@10 : {np.mean(precision_scores):.4f}")

print(f"NDCG@10      : {np.mean(ndcg_scores):.4f}")

# --------------------------------------------------
# Save
# --------------------------------------------------

results = pd.DataFrame({

    "Metric": [

        "MRR",

        "Precision@10",

        "NDCG@10"

    ],

    "Value": [

        np.mean(mrr_scores),

        np.mean(precision_scores),

        np.mean(ndcg_scores)

    ]

})

results.to_csv(
    "results/ranking_metrics.csv",
    index=False
)

print("\nSaved to results/ranking_metrics.csv")