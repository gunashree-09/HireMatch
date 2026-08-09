import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import ndcg_score

print("=" * 60)
print("Ranking Evaluation (V2)")
print("=" * 60)

# -------------------------------------------------------
# Load model
# -------------------------------------------------------

model = joblib.load("models/random_forest_v2.pkl")

# -------------------------------------------------------
# Load ALL pairs
# -------------------------------------------------------

df = pd.read_csv("data/final_similarity_features_v2.csv")

# -------------------------------------------------------
# Normalize
# -------------------------------------------------------

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

df["tfidf_norm"] = scaler.fit_transform(df[["tfidf_similarity"]])
df["sbert_norm"] = scaler.fit_transform(df[["sbert_similarity"]])
df["glove_norm"] = scaler.fit_transform(df[["glove_similarity"]])

# -------------------------------------------------------
# Hybrid score (only for creating ground-truth labels)
# -------------------------------------------------------

df["combined_score"] = (
    0.2 * df["tfidf_norm"] +
    0.5 * df["sbert_norm"] +
    0.3 * df["glove_norm"]
)

# -------------------------------------------------------
# Ground Truth Labels
# -------------------------------------------------------

df["label"] = 0

for resume_id, group in df.groupby("resume_id"):

    threshold = group["combined_score"].quantile(0.80)

    idx = group[group["combined_score"] >= threshold].index

    df.loc[idx, "label"] = 1

# -------------------------------------------------------
# Predict probabilities
# -------------------------------------------------------

X = df[
    [
        "tfidf_norm",
        "sbert_norm",
        "glove_norm"
    ]
]

df["pred_score"] = model.predict_proba(X)[:, 1]

# -------------------------------------------------------
# Ranking Metrics
# -------------------------------------------------------

mrr = []
precision10 = []
recall10 = []
ndcg10 = []

for resume_id, group in df.groupby("resume_id"):

    group = group.sort_values(
        "pred_score",
        ascending=False
    )

    truth = group["label"].values

    scores = group["pred_score"].values

    # -----------------------
    # MRR
    # -----------------------

    rr = 0

    for rank, rel in enumerate(truth, start=1):

        if rel == 1:

            rr = 1 / rank

            break

    mrr.append(rr)

    # -----------------------
    # Precision@10
    # -----------------------

    top10 = truth[:10]

    precision10.append(top10.sum() / 10)

    # -----------------------
    # Recall@10
    # -----------------------

    total_rel = truth.sum()

    if total_rel == 0:

        recall10.append(0)

    else:

        recall10.append(top10.sum() / total_rel)

    # -----------------------
    # NDCG@10
    # -----------------------

    ndcg10.append(

        ndcg_score(

            [truth],

            [scores],

            k=10

        )

    )

print("\nResults")

print("-" * 50)

print(f"MRR          : {np.mean(mrr):.4f}")

print(f"Precision@10 : {np.mean(precision10):.4f}")

print(f"Recall@10    : {np.mean(recall10):.4f}")

print(f"NDCG@10      : {np.mean(ndcg10):.4f}")

results = pd.DataFrame({

    "MRR":[np.mean(mrr)],

    "Precision@10":[np.mean(precision10)],

    "Recall@10":[np.mean(recall10)],

    "NDCG@10":[np.mean(ndcg10)]

})

results.to_csv(

    "results/ranking_metrics_v2.csv",

    index=False

)

print("\nSaved")

print("results/ranking_metrics_v2.csv")