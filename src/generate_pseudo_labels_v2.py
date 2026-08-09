import os
import joblib
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

print("=" * 60)
print("Generating High-Confidence Pseudo Labels")
print("=" * 60)

# --------------------------------------------------
# Create Models Folder
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

# --------------------------------------------------
# Load Similarity Features
# --------------------------------------------------

df = pd.read_csv("data/final_similarity_features_v2.csv")

# --------------------------------------------------
# Normalization
# --------------------------------------------------

print("\nNormalizing Similarity Scores...")

tfidf_scaler = MinMaxScaler()
sbert_scaler = MinMaxScaler()
glove_scaler = MinMaxScaler()

df["tfidf_norm"] = tfidf_scaler.fit_transform(
    df[["tfidf_similarity"]]
)

df["sbert_norm"] = sbert_scaler.fit_transform(
    df[["sbert_similarity"]]
)

df["glove_norm"] = glove_scaler.fit_transform(
    df[["glove_similarity"]]
)

# --------------------------------------------------
# Save Scalers
# --------------------------------------------------

joblib.dump(
    tfidf_scaler,
    "models/tfidf_scaler.pkl"
)

joblib.dump(
    sbert_scaler,
    "models/sbert_scaler.pkl"
)

joblib.dump(
    glove_scaler,
    "models/glove_scaler.pkl"
)

print("Saved TF-IDF Scaler")
print("Saved SBERT Scaler")
print("Saved GloVe Scaler")

# --------------------------------------------------
# Hybrid Score
# --------------------------------------------------

df["combined_score"] = (
    0.2 * df["tfidf_norm"] +
    0.5 * df["sbert_norm"] +
    0.3 * df["glove_norm"]
)

print("\nCombined Score Statistics\n")

print(df["combined_score"].describe())

# --------------------------------------------------
# High Confidence Pseudo Labels
# --------------------------------------------------

print("\nGenerating Labels...")

training_rows = []

for resume_id, group in df.groupby("resume_id"):

    group = group.sort_values(
        "combined_score",
        ascending=False
    ).reset_index(drop=True)

    n = len(group)

    top_k = int(0.20 * n)
    bottom_k = int(0.20 * n)

    # -----------------------------
    # Good Fit
    # -----------------------------

    top = group.iloc[:top_k].copy()

    top["label"] = 1

    # -----------------------------
    # No Fit
    # -----------------------------

    bottom = group.iloc[-bottom_k:].copy()

    bottom["label"] = 0

    training_rows.append(top)

    training_rows.append(bottom)

training_df = pd.concat(
    training_rows,
    ignore_index=True
)

# --------------------------------------------------
# Statistics
# --------------------------------------------------

print("\nTraining Samples :", len(training_df))

print("\nLabel Distribution\n")

print(training_df["label"].value_counts())

print("\nTop 5 Samples\n")

print(
    training_df[
        [
            "resume_id",
            "job_id",
            "combined_score",
            "label"
        ]
    ].head()
)

# --------------------------------------------------
# Save Training Dataset
# --------------------------------------------------

training_df.to_csv(
    "data/training_pairs_v2.csv",
    index=False
)

print("\nSaved Training Dataset")

print("data/training_pairs_v2.csv")

print("\nSaved Models")

print("models/tfidf_scaler.pkl")
print("models/sbert_scaler.pkl")
print("models/glove_scaler.pkl")