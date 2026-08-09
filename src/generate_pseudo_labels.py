import pandas as pd
from sklearn.preprocessing import MinMaxScaler

print("=" * 60)
print("Generating Pseudo Labels")
print("=" * 60)

# -------------------------------------------------------
# Load similarity features
# -------------------------------------------------------

df = pd.read_csv("data/final_similarity_features.csv")

# -------------------------------------------------------
# Normalize similarity scores
# -------------------------------------------------------

scaler = MinMaxScaler()

df[["tfidf_norm", "sbert_norm", "glove_norm"]] = scaler.fit_transform(
    df[["tfidf_similarity", "sbert_similarity", "glove_similarity"]]
)

print("\nNormalized Feature Statistics")
print(df[["tfidf_norm", "sbert_norm", "glove_norm"]].describe())

# -------------------------------------------------------
# Compute weighted score
# -------------------------------------------------------

df["combined_score"] = (
    0.20 * df["tfidf_norm"]
    + 0.50 * df["sbert_norm"]
    + 0.30 * df["glove_norm"]
)

print("\nCombined Score Statistics")
print(df["combined_score"].describe())

# -------------------------------------------------------
# Generate labels per resume
# -------------------------------------------------------

all_rows = []

for resume_id in sorted(df["resume_id"].unique()):

    temp = df[df["resume_id"] == resume_id].copy()

    # Highest score first
    temp = temp.sort_values(
        by="combined_score",
        ascending=False
    ).reset_index(drop=True)

    # Percentiles for THIS resume
    p33 = temp["combined_score"].quantile(0.33)
    p67 = temp["combined_score"].quantile(0.67)

    labels = []

    for score in temp["combined_score"]:

        if score >= p67:
            labels.append("Good Fit")

        elif score >= p33:
            labels.append("Potential Fit")

        else:
            labels.append("No Fit")

    temp["label"] = labels
    temp["rank"] = range(1, len(temp) + 1)

    temp["p33_threshold"] = p33
    temp["p67_threshold"] = p67

    all_rows.append(temp)

# -------------------------------------------------------
# Merge all resumes
# -------------------------------------------------------

final_df = pd.concat(all_rows, ignore_index=True)

# -------------------------------------------------------
# Save
# -------------------------------------------------------

output_path = "data/training_pairs.csv"

final_df.to_csv(output_path, index=False)

# -------------------------------------------------------
# Results
# -------------------------------------------------------

print("\nLabel Distribution")
print(final_df["label"].value_counts())

print("\nFirst 15 Rows")

print(
    final_df[
        [
            "resume_id",
            "job_id",
            "combined_score",
            "rank",
            "label",
            "p33_threshold",
            "p67_threshold",
        ]
    ].head(30)
)

print("\nExample Resume 0")

resume0 = final_df[final_df["resume_id"] == 0]

print(
    resume0[
        [
            "job_id",
            "combined_score",
            "rank",
            "label",
        ]
    ]
)

print(f"\nSaved to {output_path}")