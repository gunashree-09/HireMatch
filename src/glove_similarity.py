import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("GloVe Similarity (Optimized)")
print("=" * 60)

EMBEDDING_FILE = "data/glove/glove.6B.300d.txt"

# ----------------------------------------------------
# Load GloVe
# ----------------------------------------------------
embeddings = {}

with open(EMBEDDING_FILE, encoding="utf8") as f:
    for line in f:
        values = line.split()
        word = values[0]
        vector = np.asarray(values[1:], dtype="float32")
        embeddings[word] = vector

print(f"Loaded {len(embeddings)} word vectors")

# ----------------------------------------------------
# Read SBERT output
# ----------------------------------------------------
df = pd.read_csv("data/top_resume_jd_pairs_sbert.csv")

# ----------------------------------------------------
# GloVe document embedding
# ----------------------------------------------------
def document_embedding(text):

    vectors = []

    for word in str(text).split():

        if word in embeddings:
            vectors.append(embeddings[word])

    if len(vectors) == 0:
        return np.zeros(300)

    return np.mean(vectors, axis=0)

# ----------------------------------------------------
# Compute unique resume embeddings
# ----------------------------------------------------
resume_embeddings = {}

unique_resumes = (
    df[["resume_id", "resume_text"]]
    .drop_duplicates()
)

print("Computing resume embeddings...")

for _, row in unique_resumes.iterrows():
    resume_embeddings[row["resume_id"]] = document_embedding(
        row["resume_text"]
    )

# ----------------------------------------------------
# Compute unique JD embeddings
# ----------------------------------------------------
job_embeddings = {}

unique_jobs = (
    df[["job_id", "job_description"]]
    .drop_duplicates()
)

print("Computing job embeddings...")

for _, row in unique_jobs.iterrows():
    job_embeddings[row["job_id"]] = document_embedding(
        row["job_description"]
    )

# ----------------------------------------------------
# Compute similarity for each pair
# ----------------------------------------------------
scores = []

print("Computing similarities...")

for _, row in df.iterrows():

    r = resume_embeddings[row["resume_id"]]
    j = job_embeddings[row["job_id"]]

    score = cosine_similarity(
        r.reshape(1, -1),
        j.reshape(1, -1)
    )[0][0]

    scores.append(score)

df["glove_similarity"] = scores

df.to_csv(
    "data/final_similarity_features.csv",
    index=False
)

print("\nDone!")

print(df[
    [
        "tfidf_similarity",
        "sbert_similarity",
        "glove_similarity"
    ]
].head())