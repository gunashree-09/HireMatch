import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("SBERT Similarity (ALL Resume-JD Pairs)")
print("=" * 60)

# ----------------------------------------------------
# Load data
# ----------------------------------------------------

resume_df = pd.read_csv("data/technical_resumes_final.csv")
job_df = pd.read_csv("data/technical_job_descriptions.csv")

pair_df = pd.read_csv("data/all_pairs_tfidf.csv")

# ----------------------------------------------------
# Load Model
# ----------------------------------------------------

print("\nLoading SBERT model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# ----------------------------------------------------
# Resume Embeddings
# ----------------------------------------------------

print("\nEncoding resumes...")

resume_embeddings = model.encode(
    resume_df["cleaned_text"].tolist(),
    show_progress_bar=True,
    convert_to_numpy=True
)

# ----------------------------------------------------
# Job Embeddings
# ----------------------------------------------------

print("\nEncoding jobs...")

job_embeddings = model.encode(
    job_df["cleaned_description"].tolist(),
    show_progress_bar=True,
    convert_to_numpy=True
)

# ----------------------------------------------------
# Cosine Similarity
# ----------------------------------------------------

print("\nComputing similarity matrix...")

similarity_matrix = cosine_similarity(
    resume_embeddings,
    job_embeddings
)

print("Similarity Matrix :", similarity_matrix.shape)

# ----------------------------------------------------
# Flatten Matrix
# ----------------------------------------------------

scores = []

for i in range(similarity_matrix.shape[0]):
    for j in range(similarity_matrix.shape[1]):
        scores.append(similarity_matrix[i][j])

pair_df["sbert_similarity"] = scores

print("\nTop 5")

print(
    pair_df[
        [
            "resume_id",
            "job_id",
            "tfidf_similarity",
            "sbert_similarity"
        ]
    ].head()
)

pair_df.to_csv(
    "data/all_pairs_sbert.csv",
    index=False
)

print("\nSaved")
print("data/all_pairs_sbert.csv")