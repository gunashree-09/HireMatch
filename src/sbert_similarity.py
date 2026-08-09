import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("SBERT Similarity")
print("=" * 60)

df = pd.read_csv("data/top_resume_jd_pairs.csv")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("\nEncoding resumes...")

resume_embeddings = model.encode(
    df["resume_text"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("\nEncoding job descriptions...")

job_embeddings = model.encode(
    df["job_description"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("\nComputing cosine similarity...")

scores = []

for r, j in zip(resume_embeddings, job_embeddings):

    score = cosine_similarity(
        r.reshape(1, -1),
        j.reshape(1, -1)
    )[0][0]

    scores.append(score)

df["sbert_similarity"] = scores

df.to_csv(
    "data/top_resume_jd_pairs_sbert.csv",
    index=False
)

print("\nSaved.")

print(df[["tfidf_similarity",
          "sbert_similarity"]].head())