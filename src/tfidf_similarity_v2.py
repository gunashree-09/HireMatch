import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("TF-IDF Similarity (ALL Resume-JD Pairs)")
print("=" * 60)

# ---------------------------------------------------
# Load datasets
# ---------------------------------------------------

resume_df = pd.read_csv("data/technical_resumes_final.csv")
job_df = pd.read_csv("data/technical_job_descriptions.csv")

# ---------------------------------------------------
# Create Models Folder
# ---------------------------------------------------

os.makedirs("models", exist_ok=True)

# ---------------------------------------------------
# TF-IDF
# ---------------------------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

print("\nBuilding TF-IDF Vocabulary...")

all_documents = (
    resume_df["cleaned_text"].tolist()
    +
    job_df["cleaned_description"].tolist()
)

vectorizer.fit(all_documents)

print("Vocabulary Size :", len(vectorizer.vocabulary_))

# ---------------------------------------------------
# Save TF-IDF Vectorizer
# ---------------------------------------------------

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

print("Saved TF-IDF Vectorizer")

# ---------------------------------------------------
# Resume Vectors
# ---------------------------------------------------

resume_vectors = vectorizer.transform(
    resume_df["cleaned_text"]
)

# ---------------------------------------------------
# Job Vectors
# ---------------------------------------------------

job_vectors = vectorizer.transform(
    job_df["cleaned_description"]
)

print("\nResume Matrix :", resume_vectors.shape)
print("Job Matrix    :", job_vectors.shape)

# ---------------------------------------------------
# Similarity Matrix
# ---------------------------------------------------

print("\nComputing Cosine Similarity...")

similarity_matrix = cosine_similarity(
    resume_vectors,
    job_vectors
)

print("Similarity Matrix :", similarity_matrix.shape)

# ---------------------------------------------------
# Convert Matrix to DataFrame
# ---------------------------------------------------

rows = []

for i in range(len(resume_df)):

    for j in range(len(job_df)):

        rows.append({

            "resume_id": i,

            "job_id": j,

            "resume_category": resume_df.loc[i, "category"],

            "company_name": job_df.loc[j, "company_name"],

            "position_title": job_df.loc[j, "position_title"],

            "resume_text": resume_df.loc[i, "cleaned_text"],

            "job_description": job_df.loc[j, "cleaned_description"],

            "tfidf_similarity": similarity_matrix[i][j]

        })

final_df = pd.DataFrame(rows)

print("\nTotal Resume-JD Pairs :", len(final_df))

print("\nTop 5")

print(
    final_df[
        [
            "resume_id",
            "job_id",
            "tfidf_similarity"
        ]
    ].head()
)

# ---------------------------------------------------
# Save
# ---------------------------------------------------

final_df.to_csv(
    "data/all_pairs_tfidf.csv",
    index=False
)

print("\nSaved Similarity File")
print("data/all_pairs_tfidf.csv")

print("\nSaved Vectorizer")
print("models/tfidf_vectorizer.pkl")