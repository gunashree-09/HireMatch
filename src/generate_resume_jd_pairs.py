import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------
# Load datasets
# ---------------------------------------------------

resumes = pd.read_csv("data/technical_resumes_final.csv")
jobs = pd.read_csv("data/technical_job_descriptions.csv")

# ---------------------------------------------------
# Combine text for TF-IDF
# ---------------------------------------------------

resume_texts = resumes["cleaned_text"].fillna("").tolist()
job_texts = jobs["cleaned_description"].fillna("").tolist()

all_documents = resume_texts + job_texts

# ---------------------------------------------------
# TF-IDF Vectorization
# ---------------------------------------------------

print("=" * 60)
print("Building TF-IDF vectors...")
print("=" * 60)

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english"
)

tfidf_matrix = vectorizer.fit_transform(all_documents)

resume_vectors = tfidf_matrix[:len(resumes)]
job_vectors = tfidf_matrix[len(resumes):]

# ---------------------------------------------------
# Similarity Matrix
# ---------------------------------------------------

print("\nComputing cosine similarities...")

similarity_matrix = cosine_similarity(
    resume_vectors,
    job_vectors
)

print("Similarity matrix shape:", similarity_matrix.shape)

# ---------------------------------------------------
# Generate Top-K pairs
# ---------------------------------------------------

TOP_K = 10

pairs = []

for resume_idx in range(len(resumes)):

    similarities = similarity_matrix[resume_idx]

    top_indices = similarities.argsort()[::-1][:TOP_K]

    for rank, job_idx in enumerate(top_indices):

        pairs.append({

            "resume_id": resume_idx,

            "job_id": job_idx,

            "resume_category":
                resumes.iloc[resume_idx]["category"],

            "position_title":
                jobs.iloc[job_idx]["position_title"],

            "company_name":
                jobs.iloc[job_idx]["company_name"],

            "resume_text":
                resumes.iloc[resume_idx]["cleaned_text"],

            "job_description":
                jobs.iloc[job_idx]["cleaned_description"],

            "tfidf_similarity":
                similarities[job_idx],

            "rank":
                rank + 1

        })

pairs = pd.DataFrame(pairs)

pairs.to_csv(
    "data/top_resume_jd_pairs.csv",
    index=False
)

print("\nSaved to data/top_resume_jd_pairs.csv")

print("\nTotal pairs:", len(pairs))

print("\nTop 10 rows\n")
print(
    pairs[
        [
            "resume_category",
            "position_title",
            "tfidf_similarity",
            "rank"
        ]
    ].head(10)
)