import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("GloVe Similarity (ALL Resume-JD Pairs)")
print("=" * 60)

# -------------------------------------------------------
# Load data
# -------------------------------------------------------

resume_df = pd.read_csv("data/technical_resumes_final.csv")
job_df = pd.read_csv("data/technical_job_descriptions.csv")

pair_df = pd.read_csv("data/all_pairs_sbert.csv")

# -------------------------------------------------------
# Load GloVe
# -------------------------------------------------------

print("\nLoading GloVe vectors...")

embeddings = {}

with open(
    "data/glove/glove.6B.300d.txt",
    encoding="utf8"
) as f:

    for line in f:

        values = line.split()

        word = values[0]

        vector = np.asarray(values[1:], dtype="float32")

        embeddings[word] = vector

print("Loaded", len(embeddings), "word vectors")

# -------------------------------------------------------
# Sentence Embedding
# -------------------------------------------------------

def sentence_embedding(text):

    words = text.split()

    vectors = [
        embeddings[word]
        for word in words
        if word in embeddings
    ]

    if len(vectors) == 0:

        return np.zeros(300)

    return np.mean(vectors, axis=0)

# -------------------------------------------------------
# Resume Embeddings
# -------------------------------------------------------

print("\nComputing resume embeddings...")

resume_embeddings = np.array([
    sentence_embedding(text)
    for text in resume_df["cleaned_text"]
])

# -------------------------------------------------------
# Job Embeddings
# -------------------------------------------------------

print("Computing job embeddings...")

job_embeddings = np.array([
    sentence_embedding(text)
    for text in job_df["cleaned_description"]
])

# -------------------------------------------------------
# Similarity Matrix
# -------------------------------------------------------

print("Computing similarity matrix...")

similarity_matrix = cosine_similarity(
    resume_embeddings,
    job_embeddings
)

print("Matrix Shape :", similarity_matrix.shape)

# -------------------------------------------------------
# Flatten
# -------------------------------------------------------

scores = []

for i in range(similarity_matrix.shape[0]):

    for j in range(similarity_matrix.shape[1]):

        scores.append(similarity_matrix[i][j])

pair_df["glove_similarity"] = scores

print("\nTop 5")

print(
    pair_df[
        [
            "tfidf_similarity",
            "sbert_similarity",
            "glove_similarity"
        ]
    ].head()
)

pair_df.to_csv(
    "data/final_similarity_features_v2.csv",
    index=False
)

print("\nSaved")

print("data/final_similarity_features_v2.csv")