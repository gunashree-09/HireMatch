import os
import joblib
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


# ============================================================
# Paths
# ============================================================

TFIDF_VECTOR_FILE = "models/tfidf_vectorizer.pkl"

# ============================================================
# Load TF-IDF Vectorizer
# ============================================================

print("Loading TF-IDF vectorizer...")

tfidf_vectorizer = joblib.load(
    TFIDF_VECTOR_FILE
)

print("TF-IDF vectorizer loaded")


# ============================================================
# Load SBERT
# ============================================================

print("Loading SBERT model...")

sbert_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("SBERT model loaded")


# ============================================================
# Load GloVe
# ============================================================

print("Loading GloVe vectors...")

GLOVE_FILE = "data/glove/glove.6B.300d.txt"

glove_embeddings = {}

with open(
    GLOVE_FILE,
    encoding="utf8"
) as f:

    for line in f:

        values = line.split()

        word = values[0]

        vector = np.asarray(
            values[1:],
            dtype="float32"
        )

        glove_embeddings[word] = vector

print(
    "Loaded",
    len(glove_embeddings),
    "GloVe vectors"
)


# ============================================================
# TF-IDF Similarity
# ============================================================

def compute_tfidf_similarity(
    resume_text,
    jd_text
):

    resume_vector = tfidf_vectorizer.transform(
        [resume_text]
    )

    jd_vector = tfidf_vectorizer.transform(
        [jd_text]
    )

    score = cosine_similarity(
        resume_vector,
        jd_vector
    )[0][0]

    return float(score)


# ============================================================
# SBERT Similarity
# ============================================================

def compute_sbert_similarity(
    resume_text,
    jd_text
):

    resume_embedding = sbert_model.encode(
        [resume_text],
        convert_to_numpy=True
    )

    jd_embedding = sbert_model.encode(
        [jd_text],
        convert_to_numpy=True
    )

    score = cosine_similarity(
        resume_embedding,
        jd_embedding
    )[0][0]

    return float(score)


# ============================================================
# GloVe Sentence Embedding
# ============================================================

def sentence_embedding(text):

    words = text.split()

    vectors = []

    for word in words:

        if word in glove_embeddings:

            vectors.append(
                glove_embeddings[word]
            )

    if not vectors:

        return np.zeros(300)

    return np.mean(
        vectors,
        axis=0
    )


# ============================================================
# GloVe Similarity
# ============================================================

def compute_glove_similarity(
    resume_text,
    jd_text
):

    resume_embedding = sentence_embedding(
        resume_text
    )

    jd_embedding = sentence_embedding(
        jd_text
    )

    # If either text has no known GloVe words
    if (
        np.linalg.norm(resume_embedding) == 0
        or
        np.linalg.norm(jd_embedding) == 0
    ):

        return 0.0

    score = cosine_similarity(
        [resume_embedding],
        [jd_embedding]
    )[0][0]

    return float(score)


# ============================================================
# Compute All Similarities
# ============================================================

def compute_all_similarities(
    resume_text,
    jd_text
):

    tfidf_score = compute_tfidf_similarity(
        resume_text,
        jd_text
    )

    sbert_score = compute_sbert_similarity(
        resume_text,
        jd_text
    )

    glove_score = compute_glove_similarity(
        resume_text,
        jd_text
    )

    return {

        "tfidf_similarity": tfidf_score,

        "sbert_similarity": sbert_score,

        "glove_similarity": glove_score
    }