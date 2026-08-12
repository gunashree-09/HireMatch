import os
import joblib
import numpy as np
import pandas as pd

from app.similarity import compute_all_similarities

from app.utils import (
    extract_text,
    clean_text,
    extract_skills,
    get_matched_skills,
    get_missing_skills,
    skill_match_percentage,
    generate_candidate_summary
)


# ============================================================
# Load Random Forest
# ============================================================

print("Loading Random Forest...")

rf_model = joblib.load(
    "models/random_forest_v2.pkl"
)

print("Random Forest loaded")


# ============================================================
# Load Scalers
# ============================================================

print("Loading Scalers...")

tfidf_scaler = joblib.load(
    "models/tfidf_scaler.pkl"
)

sbert_scaler = joblib.load(
    "models/sbert_scaler.pkl"
)

glove_scaler = joblib.load(
    "models/glove_scaler.pkl"
)

print("Scalers loaded")


# ============================================================
# Predict One Candidate
# ============================================================

def predict_candidate(
    resume_text,
    jd_text,
    filename="Candidate"
):

    # --------------------------------------------------------
    # Clean text
    # --------------------------------------------------------

    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    # --------------------------------------------------------
    # Similarity scores
    # --------------------------------------------------------

    similarities = compute_all_similarities(
        resume_clean,
        jd_clean
    )

    tfidf_score = similarities["tfidf_similarity"]
    sbert_score = similarities["sbert_similarity"]
    glove_score = similarities["glove_similarity"]

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    tfidf_norm = tfidf_scaler.transform(
        pd.DataFrame(
            [[tfidf_score]],
            columns=["tfidf_similarity"]
        )
    )[0][0]

    sbert_norm = sbert_scaler.transform(
        pd.DataFrame(
            [[sbert_score]],
            columns=["sbert_similarity"]
        )
    )[0][0]

    glove_norm = glove_scaler.transform(
        pd.DataFrame(
            [[glove_score]],
            columns=["glove_similarity"]
        )
    )[0][0]

    # Keep values inside training range
    tfidf_norm = float(
        np.clip(tfidf_norm, 0.0, 1.0)
    )

    sbert_norm = float(
        np.clip(sbert_norm, 0.0, 1.0)
    )

    glove_norm = float(
        np.clip(glove_norm, 0.0, 1.0)
    )

    # --------------------------------------------------------
    # Random Forest prediction
    # --------------------------------------------------------

    features = pd.DataFrame(
        [[
            tfidf_norm,
            sbert_norm,
            glove_norm
        ]],
        columns=[
            "tfidf_norm",
            "sbert_norm",
            "glove_norm"
        ]
    )

    probabilities = rf_model.predict_proba(
        features
    )[0]

    classes = list(
        rf_model.classes_
    )

    if 1 in classes:

        good_fit_index = classes.index(1)

        rf_score = (
            probabilities[good_fit_index] * 100
        )

    else:

        rf_score = 0.0

    rf_score = float(rf_score)

    # --------------------------------------------------------
    # Skill analysis
    # --------------------------------------------------------

    resume_skills = extract_skills(
        resume_clean
    )

    jd_skills = extract_skills(
        jd_clean
    )

    matched_skills = get_matched_skills(
        resume_skills,
        jd_skills
    )

    missing_skills = get_missing_skills(
        resume_skills,
        jd_skills
    )

    skill_percentage = skill_match_percentage(
        resume_skills,
        jd_skills
    )

    # --------------------------------------------------------
    # Recruiter-facing score
    # --------------------------------------------------------

    semantic_score = (
        np.clip(sbert_score, 0.0, 1.0) * 100
    )

    final_match_score = (
        0.60 * rf_score
        +
        0.25 * semantic_score
        +
        0.15 * skill_percentage
    )

    final_match_score = round(
        float(
            np.clip(
                final_match_score,
                0,
                100
            )
        ),
        2
    )

    # --------------------------------------------------------
    # Fit label based on FINAL score
    # --------------------------------------------------------

    if final_match_score >= 90:

      fit_label = "Highly Recommended"

    elif final_match_score >= 75:

       fit_label = "Good Fit"

    elif final_match_score >= 55:

       fit_label = "Potential Fit"

    else:

       fit_label = "No Fit"

    # --------------------------------------------------------
    # Candidate summary
    # --------------------------------------------------------

    summary = generate_candidate_summary(
        matched_skills,
        missing_skills,
        final_match_score
    )

    # --------------------------------------------------------
    # Return result
    # --------------------------------------------------------

    return {

        "filename": filename,

        # Recruiter-facing score
        "match_score": final_match_score,

        # Raw ML score for transparency
        "rf_score": round(
            rf_score,
            2
        ),

        "semantic_score": round(
            semantic_score,
            2
        ),

        "fit_label": fit_label,

        "tfidf_score": round(
            tfidf_score,
            4
        ),

        "sbert_score": round(
            sbert_score,
            4
        ),

        "glove_score": round(
            glove_score,
            4
        ),

        "tfidf_normalized": round(
            tfidf_norm,
            4
        ),

        "sbert_normalized": round(
            sbert_norm,
            4
        ),

        "glove_normalized": round(
            glove_norm,
            4
        ),

        "matched_skills": matched_skills,

        "missing_skills": missing_skills,

        "skill_match_percentage": skill_percentage,

        "summary": summary
    }


# ============================================================
# Rank Multiple Candidates
# ============================================================

def rank_candidates(
    jd_text,
    resume_paths,
    top_k=10
):

    results = []

    for resume_path in resume_paths:

        print(
            f"\nProcessing: "
            f"{os.path.basename(resume_path)}"
        )

        try:

            resume_text = extract_text(
                resume_path
            )

            result = predict_candidate(
                resume_text,
                jd_text,
                filename=os.path.basename(
                    resume_path
                )
            )

            results.append(result)

        except Exception as e:

            print(
                f"Error processing "
                f"{resume_path}: {e}"
            )

    # --------------------------------------------------------
    # Rank using final recruiter-facing score
    # --------------------------------------------------------

    results.sort(
        key=lambda x: x["match_score"],
        reverse=True
    )

    # --------------------------------------------------------
    # Assign rank
    # --------------------------------------------------------

    for index, result in enumerate(
        results,
        start=1
    ):

        result["rank"] = index

    return results[:top_k]