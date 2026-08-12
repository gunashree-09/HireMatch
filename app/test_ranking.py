from app.predictor import rank_candidates


jd = """
We are looking for a Python Backend Developer.

Required skills:
Python, SQL, REST API, Docker, AWS.

Preferred:
Machine Learning, Kubernetes, Git.

The candidate should have experience building backend
applications and APIs.
"""


# ------------------------------------------------------------
# For now we will use text files as test resumes
# ------------------------------------------------------------

resume_files = [
    "app/test_resume_1.txt",
    "app/test_resume_2.txt",
    "app/test_resume_3.txt"
]


results = rank_candidates(
    jd_text=jd,
    resume_paths=resume_files,
    top_k=3
)


print("\n")
print("=" * 70)
print("HIRMATCH - CANDIDATE RANKING")
print("=" * 70)


for candidate in results:

    print("\n" + "-" * 70)

    print(
        f"Rank           : #{candidate['rank']}"
    )

    print(
        f"Candidate      : {candidate['filename']}"
    )

    print(
        f"Match Score    : {candidate['match_score']}%"
    )

    print(
        f"Fit             : {candidate['fit_label']}"
    )

    print(
        f"Skill Coverage : "
        f"{candidate['skill_match_percentage']}%"
    )

    print(
        f"Matched Skills : "
        f"{', '.join(candidate['matched_skills'])}"
    )

    print(
        f"Missing Skills : "
        f"{', '.join(candidate['missing_skills'])}"
    )

    print(
        f"Summary        : "
        f"{candidate['summary']}"
    )