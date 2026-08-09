import pandas as pd

print("=" * 60)
print("Building ALL Resume-JD Pairs")
print("=" * 60)

# -------------------------------------------------------
# Load datasets
# -------------------------------------------------------

resume_df = pd.read_csv("data/technical_resumes_final.csv")
job_df = pd.read_csv("data/technical_job_descriptions.csv")

print(f"\nTotal Resumes : {len(resume_df)}")
print(f"Total Jobs    : {len(job_df)}")

pairs = []

print("\nGenerating pairs...")

# -------------------------------------------------------
# Cartesian Product
# -------------------------------------------------------

for resume_idx, resume in resume_df.iterrows():

    for job_idx, job in job_df.iterrows():

        pairs.append({

            "resume_id": resume_idx,

            "job_id": job_idx,

            "resume_file": resume["filename"],

            "resume_category": resume["category"],

            "company_name": job["company_name"],

            "position_title": job["position_title"],

            "resume_text": resume["cleaned_text"],

            "job_description": job["cleaned_description"]

        })

pairs_df = pd.DataFrame(pairs)

print("\nDone!")

print(f"\nTotal Pairs : {len(pairs_df)}")

print("\nFirst 5 Rows")

print(
    pairs_df[
        [
            "resume_id",
            "job_id",
            "resume_category",
            "position_title"
        ]
    ].head()
)

pairs_df.to_csv(
    "data/all_resume_jd_pairs.csv",
    index=False
)

print("\nSaved to")
print("data/all_resume_jd_pairs.csv")