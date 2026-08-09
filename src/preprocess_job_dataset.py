import os
import sys
import pandas as pd
from tqdm import tqdm

# Import the same cleaning function used for resumes
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

INPUT_FILE = "data/technical_job_descriptions_raw.csv"
OUTPUT_FILE = "data/technical_job_descriptions.csv"


def preprocess_jobs():

    print("=" * 60)
    print("PREPROCESSING TECHNICAL JOB DESCRIPTIONS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    print(f"\nLoaded {len(df)} job descriptions")

    # Rename columns
    df = df.rename(columns={
        "job_description": "raw_description"
    })

    print("\nCleaning job descriptions...")

    tqdm.pandas(desc="Cleaning")
    df["cleaned_description"] = (
        df["raw_description"]
        .progress_apply(clean_text)
    )

    print("\nRemoving very short job descriptions...")

    before = len(df)

    df = df[
        df["cleaned_description"]
        .str.split()
        .str.len() > 50
    ].copy()

    after = len(df)

    print(f"Removed {before-after} descriptions")
    print(f"Remaining {after} descriptions")

    df = df.reset_index(drop=True)

    columns = [
        "company_name",
        "position_title",
        "raw_description",
        "cleaned_description"
    ]

    df = df[columns]

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved to:", OUTPUT_FILE)

    print("\nTop Positions:\n")
    print(df["position_title"].value_counts().head(20))

    return df


if __name__ == "__main__":
    preprocess_jobs()