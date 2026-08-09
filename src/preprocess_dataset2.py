import os
import sys
import pandas as pd
from tqdm import tqdm

# Import clean_text() from your existing preprocessing file
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

INPUT_FILE = "data/csv_technical_resumes_raw.csv"
OUTPUT_FILE = "data/csv_technical_resumes_cleaned.csv"


def preprocess_dataset2():

    print("=" * 60)
    print("PREPROCESSING DATASET 2")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    print(f"\nLoaded {len(df)} resumes")

    # Rename columns to match Dataset 1
    df = df.rename(columns={
        "Category": "category",
        "Resume": "raw_text"
    })

    # Create filename column
    df["filename"] = [
        f"dataset2_{i+1:03d}.txt"
        for i in range(len(df))
    ]

    print("\nCleaning resumes...")

    tqdm.pandas(desc="Cleaning")
    df["cleaned_text"] = df["raw_text"].progress_apply(clean_text)

    print("\nRemoving short resumes (<50 words)...")

    before = len(df)

    df = df[
        df["cleaned_text"].str.split().str.len() > 50
    ].copy()

    after = len(df)

    print(f"Removed {before-after} resumes")
    print(f"Remaining {after} resumes")

    df = df.reset_index(drop=True)

    df = df[
        [
            "filename",
            "category",
            "raw_text",
            "cleaned_text"
        ]
    ]

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved to:", OUTPUT_FILE)

    print("\nCategory breakdown:")
    print(df["category"].value_counts())

    return df


if __name__ == "__main__":
    preprocess_dataset2()