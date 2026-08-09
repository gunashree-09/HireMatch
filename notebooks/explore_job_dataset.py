from datasets import load_dataset
import pandas as pd

dataset = load_dataset("jacob-hugging-face/job-descriptions")

df = dataset["train"].to_pandas()

print("=" * 60)
print("Shape")
print(df.shape)

print("\nColumns")
print(df.columns.tolist())

print("\nMissing values")
print(df.isnull().sum())

print("\nDuplicate rows")
print(df.duplicated().sum())

print("\nSample rows")
print(df.head())

print("\nTop Job Titles")
print(df["position_title"].value_counts().head(30))

df.to_csv("data/job_descriptions_raw.csv", index=False)

print("\nSaved to data/job_descriptions_raw.csv")