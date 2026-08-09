import pandas as pd

df = pd.read_csv("data/resume_dataset2.csv")

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nCategories:")
print(df["Category"].value_counts())

print("\nSample Resume:\n")
print(df["Resume"].iloc[0][:1000])