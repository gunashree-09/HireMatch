import pandas as pd

# Load dataset 2
df = pd.read_csv("data/resume_dataset2.csv")

TECH_CATEGORIES = [
    "Java Developer",
    "Python Developer",
    "Data Science",
    "Database",
    "Testing",
    "Automation Testing",
    "DevOps Engineer",
    "ETL Developer",
    "SAP Developer",
    "Blockchain",
    "Network Security Engineer",
    "Hadoop",
    "DotNet Developer",
    "Web Designing",
    "Business Analyst"
]

tech_df = df[df["Category"].isin(TECH_CATEGORIES)].copy()

print("Original resumes:", len(df))
print("Technical resumes:", len(tech_df))

print("\nTechnical categories:")
print(tech_df["Category"].value_counts())

tech_df.to_csv("data/resume_dataset2_filtered.csv", index=False)

print("\nSaved to data/resume_dataset2_filtered.csv")