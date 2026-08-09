import pandas as pd

INPUT_FILE = "data/job_descriptions_raw.csv"
OUTPUT_FILE = "data/technical_job_descriptions_raw.csv"

# Strong technical title keywords
TITLE_KEYWORDS = [
    "software",
    "developer",
    "engineer",
    "programmer",
    "web",
    "frontend",
    "backend",
    "full stack",
    "fullstack",
    "data scientist",
    "data engineer",
    "machine learning",
    "ml engineer",
    "devops",
    "cloud",
    "systems administrator",
    "network",
    "security",
    "cybersecurity",
    "technical support",
    "qa",
    "quality assurance",
    "test engineer",
    "automation",
    "etl",
    "sap",
    "blockchain",
    "android",
    "ios",
    "mobile",
    "react",
    "node",
    "python",
    "java",
    "database",
    "sql"
]

# Secondary description keywords
DESCRIPTION_KEYWORDS = [
    "python",
    "java",
    "javascript",
    "c++",
    "c#",
    "react",
    "angular",
    "node",
    "django",
    "flask",
    "spring",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "linux",
    "git",
    "github",
    "rest api",
    "graphql",
    "machine learning",
    "deep learning",
    "tensorflow",
    "pytorch",
    "nlp",
    "computer vision",
    "software development",
    "backend",
    "frontend",
    "api",
    "programming",
    "coding"
]


EXCLUDE_KEYWORDS = [
    "marketing",
    "sales",
    "retail",
    "warehouse",
    "inventory",
    "executive",
    "assistant",
    "bank",
    "nurse",
    "customer service",
    "recruiter",
    "human resources",
    "hr",
    "finance",
    "accountant",
    "teacher",
    "professor",
    "manager",
    "director"
]

df = pd.read_csv(INPUT_FILE)


def is_technical(row):

    title = str(row["position_title"]).lower()

    # Reject obvious non-technical roles
    if any(word in title for word in EXCLUDE_KEYWORDS):
        return False

    # Keep technical roles
    return any(word in title for word in TITLE_KEYWORDS)


technical_df = df[
    df.apply(is_technical, axis=1)
].copy()

technical_df = technical_df.drop_duplicates(
    subset=["job_description"]
)

technical_df = technical_df.reset_index(drop=True)

technical_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("=" * 60)
print("TECHNICAL JOB FILTER")
print("=" * 60)

print(f"Original jobs : {len(df)}")
print(f"Technical jobs: {len(technical_df)}")

print("\nTop Technical Titles\n")
print(
    technical_df["position_title"]
    .value_counts()
    .head(30)
)

print(f"\nSaved to: {OUTPUT_FILE}")