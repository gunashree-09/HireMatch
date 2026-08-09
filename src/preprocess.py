import re
import os
import sys
import spacy
import pandas as pd
from tqdm import tqdm

# Add src/ to path so we can import pdf_extractor
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from pdf_extractor import load_resumes_from_folders

# -----------------------------------------------
# CONFIGURATION
# -----------------------------------------------

CATEGORIES_TO_USE = [
    'INFORMATION-TECHNOLOGY',
    'ENGINEERING'
]

BASE_RESUMES_PATH = 'data/resumes'

# -----------------------------------------------
# TECHNICAL KEYWORD FILTER
# A resume must match at least 3 of these to be
# considered technical. This filters out civil,
# mechanical, construction engineering resumes
# that sneak into the ENGINEERING folder.
# -----------------------------------------------
TECHNICAL_KEYWORDS = [
    'python', 'java', 'javascript', 'software', 'developer',
    'programming', 'database', 'sql', 'html', 'css', 'react',
    'machine learning', 'data science', 'algorithm', 'github',
    'linux', 'cloud', 'aws', 'android', 'kotlin', 'flutter',
    'network engineer', 'computer science', 'coding', 'api',
    'backend', 'frontend', 'fullstack', 'full stack', 'devops',
    'cybersecurity', 'information technology', 'data analyst',
    'deep learning', 'neural', 'tensorflow', 'pytorch', 'nlp',
    'kubernetes', 'docker', 'microservices', 'git', 'agile',
    'software engineer', 'web developer', 'systems engineer',
    'c++', 'c#', 'ruby', 'php', 'swift', 'scala', 'golang',
    'typescript', 'mongodb', 'postgresql', 'redis', 'spark',
    'hadoop', 'tableau', 'power bi', 'excel vba', 'selenium',
    'rest api', 'graphql', 'firebase', 'azure', 'gcp',
    'computer vision', 'natural language', 'data pipeline'
]

# -----------------------------------------------
# SKILL NORMALIZATION MAP
# Maps abbreviations to standard forms BEFORE
# cleaning so TF-IDF matches them correctly.
# From Section 8.2 of the research paper.
# -----------------------------------------------
SKILL_MAP = {
    'react.js': 'react',
    'node.js': 'nodejs',
    'vue.js': 'vuejs',
    'express.js': 'express',
    '.net': 'dotnet',
    'scikit-learn': 'scikitlearn',
    'c++': 'cplusplus',
    'c#': 'csharp',
}

ABBR_MAP = {
    'js': 'javascript',
    'ts': 'typescript',
    'ml': 'machinelearning',
    'dl': 'deeplearning',
    'nlp': 'naturallanguageprocessing',
    'ai': 'artificialintelligence',
    'db': 'database',
    'aws': 'aws',
    'gcp': 'gcp',
    'sql': 'sql',
}


# -----------------------------------------------
# STEP 1.5 — TECHNICAL FILTER
# -----------------------------------------------

def is_technical_resume(raw_text):
    """
    Returns True if resume is technical, False if not.

    Why 3 keywords minimum?
    - 1 or 2 matches could be coincidental
      (e.g. a chef resume mentioning "computer")
    - 3+ almost certainly = technical professional
    - Keeps filter lenient enough to not over-filter
    
    This specifically removes:
    - Civil engineering resumes
    - Mechanical engineering resumes  
    - Construction engineering resumes
    - Any non-IT resume in ENGINEERING folder
    """
    text_lower = raw_text.lower()
    matches = sum(1 for kw in TECHNICAL_KEYWORDS if kw in text_lower)
    return matches >= 3


# -----------------------------------------------
# STEP 2 — TEXT NORMALIZATION
# -----------------------------------------------

def normalize_skills(text):
    """
    Replace tech abbreviations with standard full forms.
    Must run BEFORE removing special characters
    because some terms have dots/symbols (react.js, c++).
    """
    # Multi-character terms first
    for term, replacement in SKILL_MAP.items():
        text = text.replace(term, replacement)

    # Single abbreviations — only as whole words
    # \b = word boundary so "js" won't match "json"
    for abbr, full in ABBR_MAP.items():
        text = re.sub(rf'\b{abbr}\b', full, text)

    return text


# -----------------------------------------------
# STEP 3 — FULL CLEANING PIPELINE
# -----------------------------------------------

def clean_text(text):
    """
    Full preprocessing pipeline for one resume.

    Why each step:
    1. Lowercase      → Python == python for model
    2. Normalize      → JS == javascript == JavaScript  
    3. Remove URLs    → noise, hurts matching
    4. Remove emails  → noise, not relevant to skills
    5. Remove phones  → noise
    6. Remove symbols → TF-IDF can't use @, #, !, etc.
    7. Whitespace     → clean up gaps
    8. Lemmatize      → running==run, worked==work
    9. Stopwords      → "the","is","at" add zero value
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Normalize skills — BEFORE removing special chars
    text = normalize_skills(text)

    # 3. Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # 4. Remove emails
    text = re.sub(r'\S+@\S+', '', text)

    # 5. Remove phone numbers
    text = re.sub(r'\b\d{10}\b', '', text)
    text = re.sub(r'\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b', '', text)

    # 6. Remove all special characters — keep only letters + spaces
    text = re.sub(r'[^a-z\s]', ' ', text)

    # 7. Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # 8 + 9. Lemmatize AND remove stopwords using spaCy
    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop    # removes "the", "is", "at", "which"
        and token.is_alpha      # keeps only real words
        and len(token.text) > 2 # skips 1-2 letter noise
    ]

    return ' '.join(tokens)


# -----------------------------------------------
# MAIN PIPELINE
# -----------------------------------------------

def run_preprocessing():
    """
    Complete pipeline:
    1. Extract text from IT + Engineering PDFs
    2. Filter out non-technical resumes
    3. Clean and normalize all text
    4. Remove too-short resumes
    5. Save final dataset to CSV
    """

    print("\n" + "="*50)
    print("HIREMATCH PREPROCESSING PIPELINE")
    print("="*50)

    # -------------------------------------------
    # STEP 1: Extract text from PDFs
    # -------------------------------------------
    print("\nSTEP 1: Extracting text from PDFs...")
    resumes = load_resumes_from_folders(
        BASE_RESUMES_PATH,
        CATEGORIES_TO_USE
    )

    if len(resumes) == 0:
        print("ERROR: No resumes extracted. Check folder path.")
        return None

    df = pd.DataFrame(resumes)
    print(f"\nTotal extracted: {len(df)} resumes")
    print(df['category'].value_counts())

    # -------------------------------------------
    # STEP 1.5: Filter non-technical resumes
    # -------------------------------------------
    print("\nSTEP 1.5: Filtering non-technical resumes...")
    print("(Removing civil, mechanical, construction etc.)")

    before = len(df)
    df['is_technical'] = df['raw_text'].apply(is_technical_resume)

    # Show what's being removed
    removed = df[df['is_technical'] == False]
    kept = df[df['is_technical'] == True]

    print(f"\nRemoved {len(removed)} non-technical resumes")
    print(f"Kept    {len(kept)} technical resumes")

    if len(removed) > 0:
        print(f"\nSample of removed resumes (first 3 filenames):")
        for fname in removed['filename'].head(3).tolist():
            print(f"  - {fname}")

    print(f"\nBreakdown after filtering:")
    print(kept['category'].value_counts())

    df = kept.copy().reset_index(drop=True)

    # -------------------------------------------
    # STEP 2: Clean all resume text
    # -------------------------------------------
    print(f"\nSTEP 2: Cleaning {len(df)} resumes...")
    print("(spaCy lemmatization — takes 5-15 mins, don't close terminal)")

    tqdm.pandas(desc="Cleaning resumes")
    df['cleaned_text'] = df['raw_text'].progress_apply(clean_text)

    # -------------------------------------------
    # STEP 3: Remove resumes too short after cleaning
    # -------------------------------------------
    print("\nSTEP 3: Removing resumes with insufficient text...")
    before = len(df)
    df = df[df['cleaned_text'].str.split().str.len() > 50].copy()
    after = len(df)
    print(f"Removed {before - after} resumes (less than 50 words after cleaning)")

    # -------------------------------------------
    # STEP 4: Save final dataset
    # -------------------------------------------
    df = df.reset_index(drop=True)
    output_path = 'data/cleaned_resumes.csv'

    df[['filename', 'category', 'raw_text', 'cleaned_text']].to_csv(
        output_path, index=False
    )

    # -------------------------------------------
    # FINAL SUMMARY
    # -------------------------------------------
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE")
    print("="*50)
    print(f"Final resume count:    {len(df)}")
    print(f"\nCategory breakdown:")
    print(df['category'].value_counts())
    print(f"\nAvg cleaned text length: "
          f"{df['cleaned_text'].str.split().str.len().mean():.0f} words")
    print(f"Min cleaned text length: "
          f"{df['cleaned_text'].str.split().str.len().min()} words")
    print(f"Max cleaned text length: "
          f"{df['cleaned_text'].str.split().str.len().max()} words")
    print(f"\nSaved to: {output_path}")

    # Show one before/after example
    print("\n--- SAMPLE BEFORE cleaning ---")
    print(df['raw_text'].iloc[0][:400])
    print("\n--- SAMPLE AFTER cleaning ---")
    print(df['cleaned_text'].iloc[0][:400])

    return df


# -----------------------------------------------
# LOAD SPACY — done here so it loads once only
# -----------------------------------------------
print("Loading spaCy model...")
nlp = spacy.load("en_core_web_sm")

if __name__ == '__main__':
    df = run_preprocessing()