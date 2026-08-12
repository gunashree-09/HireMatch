import os
import re
import fitz
import pandas as pd


# ============================================================
# Load Skills Database
# ============================================================

SKILLS_FILE = "data/skills_database.csv"

if os.path.exists(SKILLS_FILE):

    skills_df = pd.read_csv(SKILLS_FILE).fillna("")

else:

    skills_df = pd.DataFrame(
        columns=["skill", "aliases", "category", "priority"]
    )

    print("WARNING: skills_database.csv not found")


# ============================================================
# Build Skill -> Aliases Mapping
# ============================================================

SKILL_PATTERNS = {}

for _, row in skills_df.iterrows():

    canonical = row["skill"].strip().lower()

    if not canonical:
        continue

    terms = [canonical]

    aliases = str(row["aliases"]).strip()

    if aliases:
        terms.extend(
            [
                alias.strip().lower()
                for alias in aliases.split(",")
                if alias.strip()
            ]
        )

    SKILL_PATTERNS[canonical] = terms


# ============================================================
# Extract PDF Text
# ============================================================

def extract_pdf_text(file_path):

    text = ""

    try:

        document = fitz.open(file_path)

        for page in document:

            text += page.get_text() + " "

        document.close()

    except Exception as e:

        print("PDF extraction error:", e)

    return text


# ============================================================
# Extract Text
# ============================================================

def extract_text(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":

        return extract_pdf_text(file_path)

    elif extension == ".txt":

        with open(
            file_path,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as file:

            return file.read()

    else:

        raise ValueError(
            "Unsupported file type. Please upload PDF or TXT."
        )


# ============================================================
# Clean Text
# ============================================================

def clean_text(text):

    if not isinstance(text, str):

        return ""

    text = text.lower()

    text = re.sub(
        r"\n",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z0-9+#./ -]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# Extract Skills + Aliases
# ============================================================

def extract_skills(text):

    text = clean_text(text)

    found_skills = []

    for canonical, terms in SKILL_PATTERNS.items():

        for term in terms:

            pattern = (
                r"(?<!\w)"
                + re.escape(term)
                + r"(?!\w)"
            )

            if re.search(pattern, text):

                found_skills.append(canonical)

                break

    return sorted(set(found_skills))


# ============================================================
# Matched Skills
# ============================================================

def get_matched_skills(
    resume_skills,
    jd_skills
):

    return sorted(
        set(resume_skills)
        &
        set(jd_skills)
    )


# ============================================================
# Missing Skills
# ============================================================

def get_missing_skills(
    resume_skills,
    jd_skills
):

    return sorted(
        set(jd_skills)
        -
        set(resume_skills)
    )


# ============================================================
# Skill Match Percentage
# ============================================================

def skill_match_percentage(
    resume_skills,
    jd_skills
):

    if not jd_skills:

        return 0.0

    matched = get_matched_skills(
        resume_skills,
        jd_skills
    )

    return round(
        len(matched)
        /
        len(set(jd_skills))
        *
        100,
        2
    )


# ============================================================
# Candidate Summary
# ============================================================

def generate_candidate_summary(
    matched_skills,
    missing_skills,
    match_score
):

    summary_parts = []

    if match_score >= 85:

        summary_parts.append(
            "Strong overall match for the job description."
        )

    elif match_score >= 70:

        summary_parts.append(
            "Good overall match with some skill gaps."
        )

    else:

        summary_parts.append(
            "Moderate or weak match with several gaps."
        )

    if matched_skills:

        skills = ", ".join(
            matched_skills[:5]
        )

        summary_parts.append(
            f"Strong alignment in {skills}."
        )

    if missing_skills:

        skills = ", ".join(
            missing_skills[:5]
        )

        summary_parts.append(
            f"Missing or insufficient evidence for {skills}."
        )

    return " ".join(summary_parts)