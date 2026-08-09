# HireMatch — Hybrid ML Resume Screening System

A implementation of a hybrid ensemble resume-job matching system
combining TF-IDF, SBERT, GloVe, and Random Forest with pseudo-labeling.


> An AI-powered Resume Screening & Candidate Ranking System for Recruiters.

HireMatch AI is an intelligent Applicant Tracking System (ATS) that automates resume screening by ranking candidates against a given Job Description using a hybrid similarity approach and a Random Forest classifier.

---

## Features

- Upload a Job Description and multiple resumes
- AI-based candidate ranking
- Hybrid similarity using:
  - TF-IDF (Keyword Matching)
  - SBERT (Semantic Matching)
  - GloVe (Contextual Similarity)
- High-confidence pseudo-label generation
- Random Forest based candidate classification
- Skill extraction and gap analysis
- Recruiter-friendly candidate summaries
- Top-K candidate recommendations

---

## Tech Stack

**Backend**
- Python
- Flask
- Scikit-learn

**Machine Learning**
- TF-IDF
- Sentence-BERT (SBERT)
- GloVe Embeddings
- Random Forest Classifier

**Libraries**
- Pandas
- NumPy
- PyMuPDF
- Joblib
- Sentence Transformers

---

## Project Workflow

```
Recruiter
      │
      ▼
Upload Job Description
      │
Upload Multiple Resumes
      │
      ▼
Resume Parsing
      │
      ▼
Text Preprocessing
      │
      ▼
TF-IDF
SBERT
GloVe
      │
      ▼
Feature Normalization
      │
      ▼
Random Forest Classifier
      │
      ▼
Candidate Ranking
      │
      ▼
Top-K Recommendations
```

---

## Model Pipeline

- Generated **24,738 Resume–Job pairs**
- Computed:
  - TF-IDF similarity
  - SBERT cosine similarity
  - GloVe cosine similarity
- Normalized similarity features
- Generated high-confidence pseudo-labels
- Trained Random Forest classifier
- Ranked candidates using prediction probabilities

---

## Evaluation

| Metric | Score |
|---------|-------|
| Accuracy | **93.37%** |
| Precision | **95.21%** |
| Recall | **91.33%** |
| F1 Score | **93.23%** |
| MRR | **0.8996** |
| Precision@10 | **0.8538** |
| NDCG@10 | **0.8594** |

---

## Project Structure

```
HireMatch/
│
├── app/
│   ├── app.py
│   ├── predictor.py
│   ├── similarity.py
│   ├── skills.py
│   ├── utils.py
│   ├── templates/
│   └── static/
│
├── data/
│
├── models/
│
├── results/
│
├── src/
│
└── README.md
```

---

## Future Improvements

- Live Job Portal Integration
- LLM-powered Resume Feedback
- Resume Comparison Dashboard
- Candidate Recommendation Explanation
- Recruiter Analytics Dashboard
- PDF/Excel Report Generation

---

## Author

**Gunashree H K**

Information Science Engineering Student  
BMS College of Engineering
