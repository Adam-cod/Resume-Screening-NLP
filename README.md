# Resume Screening & Job Matching (NLP)

## Overview
An end-to-end NLP project that ranks resumes against a job description (e.g., Data Scientist).
The system cleans noisy resume text, converts text to vectors using TF-IDF, and calculates similarity using cosine similarity.

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn (TF-IDF, Cosine Similarity)
- Streamlit
- Git & GitHub

## Workflow
1. Load resume dataset (CSV)
2. Clean noisy resume text (remove broken symbols, normalize text)
3. Clean the job description text
4. Convert text to numeric vectors (TF-IDF)
5. Calculate resume-job similarity (cosine similarity)
6. Rank resumes from best match to worst match
7. Show results in a Streamlit dashboard

## System Architecture
User → Streamlit Dashboard → TF-IDF + Cosine Similarity → Ranked Resumes

## App Input
- Upload: UpdatedResumeDataSet.csv
- Paste: Job Description text (Data Scientist or any role)

## Output
- Ranked resumes by match score (%)
- Top K matching candidates displayed in the UI

## How to Run Locally

### Install dependencies
```bash
pip install -r requirements.txt

## Run the app
streamlit run app.py

```
Author

Adam