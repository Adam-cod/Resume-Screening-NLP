import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Cleaning function
# -----------------------------
def clean_resume_text(text):
    if pd.isna(text):
        return ""

    text = re.sub(r"Ã¢Â€Â¢|Ã¢â‚¬Â¢|â€¢|Â|Ã¢Â€Â–|Ã¢Â€Â“|Ã¢Â€Â—", " ", text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9\+\#\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Resume Screening NLP", layout="wide")
st.title("📄 Resume Screening & Job Matching (NLP)")
st.write("Paste a job description and the app will rank resumes by similarity (TF-IDF + Cosine Similarity).")

# Upload CSV (recommended)
uploaded_file = st.file_uploader("Upload UpdatedResumeDataSet.csv", type=["csv"])

job_description = st.text_area(
    "Paste Job Description Here (e.g., Data Scientist)",
    height=200
)

top_k = st.slider("How many top resumes to show?", min_value=5, max_value=50, value=10)

if uploaded_file is not None and job_description.strip() != "":
    # Load data
    df = pd.read_csv(uploaded_file)

    # Basic checks
    if "Resume" not in df.columns:
        st.error("Your CSV must have a column named 'Resume'.")
        st.stop()

    # Clean resumes + job description
    df["clean_resume"] = df["Resume"].apply(clean_resume_text)
    clean_job = clean_resume_text(job_description)

    # TF-IDF
    all_text = [clean_job] + df["clean_resume"].tolist()
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(all_text)

    # Similarity scores
    scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    df["match_score"] = scores
    df["match_percent"] = (df["match_score"] * 100).round(2)

    # Rank and show
    ranked = df.sort_values("match_score", ascending=False).head(top_k)

    st.subheader("🏆 Top Matching Resumes")
    st.dataframe(ranked[["match_percent", "match_score"] + ([ "Category" ] if "Category" in ranked.columns else [])])

    # Optional: show the resume text for the best match
    st.subheader("🔍 Best Match Resume Preview")
    st.write(ranked.iloc[0]["Resume"][:1500] + "...")
else:
    st.info("Upload the CSV and paste a job description to see ranked resumes.")
