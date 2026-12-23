
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Job Matching Engine",
    page_icon="💼",
    layout="wide"
)

jobs = pd.DataFrame([
    {
        "job_id": "J001",
        "title": "AI ML Engineer",
        "company": "TechCorp",
        "skills": "python machine learning tensorflow nlp deep learning"
    },
    {
        "job_id": "J002",
        "title": "Data Scientist",
        "company": "DataWorks",
        "skills": "python sql statistics pandas machine learning"
    },
    {
        "job_id": "J003",
        "title": "Full Stack Developer",
        "company": "WebSolutions",
        "skills": "javascript react html css python sql"
    },
    {
        "job_id": "J004",
        "title": "DevOps Engineer",
        "company": "CloudOps",
        "skills": "aws docker kubernetes python linux"
    }
])

candidates = pd.DataFrame([
    {"name": "Arun", "skills": "python machine learning nlp pandas"},
    {"name": "Priya", "skills": "python sql statistics pandas"},
    {"name": "Kumar", "skills": "javascript react html css"},
    {"name": "Divya", "skills": "python deep learning tensorflow nlp"}
])

st.title("💼 AI Job Matching Engine")
st.write("AI-powered Job Recommendation and Candidate Ranking System")

st.sidebar.header("Candidate Profile")

candidate_skills = st.sidebar.text_area(
    "Enter your skills",
    "python machine learning nlp pandas"
)

tab1, tab2, tab3 = st.tabs([
    "Job Matching",
    "Skill Gap Analysis",
    "Candidate Ranking"
])

with tab1:
    st.header("Job Recommendations")

    texts = jobs["skills"].tolist() + [candidate_skills]

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts)

    scores = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    )[0]

    results = jobs.copy()
    results["Match Score (%)"] = (scores * 100).round(2)

    results = results.sort_values(
        "Match Score (%)",
        ascending=False
    )

    st.dataframe(results, hide_index=True)

with tab2:
    st.header("Skill Gap Analysis")

    selected_job = st.selectbox(
        "Select a Job",
        jobs["title"]
    )

    required = set(
        jobs[jobs["title"] == selected_job]
        .iloc[0]["skills"].split()
    )

    candidate = set(candidate_skills.lower().split())

    matched = required & candidate
    missing = required - candidate

    col1, col2 = st.columns(2)

    col1.metric("Matched Skills", len(matched))
    col2.metric("Missing Skills", len(missing))

    st.write("✅ Matched Skills:", ", ".join(sorted(matched)))
    st.write("📚 Skills to Learn:", ", ".join(sorted(missing)))

with tab3:
    st.header("Candidate Ranking")

    selected_job = st.selectbox(
        "Choose Job for Candidate Ranking",
        jobs["title"],
        key="ranking_job"
    )

    job_skills = jobs[
        jobs["title"] == selected_job
    ].iloc[0]["skills"]

    all_texts = [job_skills] + candidates["skills"].tolist()

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(all_texts)

    scores = cosine_similarity(
        vectors[0:1],
        vectors[1:]
    )[0]

    ranking = candidates.copy()
    ranking["Match Score (%)"] = (scores * 100).round(2)

    ranking = ranking.sort_values(
        "Match Score (%)",
        ascending=False
    )

    ranking.insert(
        0,
        "Rank",
        range(1, len(ranking) + 1)
    )

    st.dataframe(ranking, hide_index=True)
