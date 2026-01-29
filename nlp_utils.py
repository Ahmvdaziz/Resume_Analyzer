import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

def train_vectorizer(resume_text, job_text):
    corpus = [resume_text, job_text]
    vectorizer = TfidfVectorizer()
    vectorizer.fit(corpus)

    os.makedirs("model", exist_ok=True)
    joblib.dump(vectorizer, "model/vectorizer.pkl")

def calculate_similarity(resume_text, job_text):
    resume_text = clean_text(resume_text)
    job_text = clean_text(job_text)

    vectorizer = joblib.load("model/vectorizer.pkl")
    vectors = vectorizer.transform([resume_text, job_text])

    similarity = cosine_similarity(vectors[0], vectors[1])
    return round(similarity[0][0] * 100, 2)
