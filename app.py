from flask import Flask, render_template, request
from nlp_utils import train_vectorizer, calculate_similarity

app = Flask(__name__)

with open("data/job_description.txt") as f:
    job_description = f.read()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    resume_text = request.form["resume"]

    train_vectorizer(resume_text, job_description)
    match = calculate_similarity(resume_text, job_description)

    return render_template("result.html", match=match)

if __name__ == "__main__":
    app.run(debug=True)
