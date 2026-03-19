# AI Resume Screening and Candidate Ranking System

A simple end-to-end Python project that allows HR teams to upload multiple resumes (PDFs), input a job description, and automatically rank candidates based on relevance using NLP and machine learning.

---

## ✅ Features

- Upload multiple PDF resumes
- Extract text from PDFs using `pdfplumber`
- Preprocess text (lowercase, tokenization, stopword & punctuation removal)
- Convert text into TF-IDF vectors
- Compare resumes against job description using cosine similarity
- Rank candidates by relevance score
- Extract skills and experience using simple NLP/regex
- Streamlit UI with a download button for results

---

## 🧰 Project Structure

```
resume_project/
│
├── app.py          # Streamlit UI
├── model.py        # Similarity + ranking logic
├── utils.py        # PDF/text extraction and preprocessing
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

> If you see NLTK data missing errors, the project automatically downloads required datasets on the first run.

### 2) Run the app

```bash
streamlit run app.py
```

Open the browser at the URL printed in the terminal (usually `http://localhost:8501`).

---

## 🧪 Example Workflow

1. Paste the job description into the text box.
2. Upload multiple resume PDFs.
3. Click **Rank Candidates**.
4. Review the ranked list, top candidate, extracted skills, and experience.
5. Download the results as a CSV file.

---

## 🔍 What It Does Under the Hood

- All resumes are converted into cleaned text.
- TF-IDF is computed for resumes + job description to ensure they share the same feature space.
- Cosine similarity measures relevance.
- Skills and experience are extracted via keyword matching and regex.

---

## ✅ Future Improvements

- Improve skill extraction using Named Entity Recognition (NER)
- Add BERT/transformer embedding model for smarter matching
- Support resume uploads in DOCX or plaintext
- Add session caching for faster repeated runs
- Add user authentication + history tracking

---

## 📄 Notes

- This project is designed to be beginner-friendly and easy to extend.
- It is intended as a demo/prototype for resume screening and can be improved for production use.
