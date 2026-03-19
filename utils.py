import re
import string
from typing import List, Optional

import nltk
import pdfplumber

# Ensure NLTK data is downloaded when this module is imported.
# This avoids runtime errors where NLTK resources are missing.
for resource in ["tokenizers/punkt", "tokenizers/punkt_tab", "corpora/stopwords"]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource.split("/")[1])

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


def extract_text_from_pdf(file_obj) -> str:
    """Extract text from a PDF file-like object."""

    text = ""
    try:
        with pdfplumber.open(file_obj) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except Exception as e:
        raise RuntimeError(f"Could not extract text from PDF: {e}")

    return text


def preprocess_text(text: str) -> str:
    """Clean and preprocess text for similarity matching.

    Steps:
    - Lowercase
    - Tokenize
    - Remove stopwords
    - Remove punctuation
    - Rejoin into a cleaned string
    """

    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()

    # Tokenize using NLTK (with fallback if resources are missing)
    try:
        tokens = word_tokenize(text)
    except LookupError:
        # Fallback: simple whitespace tokenization + stripping punctuation
        tokens = re.findall(r"\b\w+\b", text)

    # Build stopword set and punctuation set
    stop_words = set(stopwords.words("english"))
    punctuation = set(string.punctuation)

    cleaned_tokens = [
        token
        for token in tokens
        if token not in stop_words and token not in punctuation and (token.isalpha() or token.isalnum())
    ]

    return " ".join(cleaned_tokens)


def extract_skills(text: str, skills_list: Optional[List[str]] = None) -> List[str]:
    """Extract a set of skills from text using keyword matching."""

    if not text or not isinstance(text, str):
        return []

    # A default list of common skills; can be extended as needed.
    default_skills = [
        "python",
        "java",
        "sql",
        "sql server",
        "postgresql",
        "mysql",
        "machine learning",
        "data analysis",
        "data science",
        "deep learning",
        "nlp",
        "excel",
        "power bi",
        "tableau",
        "aws",
        "azure",
        "gcp",
        "docker",
        "kubernetes",
        "tensorflow",
        "pytorch",
        "scikit-learn",
        "react",
        "javascript",
        "typescript",
        "c++",
        "c#",
        "git",
        "github",
        "linux",
        "bash",
        "rest",
        "api",
    ]

    skills_to_search = skills_list or default_skills
    normalized = text.lower()

    found = []
    for skill in skills_to_search:
        # Use regex to match whole words and word sequences for normal skills,
        # but fall back to substring matching for symbols like C++ or C#.
        if re.search(r"\W", skill):
            # Skill contains non-word characters; use substring match.
            if skill.lower() in normalized:
                found.append(skill)
        else:
            pattern = rf"\b{re.escape(skill)}\b"
            if re.search(pattern, normalized):
                found.append(skill)

    return sorted(set(found))


def extract_experience(text: str) -> str:
    """Extract experience duration (years) from a resume using regex patterns."""

    if not text or not isinstance(text, str):
        return ""

    # Look for patterns like "3 years", "2 yrs", "5+ years", "1.5 years"
    patterns = [
        r"(\d+(?:\.\d+)?)(?:\s*\+?)\s*(?:years|year|yrs|yr)\b",
        r"(\d+)\s*(?:months|month|mos|mo)\b",
    ]

    matches = []
    for pat in patterns:
        for match in re.finditer(pat, text, flags=re.IGNORECASE):
            matches.append(match.group(0).strip())

    # Return the first match as a simple summary (may not be perfect)
    if matches:
        # Prefer year-based matches first.
        year_matches = [m for m in matches if re.search(r"years|year|yrs|yr", m, re.IGNORECASE)]
        return year_matches[0] if year_matches else matches[0]

    return ""
