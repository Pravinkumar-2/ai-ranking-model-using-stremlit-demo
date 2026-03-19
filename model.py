from typing import List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def compute_similarity_scores(resume_texts: List[str], job_description: str) -> List[float]:
    """Compute cosine similarity scores between each resume and the job description.

    Parameters
    ----------
    resume_texts:
        A list of already-preprocessed resume texts.
    job_description:
        The raw job description text.

    Returns
    -------
    List[float]
        Cosine similarity scores in the same order as `resume_texts`.
    """

    if not resume_texts:
        return []

    # If the job description is empty/invalid, return zeros.
    if not isinstance(job_description, str) or not job_description.strip():
        return [0.0] * len(resume_texts)

    # Build a combined corpus so TF-IDF uses a shared vocabulary.
    documents = list(resume_texts) + [job_description]

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform(documents)
    except ValueError:
        # This happens when the vocabulary is empty (e.g., all docs are empty).
        return [0.0] * len(resume_texts)

    resume_vectors = tfidf[:-1]
    job_vector = tfidf[-1]

    # Cosine similarity returns a (n_resumes, 1) array
    similarities = cosine_similarity(resume_vectors, job_vector)
    return [float(score) for score in similarities.flatten()]


def build_ranking_dataframe(results: List[dict]) -> pd.DataFrame:
    """Build and sort a rankings DataFrame from the results list."""

    df = pd.DataFrame(results)

    if "Score" in df.columns:
        # Sort by score descending; keep original order for ties.
        df = df.sort_values(by="Score", ascending=False).reset_index(drop=True)

    return df
