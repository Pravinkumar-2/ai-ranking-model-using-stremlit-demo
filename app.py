import streamlit as st
import pandas as pd
import logging

from model import compute_similarity_scores, build_ranking_dataframe
from utils import extract_text_from_pdf, extract_skills, extract_experience, preprocess_text

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def main():
    st.set_page_config(page_title="AI Resume Screening System", layout="wide")
    st.title("AI Resume Screening System")
    st.write(
        "Upload resumes (PDF), provide a job description, and get a ranked list of candidates based on resume relevance."
    )

    job_description = st.text_area(
        "Job Description",
        placeholder="Paste the job description here...",
        height=200,
    )

    uploaded_files = st.file_uploader(
        "Upload Resume PDFs",
        type="pdf",
        accept_multiple_files=True,
        help="Upload one or more candidate resumes in PDF format.",
    )

    rank_button = st.button("Rank Candidates")

    if rank_button:
        if not job_description:
            st.error("Please enter a job description before ranking candidates.")
            return

        if not uploaded_files:
            st.error("Please upload at least one PDF resume to rank candidates.")
            return

        with st.spinner("Processing resumes... This may take a moment."):
            results = []
            resume_texts = []
            raw_texts = []
            filenames = []
            progress = st.progress(0)

            # Extract and preprocess all resume texts
            for idx, file in enumerate(uploaded_files, start=1):
                try:
                    raw_text = extract_text_from_pdf(file)
                    if not raw_text.strip():
                        logging.warning("Empty text extracted from %s", file.name)
                        raw_text = ""
                except Exception as e:
                    logging.exception("Failed to extract text from %s", file.name)
                    st.warning(f"Failed to read {file.name}: {e}")
                    raw_text = ""

                clean_text = preprocess_text(raw_text)
                # If cleanup removes everything (e.g., image-only PDF), keep the raw text as fallback.
                if not clean_text and raw_text.strip():
                    clean_text = raw_text
                    logging.warning(
                        "Resume %s produced empty cleaned text; using raw extracted text for scoring.",
                        file.name,
                    )

                resume_texts.append(clean_text)
                raw_texts.append(raw_text)
                filenames.append(file.name)
                progress.progress(int(idx / len(uploaded_files) * 100))

            # Ensure progress bar reaches 100%
            progress.progress(100)

            # Compute similarity scores
            try:
                scores = compute_similarity_scores(resume_texts, job_description)
            except Exception as e:
                logging.exception("Failed to compute similarity scores")
                st.error("An error occurred while comparing resumes to the job description.")
                return

            # Gather extracted info for each resume
            for i, file in enumerate(uploaded_files):
                raw_text = raw_texts[i]
                skills = extract_skills(raw_text)
                experience = extract_experience(raw_text)
                results.append(
                    {
                        "Resume": filenames[i],
                        "Score": scores[i],
                        "Skills": ", ".join(skills) if skills else "N/A",
                        "Experience": experience or "N/A",
                    }
                )

            df = build_ranking_dataframe(results)

        # Display the ranked results
        st.subheader("Candidate Ranking")
        if df.empty:
            st.warning("No valid resume text was found to rank.")
            return

        # Highlight top candidate
        top_candidate = df.iloc[0]
        st.success(
            f"Top candidate: {top_candidate['Resume']} (Score: {top_candidate['Score']:.3f})"
        )

        st.dataframe(df.style.format({"Score": "{:.3f}"}))

        # Export results as CSV
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Ranking as CSV",
            data=csv,
            file_name="candidate_ranking.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
