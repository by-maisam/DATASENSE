"""
search.py
Step 04.

Offline natural-language layer. Builds a TF-IDF index over the `overview`
column and exposes ask(query) which returns the top matching rows by
cosine similarity. No external API, no network calls, no keys — everything
runs locally through scikit-learn.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from analysis import load_dataframe

INDEX_PATH = Path(__file__).parent / "models" / "tfidf_index.joblib"


class SemanticSearch:
    """Wraps a fitted TfidfVectorizer + matrix over movie overviews."""

    def __init__(self):
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.df: pd.DataFrame | None = None

    def build(self) -> "SemanticSearch":
        df = load_dataframe()
        df = df.dropna(subset=["overview"])
        df = df[df["overview"].str.strip() != ""]

        vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
        matrix = vectorizer.fit_transform(df["overview"])

        self.vectorizer = vectorizer
        self.matrix = matrix
        self.df = df.reset_index(drop=True)
        return self

    def save(self) -> None:
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"vectorizer": self.vectorizer, "matrix": self.matrix, "df": self.df}, INDEX_PATH
        )

    def load(self) -> "SemanticSearch":
        if not INDEX_PATH.exists():
            raise FileNotFoundError(f"No TF-IDF index at {INDEX_PATH}. Call build() and save() first.")
        payload = joblib.load(INDEX_PATH)
        self.vectorizer = payload["vectorizer"]
        self.matrix = payload["matrix"]
        self.df = payload["df"]
        return self

    def ask(self, query: str, top_n: int = 5) -> pd.DataFrame:
        """Return the top_n rows whose overview best matches the query."""
        if self.vectorizer is None:
            raise RuntimeError("Index not built/loaded. Call build() or load() first.")

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()

        top_indices = scores.argsort()[::-1][:top_n]
        results = self.df.iloc[top_indices][["title", "primary_genre", "overview"]].copy()
        results["score"] = scores[top_indices]
        return results.reset_index(drop=True)


def build_and_save_index() -> SemanticSearch:
    engine = SemanticSearch().build()
    engine.save()
    return engine


if __name__ == "__main__":
    engine = build_and_save_index()
    for question in [
        "a lone survivor stranded in space",
        "a heist that goes wrong",
        "a young wizard at a magical school",
    ]:
        print(f"\nQ: {question}")
        print(engine.ask(question, top_n=3).to_string(index=False))
