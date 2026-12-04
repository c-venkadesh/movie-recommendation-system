import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:
    """Content-based movie recommender using TF-IDF and cosine similarity."""

    def __init__(self) -> None:
        self.movies_df: pd.DataFrame | None = None
        self.similarity_matrix: np.ndarray | None = None
        self._title_to_index: dict[str, int] = {}

    def fit(self, movies_df: pd.DataFrame) -> "MovieRecommender":
        """Build the TF-IDF feature matrix and cosine similarity matrix."""
        self.movies_df = movies_df.reset_index(drop=True).copy()

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(self.movies_df["content"])
        self.similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

        self._title_to_index = {
            title.lower(): idx for idx, title in enumerate(self.movies_df["title"])
        }
        return self

    def recommend(self, movie_title: str, top_n: int = 5) -> pd.DataFrame:
        """Return the top-N most similar movies for a given movie title."""
        if self.movies_df is None or self.similarity_matrix is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")

        query = movie_title.strip().lower()
        if query not in self._title_to_index:
            matches = [t for t in self._title_to_index if query in t]
            if not matches:
                raise ValueError(f"Movie '{movie_title}' not found in dataset.")
            query = matches[0]

        idx = self._title_to_index[query]
        scores = self.similarity_matrix[idx]

        # Sort indices by similarity descending, excluding the movie itself
        ranked_indices = np.argsort(scores)[::-1]
        top_indices = [i for i in ranked_indices if i != idx][:top_n]

        results = self.movies_df.iloc[top_indices][
            ["title", "genres", "release_year", "avg_rating", "weighted_score"]
        ].copy()
        results["similarity_score"] = np.round(scores[top_indices], 3)
        return results.reset_index(drop=True)
