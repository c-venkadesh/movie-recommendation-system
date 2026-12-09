import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_similarity_matrix(movies_df):
    """Create a cosine similarity matrix from movie content using TF-IDF."""
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(movies_df["content"])
    return cosine_similarity(tfidf_matrix, tfidf_matrix)


def recommend_movies(movies_df, similarity_matrix, movie_title, top_n=5):
    """Return top-N similar movies for a given movie title."""
    movies = movies_df.reset_index(drop=True)
    titles = movies["title"].str.lower()
    query = movie_title.strip().lower()

    # Exact match first, then partial match if needed
    matches = movies.index[titles == query].tolist()
    if not matches:
        matches = movies.index[titles.str.contains(query, regex=False)].tolist()

    if not matches:
        print(f"Movie '{movie_title}' not found in dataset.")
        return None

    idx = matches[0]
    scores = similarity_matrix[idx]

    # Sort descending and skip the movie itself
    sorted_indices = np.argsort(scores)[::-1]
    top_indices = [i for i in sorted_indices if i != idx][:top_n]

    result = movies.loc[
        top_indices, ["title", "genres", "release_year", "avg_rating", "weighted_score"]
    ].copy()
    result["similarity_score"] = np.round(scores[top_indices], 3)
    return result.reset_index(drop=True)
