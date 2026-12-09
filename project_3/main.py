import os
import sys

from src.data_cleaning import load_and_clean_data
from src.recommender import build_similarity_matrix, recommend_movies
from src.visualizations import plot_rating_trends


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MOVIES_CSV = os.path.join(BASE_DIR, "data", "movies.csv")
RATINGS_CSV = os.path.join(BASE_DIR, "data", "ratings.csv")
SQL_FILE = os.path.join(BASE_DIR, "sql", "clean_movies.sql")
DB_FILE = os.path.join(BASE_DIR, "data", "movies.db")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def main():
    movie_name = sys.argv[1] if len(sys.argv) > 1 else "Inception"
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    # Clean data with SQL and Pandas
    movies_df, ratings_df = load_and_clean_data(MOVIES_CSV, RATINGS_CSV, SQL_FILE, DB_FILE)

    # Save rating trend charts
    plot_rating_trends(movies_df, ratings_df, OUTPUT_DIR)

    # Build similarity matrix and get top-N recommendations
    similarity_matrix = build_similarity_matrix(movies_df)
    recommendations = recommend_movies(movies_df, similarity_matrix, movie_name, top_n=top_n)

    if recommendations is not None:
        print(f"\nTop {top_n} recommendations for '{movie_name}':")
        print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()
