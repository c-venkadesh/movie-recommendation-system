import argparse
from pathlib import Path

from src.data_cleaning import load_and_clean_data
from src.recommender import MovieRecommender
from src.visualizations import plot_rating_trends


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SQL_PATH = BASE_DIR / "sql" / "clean_movies.sql"
OUTPUT_DIR = BASE_DIR / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Content-Based Movie Recommendation System")
    parser.add_argument("--movie", type=str, default="Inception", help="Movie title to match")
    parser.add_argument("--top-n", type=int, default=5, help="Number of recommendations")
    args = parser.parse_args()

    # Step 1: Clean movie & rating data using SQL and Pandas
    movies_df, ratings_df = load_and_clean_data(
        movies_path=DATA_DIR / "movies.csv",
        ratings_path=DATA_DIR / "ratings.csv",
        sql_path=SQL_PATH,
        db_path=DATA_DIR / "movies.db",
    )

    # Step 2: Visualize rating trends with Matplotlib
    plot_rating_trends(movies_df, ratings_df, OUTPUT_DIR)

    # Step 3: Build Scikit-learn content-based recommender and show top-N results
    recommender = MovieRecommender().fit(movies_df)

    print(f"\nTop {args.top_n} recommendations for '{args.movie}':")
    recommendations = recommender.recommend(args.movie, top_n=args.top_n)
    print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()
