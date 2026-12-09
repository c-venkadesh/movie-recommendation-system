import sqlite3

import numpy as np
import pandas as pd


def load_and_clean_data(movies_path, ratings_path, sql_path, db_path):
    """Load raw CSVs into SQLite, clean with SQL and Pandas, and return DataFrames."""
    raw_movies = pd.read_csv(movies_path)
    raw_ratings = pd.read_csv(ratings_path)

    print(f"Raw movies: {len(raw_movies)}, Raw ratings: {len(raw_ratings)}")

    # Read and run the SQL cleaning script
    with open(sql_path, "r", encoding="utf-8") as f:
        sql_script = f.read()

    conn = sqlite3.connect(db_path)
    raw_movies.to_sql("raw_movies", conn, if_exists="replace", index=False)
    raw_ratings.to_sql("raw_ratings", conn, if_exists="replace", index=False)
    conn.executescript(sql_script)

    movies_df = pd.read_sql_query("SELECT * FROM movie_summary ORDER BY movie_id;", conn)
    ratings_df = pd.read_sql_query("SELECT * FROM cleaned_ratings;", conn)
    conn.close()

    # Fill missing values in Pandas
    movies_df["director"] = movies_df["director"].fillna("Unknown")
    movies_df["overview"] = movies_df["overview"].fillna("")
    movies_df["avg_rating"] = movies_df["avg_rating"].fillna(0.0)
    movies_df["rating_count"] = movies_df["rating_count"].fillna(0).astype(int)

    # Calculate IMDb-style weighted score using NumPy
    counts = movies_df["rating_count"].to_numpy(dtype=float)
    avgs = movies_df["avg_rating"].to_numpy(dtype=float)

    rated = counts > 0
    mean_rating = np.mean(avgs[rated]) if np.any(rated) else 0.0
    min_votes = np.percentile(counts, 25) if len(counts) > 0 else 1.0

    movies_df["weighted_score"] = np.round(
        np.where(
            rated,
            (counts / (counts + min_votes)) * avgs + (min_votes / (counts + min_votes)) * mean_rating,
            0.0,
        ),
        2,
    )

    # Combine text fields for content-based similarity
    movies_df["content"] = (
        movies_df["genres"] + " " + movies_df["director"] + " " + movies_df["overview"]
    ).str.lower()

    print(f"Cleaned movies: {len(movies_df)}, Cleaned ratings: {len(ratings_df)}")
    return movies_df, ratings_df
