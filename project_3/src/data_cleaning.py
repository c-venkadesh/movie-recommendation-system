import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def load_and_clean_data(
    movies_path: Path,
    ratings_path: Path,
    sql_path: Path,
    db_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load CSV data into SQLite, clean with SQL and Pandas, and return DataFrames."""
    raw_movies = pd.read_csv(movies_path)
    raw_ratings = pd.read_csv(ratings_path)

    print(f"Raw data loaded -> Movies: {len(raw_movies)} rows, Ratings: {len(raw_ratings)} rows")

    # 1. Load raw tables into SQLite and execute SQL cleaning/aggregation script
    sql_script = sql_path.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        raw_movies.to_sql("raw_movies", conn, if_exists="replace", index=False)
        raw_ratings.to_sql("raw_ratings", conn, if_exists="replace", index=False)
        conn.executescript(sql_script)

        movies_df = pd.read_sql_query("SELECT * FROM movie_summary ORDER BY movie_id;", conn)
        ratings_df = pd.read_sql_query("SELECT * FROM cleaned_ratings;", conn)

    # 2. Additional Pandas & NumPy cleaning and feature engineering
    movies_df["director"] = movies_df["director"].fillna("Unknown")
    movies_df["overview"] = movies_df["overview"].fillna("")
    movies_df["avg_rating"] = movies_df["avg_rating"].fillna(0.0)
    movies_df["rating_count"] = movies_df["rating_count"].fillna(0).astype(int)

    # Compute weighted rating using NumPy: (v / (v + m)) * R + (m / (v + m)) * C
    v = movies_df["rating_count"].to_numpy(dtype=float)
    r = movies_df["avg_rating"].to_numpy(dtype=float)
    c = float(np.mean(r[v > 0])) if np.any(v > 0) else 0.0
    m = float(np.percentile(v, 25)) if len(v) > 0 else 1.0

    movies_df["weighted_score"] = np.round(
        np.where(v > 0, (v / (v + m)) * r + (m / (v + m)) * c, 0.0),
        2,
    )

    # Combined text feature for Scikit-learn content-based filtering
    movies_df["content"] = (
        movies_df["genres"] + " " + movies_df["director"] + " " + movies_df["overview"]
    ).str.lower()

    print(
        f"Cleaned data    -> Movies: {len(movies_df)} rows, Ratings: {len(ratings_df)} rows"
    )
    return movies_df, ratings_df
