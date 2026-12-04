from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save cleanly
import matplotlib.pyplot as plt
import pandas as pd


def plot_rating_trends(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Create and save Matplotlib visualizations of movie rating trends."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_path = output_dir / "rating_trends.png"

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Movie Rating Trends & Overview", fontsize=14, fontweight="bold")

    # 1. Distribution of user ratings
    axes[0].hist(ratings_df["rating"], bins=9, color="#4C78A8", edgecolor="white")
    axes[0].set_title("Rating Distribution")
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Number of Ratings")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # 2. Average rating trend by rating year
    yearly_trend = (
        ratings_df.groupby("rating_year")["rating"]
        .mean()
        .reset_index()
        .sort_values("rating_year")
    )
    axes[1].plot(
        yearly_trend["rating_year"],
        yearly_trend["rating"],
        marker="o",
        color="#F58518",
        linewidth=2,
    )
    axes[1].set_title("Average Rating Over Time")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Average Rating")
    axes[1].set_ylim(2.5, 5.0)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 3. Top genres by average movie rating
    exploded = movies_df.assign(genre=movies_df["genres"].str.split()).explode("genre")
    genre_stats = (
        exploded.groupby("genre")["avg_rating"]
        .mean()
        .sort_values(ascending=True)
        .tail(8)
    )
    axes[2].barh(genre_stats.index, genre_stats.values, color="#54A24B")
    axes[2].set_title("Top Genres by Avg Rating")
    axes[2].set_xlabel("Average Rating")
    axes[2].set_xlim(0, 5.0)
    axes[2].grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(f"Saved rating trends chart -> {chart_path}")
    return chart_path
