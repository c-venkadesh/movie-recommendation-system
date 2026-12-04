# Movie Recommendation System

A simple, clean content-based **Movie Recommendation System** built with **Python, SQL (SQLite), Pandas, NumPy, Matplotlib, and Scikit-learn**.

## Project Structure

```text
project_3/
├── data/
│   ├── movies.csv          # Raw movie metadata (with intentional dirty rows)
│   └── ratings.csv         # Raw user ratings (with intentional dirty rows)
├── sql/
│   └── clean_movies.sql    # SQL queries to clean and aggregate movie ratings
├── src/
│   ├── data_cleaning.py    # SQLite + Pandas + NumPy cleaning & weighted scores
│   ├── visualizations.py   # Matplotlib rating trend charts
│   └── recommender.py      # Scikit-learn TF-IDF + Cosine Similarity engine
├── outputs/
│   └── rating_trends.png   # Generated visualization dashboard
├── main.py                 # Entry point running the full pipeline
└── requirements.txt        # Python dependencies
```

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   python main.py
   ```
3. Get recommendations for a specific movie:
   ```bash
   python main.py --movie "Toy Story" --top-n 5
   ```
