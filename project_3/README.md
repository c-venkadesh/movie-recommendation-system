# Movie Recommendation System

A simple content-based **Movie Recommendation System** built with **Python, SQL (SQLite), Pandas, NumPy, Matplotlib, and Scikit-learn**.

## Project Structure

```text
project_3/
├── data/
│   ├── movies.csv          # Raw movie metadata
│   └── ratings.csv         # Raw user ratings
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
2. Run with default movie (`Inception`):
   ```bash
   python main.py
   ```
3. Run for any movie and count:
   ```bash
   python main.py "Toy Story" 5
   ```
