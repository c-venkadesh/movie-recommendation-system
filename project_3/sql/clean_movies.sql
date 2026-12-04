-- Clean ratings: keep valid ratings between 0.5 and 5.0 and non-null movie/user IDs
DROP TABLE IF EXISTS cleaned_ratings;
CREATE TABLE cleaned_ratings AS
SELECT DISTINCT
    CAST(user_id AS INTEGER) AS user_id,
    CAST(movie_id AS INTEGER) AS movie_id,
    CAST(rating AS REAL) AS rating,
    rating_year
FROM raw_ratings
WHERE user_id IS NOT NULL
  AND movie_id IS NOT NULL
  AND rating IS NOT NULL
  AND rating BETWEEN 0.5 AND 5.0;

-- Clean movies: trim whitespace, drop rows missing title or genres
DROP TABLE IF EXISTS cleaned_movies;
CREATE TABLE cleaned_movies AS
SELECT DISTINCT
    CAST(movie_id AS INTEGER) AS movie_id,
    TRIM(title) AS title,
    TRIM(genres) AS genres,
    CAST(release_year AS INTEGER) AS release_year,
    TRIM(director) AS director,
    TRIM(overview) AS overview
FROM raw_movies
WHERE movie_id IS NOT NULL
  AND title IS NOT NULL
  AND TRIM(title) != ''
  AND genres IS NOT NULL
  AND TRIM(genres) != '';

-- Aggregate rating statistics per movie
DROP TABLE IF EXISTS movie_summary;
CREATE TABLE movie_summary AS
SELECT
    m.movie_id,
    m.title,
    m.genres,
    m.release_year,
    m.director,
    m.overview,
    COUNT(r.rating) AS rating_count,
    ROUND(AVG(r.rating), 2) AS avg_rating
FROM cleaned_movies m
LEFT JOIN cleaned_ratings r
    ON m.movie_id = r.movie_id
GROUP BY
    m.movie_id,
    m.title,
    m.genres,
    m.release_year,
    m.director,
    m.overview;
