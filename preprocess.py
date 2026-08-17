"""
preprocess.py
Reads tmdb_5000_movies.csv, parses the JSON `genres` column into a single
`primary_genre` label, collapses rare genres into "Other", and loads the
cleaned rows into SQLite through MovieRepository.

Run directly:
    python preprocess.py
"""

import csv
import json
from collections import Counter
from pathlib import Path

from repository import MovieRepository

DATA_PATH = Path(__file__).parent / "data" / "tmdb_5000_movies.csv"
MIN_GENRE_COUNT = 60  # genres with fewer rows than this collapse into "Other"


def parse_primary_genre(genres_json: str) -> str | None:
    """
    `genres` looks like: [{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]
    Return the first genre name, or None if missing/unparseable.
    """
    if not genres_json:
        return None
    try:
        genres = json.loads(genres_json)
    except (json.JSONDecodeError, TypeError):
        return None
    if not genres:
        return None
    return genres[0].get("name")


def to_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_int(value: str) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def load_raw_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def clean_rows(raw_rows: list[dict]) -> list[dict]:
    """Parse genres, coerce numeric types, collapse rare genre labels."""
    genre_counts = Counter(
        genre for genre in (parse_primary_genre(r.get("genres", "")) for r in raw_rows) if genre
    )
    common_genres = {g for g, n in genre_counts.items() if n >= MIN_GENRE_COUNT}

    cleaned = []
    for r in raw_rows:
        genre = parse_primary_genre(r.get("genres", ""))
        if genre and genre not in common_genres:
            genre = "Other"

        cleaned.append(
            {
                "id": to_int(r.get("id")),
                "title": r.get("title") or r.get("original_title"),
                "overview": r.get("overview") or "",
                "primary_genre": genre,
                "budget": to_float(r.get("budget")),
                "revenue": to_float(r.get("revenue")),
                "popularity": to_float(r.get("popularity")),
                "runtime": to_float(r.get("runtime")),
                "vote_average": to_float(r.get("vote_average")),
                "vote_count": to_int(r.get("vote_count")),
                "release_date": r.get("release_date") or None,
            }
        )

    # drop rows with no id or no usable genre label — noise for the ML step
    return [row for row in cleaned if row["id"] is not None and row["primary_genre"]]


def run(csv_path: Path = DATA_PATH) -> int:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected the TMDB CSV at {csv_path}. "
            "Place tmdb_5000_movies.csv inside the data/ folder."
        )

    raw_rows = load_raw_rows(csv_path)
    rows = clean_rows(raw_rows)

    repo = MovieRepository()
    repo.create_table()
    inserted = repo.insert_many(rows)
    print(f"Loaded {inserted} movies into SQLite ({len(raw_rows) - len(rows)} rows dropped).")
    return inserted


if __name__ == "__main__":
    run()