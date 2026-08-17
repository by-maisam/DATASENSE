"""
analysis.py
Step 02.

Runs SQL through the repository's connection, loads results into pandas,
and returns summary statistics / group-by breakdowns. A timing decorator
"""

import time
from functools import wraps

import pandas as pd

from db import connection_scope


def timed(func):
    """Print how long an analysis function took to run."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[{func.__name__}] took {elapsed:.4f}s")
        return result

    return wrapper


@timed
def load_dataframe() -> pd.DataFrame:
    """Pull the full movies table into a DataFrame."""
    with connection_scope() as conn:
        return pd.read_sql_query("SELECT * FROM movies", conn)


@timed
def summary_statistics() -> pd.DataFrame:
    """Overall describe() across the numeric columns."""
    df = load_dataframe()
    numeric_cols = ["budget", "revenue", "popularity", "runtime", "vote_average", "vote_count"]
    return df[numeric_cols].describe()


@timed
def genre_breakdown() -> pd.DataFrame:
    """Group-by: average metrics per primary_genre, sorted by count."""
    df = load_dataframe()
    grouped = (
        df.groupby("primary_genre")
        .agg(
            count=("id", "count"),
            avg_budget=("budget", "mean"),
            avg_revenue=("revenue", "mean"),
            avg_rating=("vote_average", "mean"),
            avg_popularity=("popularity", "mean"),
        )
        .sort_values("count", ascending=False)
    )
    return grouped


@timed
def top_movies_by(column: str, n: int = 10, ascending: bool = False) -> pd.DataFrame:
    """Top N movies by any numeric column, e.g. top_movies_by('revenue')."""
    df = load_dataframe()
    if column not in df.columns:
        raise ValueError(f"Unknown column: {column}")
    return df.sort_values(column, ascending=ascending).head(n)[
        ["title", "primary_genre", column]
    ]


if __name__ == "__main__":
    print(summary_statistics())
    print()
    print(genre_breakdown().head(10))
