"""
repository.py
Step 01 + Step 05.

MovieRepository is the ONLY place in the project that talks to SQLite
directly. Every statement uses '?' placeholders and a parameter tuple —
never an f-string or .format() call built from user input.
"""

import re
import sqlite3
from typing import Any, Generator, Iterable

from db import with_connection

# Columns stored in the normalized `movies` table.
COLUMNS = [
    "id",
    "title",
    "overview",
    "primary_genre",
    "budget",
    "revenue",
    "popularity",
    "runtime",
    "vote_average",
    "vote_count",
    "release_date",
]

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS movies (
    id            INTEGER PRIMARY KEY,
    title         TEXT NOT NULL,
    overview      TEXT,
    primary_genre TEXT,
    budget        REAL,
    revenue       REAL,
    popularity    REAL,
    runtime       REAL,
    vote_average  REAL,
    vote_count    INTEGER,
    release_date  TEXT
)
"""

# Recognises simple natural-language comparison filters, e.g.
#   "budget > 1000000"      -> ("budget", ">", "1000000")
#   "vote_average >= 7.5"   -> ("vote_average", ">=", "7.5")
#   "release_date < 2010-01-01"
_NATURAL_FILTER_RE = re.compile(
    r"^\s*(?P<field>[a-zA-Z_]+)\s*(?P<op>>=|<=|>|<|=)\s*(?P<value>.+?)\s*$"
)

_ALLOWED_OPS = {">", "<", ">=", "<=", "="}


class MovieRepository:
    """Repository layer around the `movies` table."""

    def __init__(self, db_path=None):
        self.db_path = db_path

    # ---------------------------------------------------------------
    # Step 01: schema + ingestion
    # ---------------------------------------------------------------
    @with_connection
    def create_table(self, conn: sqlite3.Connection = None) -> None:
        conn.execute(CREATE_TABLE_SQL)

    @with_connection
    def insert_many(self, rows: Iterable[dict], conn: sqlite3.Connection = None) -> int:
        """
        Bulk insert. `rows` is an iterable of dicts keyed by COLUMNS.
        Uses executemany with '?' placeholders only.
        """
        placeholders = ", ".join(["?"] * len(COLUMNS))
        col_list = ", ".join(COLUMNS)
        sql = f"INSERT OR REPLACE INTO movies ({col_list}) VALUES ({placeholders})"

        # Build tuples in a comprehension — never string-interpolate values.
        values = [tuple(row.get(col) for col in COLUMNS) for row in rows]
        cursor = conn.executemany(sql, values)
        return cursor.rowcount

    # ---------------------------------------------------------------
    # Step 02 support: raw row access
    # ---------------------------------------------------------------
    @with_connection
    def get_all(self, conn: sqlite3.Connection = None) -> Generator[sqlite3.Row, None, None]:
        """Generator over every row — avoids loading everything into a list."""
        cursor = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM movies")
        for row in cursor:
            yield row

    @with_connection
    def count(self, conn: sqlite3.Connection = None) -> int:
        return conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]

    # ---------------------------------------------------------------
    # Step 05: flexible query via *args (natural filters) / **kwargs (exact filters)
    # ---------------------------------------------------------------
    @with_connection
    def query(
        self,
        *natural_filters: str,
        limit: int = 50,
        conn: sqlite3.Connection = None,
        **exact_filters: Any,
    ) -> list[sqlite3.Row]:
        """
        Flexible query.

        *natural_filters: strings like "budget > 1000000", "vote_average >= 7"
            parsed with a regex into (field, operator, value).
        **exact_filters: exact-match filters, e.g. primary_genre="Action".
        limit: max rows returned.

        Example:
            repo.query("budget > 5000000", "vote_average >= 7", primary_genre="Action")
        """
        conditions: list[str] = []
        params: list[Any] = []

        # exact-match kwargs
        for field, value in exact_filters.items():
            if field not in COLUMNS:
                raise ValueError(f"Unknown column for filter: {field}")
            conditions.append(f"{field} = ?")
            params.append(value)

        # natural-language comparison filters, parsed via regex
        for raw in natural_filters:
            match = _NATURAL_FILTER_RE.match(raw)
            if not match:
                raise ValueError(f"Could not parse filter: {raw!r}")
            field, op, value = match.group("field"), match.group("op"), match.group("value")
            if field not in COLUMNS:
                raise ValueError(f"Unknown column for filter: {field}")
            if op not in _ALLOWED_OPS:
                raise ValueError(f"Unsupported operator: {op}")
            conditions.append(f"{field} {op} ?")
            params.append(value)

        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT {', '.join(COLUMNS)} FROM movies{where_clause} LIMIT ?"
        params.append(limit)

        cursor = conn.execute(sql, tuple(params))
        return cursor.fetchall()
