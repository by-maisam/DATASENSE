"""
db.py
Low-level SQLite connection handling.

Nothing in this module ever builds SQL with string formatting/interpolation.
All statements executed against the database use '?' placeholders, and the
values are always passed separately as a parameter tuple.
"""

import sqlite3
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

DB_PATH = Path(__file__).parent / "datasense.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with sane defaults."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts (row["col"])
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def connection_scope(db_path: Path = DB_PATH):
    """
    Context manager: open a connection, commit on success,
    rollback on failure, always close.
    """
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def with_connection(func):
    """
    Decorator that injects a fresh `conn` keyword argument into the wrapped
    function if the caller didn't already supply one. Lets repository
    methods be called standalone (conn is opened/closed automatically) or
    as part of a larger transaction (caller passes conn explicitly).
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        if "conn" in kwargs and kwargs["conn"] is not None:
            return func(*args, **kwargs)
        with connection_scope() as conn:
            kwargs["conn"] = conn
            return func(*args, **kwargs)

    return wrapper
