"""
cli.py
Step 06.

Small REPL menu that exposes every capability of DataSense and lets the
user export any result to JSON.

Run:
    python cli.py
"""

import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd

import analysis
import model
import preprocess
from repository import MovieRepository
from search import SemanticSearch, build_and_save_index

EXPORT_DIR = Path(__file__).parent / "exports"

MENU = """
==== DataSense ====
1. Load CSV into SQLite
2. Show summary statistics
3. Show genre breakdown
4. Train / retrain the genre classifier
5. Ask a natural-language question (semantic search)
6. Run a filtered query (e.g. budget > 1000000)
7. Export last result to JSON
0. Exit
"""


def _json_default(obj):
    """Fallback encoder so DataFrames / dates serialize cleanly."""
    if isinstance(obj, (pd.Timestamp, date, datetime)):
        return str(obj)
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def export_to_json(data, name: str) -> Path:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / f"{name}.json"

    if isinstance(data, pd.DataFrame):
        payload = data.to_dict(orient="records")
    elif isinstance(data, list):
        payload = [dict(row) for row in data]  # sqlite3.Row -> dict
    else:
        payload = data

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)

    print(f"Exported to {path}")
    return path


def run_repl():
    last_result = None
    search_engine: SemanticSearch | None = None

    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()

        if choice == "1":
            preprocess.run()

        elif choice == "2":
            last_result = analysis.summary_statistics()
            print(last_result)

        elif choice == "3":
            last_result = analysis.genre_breakdown()
            print(last_result)

        elif choice == "4":
            metrics = model.train()
            print(f"Accuracy: {metrics['accuracy']:.3f} | Macro F1: {metrics['f1_macro']:.3f}")
            print(metrics["per_class_report"])
            last_result = metrics

        elif choice == "5":
            query = input("Ask a question about the movies: ").strip()
            if search_engine is None:
                try:
                    search_engine = SemanticSearch().load()
                except FileNotFoundError:
                    search_engine = build_and_save_index()
            last_result = search_engine.ask(query, top_n=5)
            print(last_result.to_string(index=False))

        elif choice == "6":
            print("Enter filters, e.g.: budget > 1000000, vote_average >= 7")
            raw = input("Filters (comma-separated): ").strip()
            filters = [f.strip() for f in raw.split(",") if f.strip()]
            repo = MovieRepository()
            rows = repo.query(*filters, limit=25)
            last_result = rows
            for row in rows:
                print(dict(row))

        elif choice == "7":
            if last_result is None:
                print("Nothing to export yet — run another option first.")
                continue
            name = input("Export filename (no extension): ").strip() or "result"
            export_to_json(last_result, name)

        elif choice == "0":
            print("Goodbye.")
            break

        else:
            print("Unrecognized option.")


if __name__ == "__main__":
    run_repl()
