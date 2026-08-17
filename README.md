# DataSense — SQLite Dataset Assistant with ML and Semantic Search

Week 2 of 4 · AI Engineering Sprint

An offline assistant that loads the TMDB 5000 Movies dataset into SQLite
through a safe repository layer, runs SQL/pandas analysis, trains a
classifier to predict a movie's primary genre, and answers plain-language
questions using local TF-IDF semantic search. No external API, no keys.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the **TMDB 5000 Movies** dataset from Kaggle and place
`tmdb_5000_movies.csv` inside `data/`:

```
datasense/
  data/
    tmdb_5000_movies.csv
```

(The companion `tmdb_5000_credits.csv` is not used by this project.)

## Usage

```bash
python preprocess.py   # parses genres JSON, loads cleaned rows into SQLite
python model.py         # trains + evaluates the genre classifier, saves it
python search.py        # builds the TF-IDF index, runs a few sample queries
python cli.py            # interactive REPL for everything above + JSON export
```

## Project structure

| File | Responsibility |
|---|---|
| `db.py` | SQLite connection handling (`connection_scope`, `with_connection` decorator) |
| `repository.py` | `MovieRepository` — the only module that talks to SQLite; parameterized queries only |
| `preprocess.py` | CSV → JSON genre parsing → cleaned rows → SQLite |
| `analysis.py` | SQL + pandas summary stats and group-by breakdowns |
| `model.py` | Trains/evaluates/persists a `RandomForestClassifier` predicting `primary_genre` |
| `search.py` | Offline TF-IDF semantic search over the `overview` column |
| `cli.py` | REPL menu tying it all together, with JSON export |

## Example questions (semantic search)

```
Q: a lone survivor stranded in space
Q: a heist that goes wrong
Q: a young wizard at a magical school
```

Run `python search.py` to see the actual top matches from your dataset —
paste three example Q&A pairs here for the submission transcript once you
have real output.

## Definition of done

- [ ] CSV loads into SQLite using parameterized queries only
- [ ] Model trains, is evaluated with 2+ metrics, saves/reloads via joblib
- [ ] Semantic search returns relevant rows for a plain-language query
- [ ] All data access goes through `MovieRepository`
- [ ] Any result can be exported to JSON via the CLI
