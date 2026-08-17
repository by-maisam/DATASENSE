"""
model.py
Step 03.

Trains a scikit-learn classifier to predict `primary_genre` from a
combination of numeric metadata (budget, revenue, popularity, runtime,
vote_average, vote_count) AND a TF-IDF encoding of the `overview` text.

Numeric-only features barely correlate with genre (a $150M movie could be
Action, Fantasy, or Sci-Fi). The overview text is a much stronger signal,
so it's folded in as an additional feature via ColumnTransformer.

Evaluated with accuracy + macro F1 + a per-class precision/recall/F1
report, and persisted as a single joblib pipeline (preprocessing +
classifier together, so predict_genre() never needs to re-fit anything).
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analysis import load_dataframe

MODEL_PATH = Path(__file__).parent / "models" / "genre_classifier.joblib"

NUMERIC_COLUMNS = ["budget", "revenue", "popularity", "runtime", "vote_average", "vote_count"]
TEXT_COLUMN = "overview"
TARGET_COLUMN = "primary_genre"


def build_training_frame() -> pd.DataFrame:
    df = load_dataframe()
    df = df.dropna(subset=[TARGET_COLUMN])
    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("")
    return df


def build_pipeline(random_state: int = 42) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            (
                "text",
                TfidfVectorizer(stop_words="english", max_features=5000),
                TEXT_COLUMN,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def train(test_size: float = 0.2, random_state: int = 42) -> dict:
    """Train, evaluate, and persist the genre classifier. Returns a metrics dict."""
    df = build_training_frame()
    X = df[NUMERIC_COLUMNS + [TEXT_COLUMN]]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1_macro": f1_score(y_test, predictions, average="macro"),
        "per_class_report": classification_report(y_test, predictions, zero_division=0),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    return metrics


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No trained model at {MODEL_PATH}. Run train() first.")
    return joblib.load(MODEL_PATH)


def predict_genre(budget: float, revenue: float, popularity: float, runtime: float,
                   vote_average: float, vote_count: float, overview: str = "") -> str:
    pipeline = load_model()
    row = pd.DataFrame([{
        "budget": budget,
        "revenue": revenue,
        "popularity": popularity,
        "runtime": runtime,
        "vote_average": vote_average,
        "vote_count": vote_count,
        "overview": overview,
    }])
    return pipeline.predict(row)[0]


if __name__ == "__main__":
    results = train()
    print(f"Accuracy: {results['accuracy']:.3f}")
    print(f"Macro F1: {results['f1_macro']:.3f}")
    print(results["per_class_report"])