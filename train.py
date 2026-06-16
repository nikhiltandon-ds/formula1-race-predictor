"""
Train a race winner classifier using a temporal split.
"""

from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = Path("data/f1_processed_features.csv")
MODEL_PATH = Path("models/f1_predictor_model.pkl")

FEATURES = [
    "grid",
    "driver_season_points",
    "constructor_season_points",
    "driver_career_wins",
    "constructor_career_wins",
    "circuit_id",
]

def train_model() -> dict:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Missing processed dataset. Run data_pipeline.py first.")

    df = pd.read_csv(DATA_PATH)

    test_year = int(df["year"].max())
    train_df = df[df["year"] < test_year].copy()
    test_df = df[df["year"] == test_year].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Temporal split failed because the dataset does not contain enough seasons.")

    X_train, y_train = train_df[FEATURES], train_df["target_label"]
    X_test, y_test = test_df[FEATURES], test_df["target_label"]

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "test_year": test_year,
        },
        MODEL_PATH,
    )

    report = classification_report(y_test, preds, zero_division=0)
    print(f"Trained through season {test_year - 1}; validated on {test_year}.")
    print(f"Validation accuracy: {acc:.4f}")
    print(report)
    print(f"Saved model bundle to {MODEL_PATH}")

    return {"accuracy": acc, "test_year": test_year, "report": report}

if __name__ == "__main__":
    train_model()
