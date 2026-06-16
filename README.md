# Formula 1 Race Predictor

A GitHub-ready Formula 1 project that predicts the race winner for each Grand Prix using a temporal machine learning pipeline and an interactive Streamlit app.

## What is included

- `database_setup.sql` — relational schema plus a feature view with rolling historical metrics
- `data_pipeline.py` — reproducible synthetic F1 data generator and feature engineering pipeline
- `train.py` — temporal train/test split and model training
- `app.py` — Streamlit dashboard for race winner prediction
- `requirements.txt` — Python dependencies
- `.streamlit/config.toml` — basic Streamlit theme
- `.gitignore` — excludes generated data and model artifacts

## How to run

```bash
pip install -r requirements.txt
python data_pipeline.py
python train.py
streamlit run app.py
```

## Model idea

The app ranks drivers within a selected race using the predicted winning probability. The model uses only information that would be available before the race:
- grid position
- driver season points
- constructor season points
- driver career wins
- constructor career wins
- circuit id

## GitHub upload

After running the pipeline locally, push the files to a repository. The generated CSV and model pickle are intentionally ignored by Git because they are build artifacts.

## Notes

This project is self-contained, so it works without an external database or API. The SQL file is included for portfolio depth and can be used as a relational version of the same feature logic.
