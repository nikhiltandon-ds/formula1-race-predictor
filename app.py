from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import data_pipeline
import train

st.set_page_config(page_title="F1 Race Predictor", page_icon="🏎️", layout="wide")

DATA_PATH = Path("data/f1_processed_features.csv")
MODEL_PATH = Path("models/f1_predictor_model.pkl")

if not DATA_PATH.exists() or not MODEL_PATH.exists():
    with st.spinner("Building data and model artifacts..."):
        try:
            data_pipeline.run_data_pipeline()
            train.train_model()
        except Exception as e:
            st.error(f"Build failed: {e}")
            st.stop()

st.title("🏎️ Formula 1 Race Predictor")

df = pd.read_csv(DATA_PATH)
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]

selected_year = st.selectbox("Season", sorted(df["year"].unique(), reverse=True))
races = df[df["year"] == selected_year][["race_id","round","race_name"]].drop_duplicates()
selected_race_id = st.selectbox("Grand Prix", races["race_id"].tolist())

race_df = df[df["race_id"] == selected_race_id].copy()

if st.button("Predict winner"):
    probs = model.predict_proba(race_df[features])[:,1]
    race_df["win_probability"] = probs
    st.dataframe(race_df.sort_values("win_probability", ascending=False))
