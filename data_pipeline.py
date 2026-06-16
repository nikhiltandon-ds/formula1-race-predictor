"""
Generate a reproducible Formula 1 dataset and engineered features.
This project is self-contained and does not require external APIs.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
MODELS_DIR = Path("models")

DRIVERS = [
    (1, "max_verstappen", "Max Verstappen", "Dutch", "Red Bull Racing"),
    (2, "lewis_hamilton", "Lewis Hamilton", "British", "Mercedes"),
    (3, "charles_leclerc", "Charles Leclerc", "Monegasque", "Ferrari"),
    (4, "lando_norris", "Lando Norris", "British", "McLaren"),
    (5, "george_russell", "George Russell", "British", "Mercedes"),
    (6, "carlos_sainz", "Carlos Sainz", "Spanish", "Ferrari"),
    (7, "oscar_piastri", "Oscar Piastri", "Australian", "McLaren"),
    (8, "sergio_perez", "Sergio Perez", "Mexican", "Red Bull Racing"),
    (9, "fernando_alonso", "Fernando Alonso", "Spanish", "Aston Martin"),
    (10, "pierre_gasly", "Pierre Gasly", "French", "Alpine"),
    (11, "alex_albon", "Alex Albon", "Thai", "Williams"),
    (12, "esteban_ocon", "Esteban Ocon", "French", "Alpine"),
    (13, "valtteri_bottas", "Valtteri Bottas", "Finnish", "Kick Sauber"),
    (14, "nico_hulkenberg", "Nico Hulkenberg", "German", "Haas"),
    (15, "yuki_tsunoda", "Yuki Tsunoda", "Japanese", "RB"),
    (16, "lance_stroll", "Lance Stroll", "Canadian", "Aston Martin"),
    (17, "daniel_ricciardo", "Daniel Ricciardo", "Australian", "RB"),
    (18, "kevin_magnussen", "Kevin Magnussen", "Danish", "Haas"),
    (19, "zhou_guanyu", "Zhou Guanyu", "Chinese", "Kick Sauber"),
    (20, "logan_sargeant", "Logan Sargeant", "American", "Williams"),
]

TEAM_STRENGTH = {
    "Red Bull Racing": 0.95,
    "Mercedes": 0.88,
    "Ferrari": 0.86,
    "McLaren": 0.84,
    "Aston Martin": 0.78,
    "Alpine": 0.72,
    "Williams": 0.66,
    "Kick Sauber": 0.64,
    "Haas": 0.63,
    "RB": 0.68,
}

CIRCUITS = [
    (1, "Bahrain GP"),
    (2, "Saudi Arabia GP"),
    (3, "Australia GP"),
    (4, "Japan GP"),
    (5, "China GP"),
    (6, "Miami GP"),
    (7, "Monaco GP"),
    (8, "Canada GP"),
    (9, "Spain GP"),
    (10, "Austria GP"),
    (11, "Silverstone GP"),
    (12, "Hungary GP"),
    (13, "Belgium GP"),
    (14, "Netherlands GP"),
    (15, "Italy GP"),
    (16, "Singapore GP"),
    (17, "Qatar GP"),
    (18, "USA GP"),
    (19, "Mexico City GP"),
    (20, "Brazil GP"),
]

def _f1_points(position: int) -> int:
    scoring = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
    return scoring.get(position, 0)

def run_data_pipeline() -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    rng = np.random.default_rng(42)
    years = [2021, 2022, 2023, 2024, 2025]
    races_per_year = 20

    driver_df = pd.DataFrame(DRIVERS, columns=["driver_id", "driver_ref", "driver_name", "nationality", "team_name"])
    constructor_df = (
        driver_df[["team_name"]]
        .drop_duplicates()
        .reset_index(drop=True)
        .assign(
            constructor_id=lambda x: np.arange(1, len(x) + 1),
            constructor_ref=lambda x: x["team_name"].str.lower().str.replace(" ", "_", regex=False),
            nationality="Mixed",
        )[["constructor_id", "constructor_ref", "team_name", "nationality"]]
    )
    constructor_strength = {row.team_name: TEAM_STRENGTH[row.team_name] for _, row in constructor_df.iterrows()}
    driver_skill = {
        "Max Verstappen": 0.98,
        "Lewis Hamilton": 0.95,
        "Charles Leclerc": 0.93,
        "Lando Norris": 0.92,
        "George Russell": 0.90,
        "Carlos Sainz": 0.89,
        "Oscar Piastri": 0.88,
        "Sergio Perez": 0.87,
        "Fernando Alonso": 0.91,
        "Pierre Gasly": 0.78,
        "Alex Albon": 0.77,
        "Esteban Ocon": 0.76,
        "Valtteri Bottas": 0.75,
        "Nico Hulkenberg": 0.74,
        "Yuki Tsunoda": 0.74,
        "Lance Stroll": 0.73,
        "Daniel Ricciardo": 0.72,
        "Kevin Magnussen": 0.71,
        "Zhou Guanyu": 0.70,
        "Logan Sargeant": 0.68,
    }

    races = []
    race_id = 1
    for year in years:
        for round_no in range(1, races_per_year + 1):
            circuit_id, circuit_name = CIRCUITS[(round_no - 1) % len(CIRCUITS)]
            races.append(
                {
                    "race_id": race_id,
                    "year": year,
                    "round": round_no,
                    "circuit_id": circuit_id,
                    "race_name": circuit_name,
                    "race_date": f"{year}-{(round_no - 1) % 12 + 1:02d}-01",
                }
            )
            race_id += 1
    races_df = pd.DataFrame(races)

    rows = []
    result_id = 1
    for _, race in races_df.iterrows():
        for _, driver in driver_df.iterrows():
            team_name = driver["team_name"]
            constructor_id = int(constructor_df.loc[constructor_df["team_name"] == team_name, "constructor_id"].iloc[0])

            # Lower grid is better. Add a little randomness but preserve order signal.
            base_grid = max(1, min(20, int(round((1 - driver_skill[driver["driver_name"]]) * 20 + rng.normal(0, 1.5)))))
            grid = int(np.clip(base_grid + rng.integers(-2, 3), 1, 20))

            latent_score = (
                0.45 * driver_skill[driver["driver_name"]]
                + 0.35 * constructor_strength[team_name]
                + 0.15 * (1 - (grid - 1) / 19)
                + rng.normal(0, 0.03)
            )

            rows.append(
                {
                    "result_id": result_id,
                    "race_id": int(race["race_id"]),
                    "year": int(race["year"]),
                    "round": int(race["round"]),
                    "circuit_id": int(race["circuit_id"]),
                    "race_name": race["race_name"],
                    "race_date": race["race_date"],
                    "driver_id": int(driver["driver_id"]),
                    "driver_name": driver["driver_name"],
                    "constructor_id": constructor_id,
                    "team_name": team_name,
                    "grid": grid,
                    "driver_skill": driver_skill[driver["driver_name"]],
                    "constructor_strength": constructor_strength[team_name],
                    "latent_score": latent_score,
                    "finish_position": 0,
                    "points_earned": 0,
                    "target_label": 0,
                }
            )
            result_id += 1

    df = pd.DataFrame(rows)

    # Derive finishing order within each race from latent score.
    df["finish_position"] = df.groupby("race_id")["latent_score"].rank(ascending=False, method="first").astype(int)
    df["points_earned"] = df["finish_position"].map(_f1_points).astype(int)
    df["target_label"] = (df["finish_position"] == 1).astype(int)

    df = df.sort_values(["year", "round", "race_id", "finish_position"]).reset_index(drop=True)

    # Historical features: only information available before the current race
    df["driver_season_points"] = (
        df.groupby(["year", "driver_id"])["points_earned"].cumsum().shift(1).fillna(0)
    )
    df["constructor_season_points"] = (
        df.groupby(["year", "constructor_id"])["points_earned"].cumsum().shift(1).fillna(0)
    )
    df["driver_career_wins"] = (
        df.groupby("driver_id")["target_label"].cumsum().shift(1).fillna(0)
    )
    df["constructor_career_wins"] = (
        df.groupby("constructor_id")["target_label"].cumsum().shift(1).fillna(0)
    )

    # Correct the shift leakage caused by groupwide shift across race order boundaries by reindexing per group.
    def _prior_cumsum(series: pd.Series) -> pd.Series:
        return series.shift(1).fillna(0)

    df["driver_season_points"] = df.groupby(["year", "driver_id"])["points_earned"].transform(lambda s: s.cumsum().shift(1).fillna(0))
    df["constructor_season_points"] = df.groupby(["year", "constructor_id"])["points_earned"].transform(lambda s: s.cumsum().shift(1).fillna(0))
    df["driver_career_wins"] = df.groupby("driver_id")["target_label"].transform(lambda s: s.cumsum().shift(1).fillna(0))
    df["constructor_career_wins"] = df.groupby("constructor_id")["target_label"].transform(lambda s: s.cumsum().shift(1).fillna(0))

    output_path = DATA_DIR / "f1_processed_features.csv"
    df.drop(columns=["latent_score"], inplace=True)
    df.to_csv(output_path, index=False)
    print(f"Saved engineered dataset to {output_path}")
    return df

if __name__ == "__main__":
    run_data_pipeline()
