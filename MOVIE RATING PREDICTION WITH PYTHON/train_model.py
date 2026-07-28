"""
train_model.py
----------------
Trains a regression model that predicts an IMDb-India movie's rating
from its Genre, Director, Actors, Year, Duration and Votes.

Usage:
    python train_model.py --data "IMDb Movies India.csv"

Produces (in ./artifacts/):
    model.joblib            - the trained regressor
    encoders.joblib          - fitted target-encoders + medians + column order
    movies_lookup.csv        - cleaned dataset, used later to look a movie up by name
    metrics.json             - evaluation metrics for every model tried
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from preprocessing import (
    MultiValueTargetEncoder,
    TargetEncoder,
    clean_dataframe,
    load_raw_csv,
)

ARTIFACT_DIR = "artifacts"
FEATURE_COLUMNS = [
    "Year", "Duration", "Votes",
    "Genre_enc", "Director_enc", "Actor1_enc", "Actor2_enc", "Actor3_enc",
]


def engineer_features(df: pd.DataFrame, fit: bool, encoders: dict = None):
    """Build the numeric feature matrix from the cleaned dataframe.

    If fit=True, new encoders are fitted on df and returned inside the
    `encoders` dict. If fit=False, the passed-in `encoders` are reused
    (this is what happens at prediction time on new/unseen movies).
    """
    df = df.copy()
    target = df["Rating"] if "Rating" in df.columns else None

    if fit:
        encoders = {}
        encoders["genre"] = MultiValueTargetEncoder().fit(df["Genre"], target)
        encoders["director"] = TargetEncoder().fit(df["Director"], target)
        encoders["actor1"] = TargetEncoder().fit(df["Actor 1"], target)
        encoders["actor2"] = TargetEncoder().fit(df["Actor 2"], target)
        encoders["actor3"] = TargetEncoder().fit(df["Actor 3"], target)
        encoders["year_median"] = float(df["Year"].median())
        encoders["duration_median"] = float(df["Duration"].median())
        encoders["votes_median"] = float(df["Votes"].median())

    df["Genre_enc"] = encoders["genre"].transform(df["Genre"])
    df["Director_enc"] = encoders["director"].transform(df["Director"])
    df["Actor1_enc"] = encoders["actor1"].transform(df["Actor 1"])
    df["Actor2_enc"] = encoders["actor2"].transform(df["Actor 2"])
    df["Actor3_enc"] = encoders["actor3"].transform(df["Actor 3"])

    df["Year"] = df["Year"].fillna(encoders["year_median"])
    df["Duration"] = df["Duration"].fillna(encoders["duration_median"])
    df["Votes"] = df["Votes"].fillna(encoders["votes_median"])

    X = df[FEATURE_COLUMNS]
    return X, encoders


def evaluate(name, model, X_test, y_test, results):
    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    results[name] = {"rmse": rmse, "mae": mae, "r2": r2}
    print(f"{name:22s}  RMSE={rmse:.3f}  MAE={mae:.3f}  R2={r2:.3f}")


def main(data_path: str, test_size: float = 0.2, random_state: int = 42):
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    print(f"Loading raw data from: {data_path}")
    raw = load_raw_csv(data_path)
    df = clean_dataframe(raw)
    print(f"Rows with a usable Rating after cleaning: {len(df)}")

    if len(df) < 20:
        raise ValueError(
            "Too few labeled rows to train a meaningful model. "
            "Double-check that the CSV path points to the real dataset."
        )

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state
    )

    X_train, encoders = engineer_features(train_df, fit=True)
    y_train = train_df["Rating"].values
    X_test, _ = engineer_features(test_df, fit=False, encoders=encoders)
    y_test = test_df["Rating"].values

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            random_state=random_state, n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            random_state=random_state,
        ),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        evaluate(name, model, X_test, y_test, results)

    best_name = max(results, key=lambda k: results[k]["r2"])
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name} (R2={results[best_name]['r2']:.3f})")

    joblib.dump(best_model, os.path.join(ARTIFACT_DIR, "model.joblib"))
    joblib.dump(
        {"encoders": encoders, "feature_columns": FEATURE_COLUMNS, "best_model": best_name},
        os.path.join(ARTIFACT_DIR, "encoders.joblib"),
    )
    df.to_csv(os.path.join(ARTIFACT_DIR, "movies_lookup.csv"), index=False)
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nArtifacts saved to ./{ARTIFACT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the movie rating regressor.")
    parser.add_argument(
        "--data", required=True,
        help='Path to the Kaggle CSV, e.g. "IMDb Movies India.csv"',
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()
    main(args.data, test_size=args.test_size)
