"""
predict.py
-----------
Predicts a movie's rating using the model trained by train_model.py.

Two ways to get a prediction:

1. By name - if the movie exists in the training data (movies_lookup.csv),
   its real Genre/Director/Actors/Year/Duration/Votes are pulled
   automatically and fed to the model:

       python predict.py --name "Dangal"

2. By hand - for a movie NOT in the dataset (e.g. an upcoming release),
   supply the features yourself:

       python predict.py --genre "Drama, Family" --director "Nitesh Tiwari" \\
           --actor1 "Aamir Khan" --actor2 "Sakshi Tanwar" --actor3 "Fatima Sana Shaikh" \\
           --year 2016 --duration 161

   Any feature you omit falls back to the training-set median (for
   Year/Duration/Votes) or the global average rating (for an
   unseen Genre/Director/Actor), so a partial guess still works.

Run with no arguments at all to enter an interactive prompt.
"""

import argparse
import difflib
import os

import joblib
import pandas as pd

from train_model import ARTIFACT_DIR, FEATURE_COLUMNS


def load_artifacts():
    model_path = os.path.join(ARTIFACT_DIR, "model.joblib")
    enc_path = os.path.join(ARTIFACT_DIR, "encoders.joblib")
    lookup_path = os.path.join(ARTIFACT_DIR, "movies_lookup.csv")

    if not (os.path.exists(model_path) and os.path.exists(enc_path)):
        raise FileNotFoundError(
            "No trained model found. Run train_model.py first, e.g.:\n"
            '    python train_model.py --data "IMDb Movies India.csv"'
        )

    model = joblib.load(model_path)
    bundle = joblib.load(enc_path)
    lookup_df = pd.read_csv(lookup_path) if os.path.exists(lookup_path) else None
    return model, bundle["encoders"], lookup_df


def _encode_row(encoders, genre, director, a1, a2, a3, year, duration, votes):
    row = {
        "Year": year if year is not None else encoders["year_median"],
        "Duration": duration if duration is not None else encoders["duration_median"],
        "Votes": votes if votes is not None else encoders["votes_median"],
        "Genre_enc": encoders["genre"].transform_one_multi(genre or "Unknown"),
        "Director_enc": encoders["director"].transform_one(director or "Unknown"),
        "Actor1_enc": encoders["actor1"].transform_one(a1 or "Unknown"),
        "Actor2_enc": encoders["actor2"].transform_one(a2 or "Unknown"),
        "Actor3_enc": encoders["actor3"].transform_one(a3 or "Unknown"),
    }
    return pd.DataFrame([row])[FEATURE_COLUMNS]


def find_movie(lookup_df: pd.DataFrame, name: str, n_suggestions: int = 5):
    """Case-insensitive exact match first, then substring, then fuzzy
    suggestions if nothing matched."""
    if lookup_df is None:
        return None, []

    names = lookup_df["Name"].astype(str)
    lower_target = name.strip().lower()

    exact = lookup_df[names.str.lower() == lower_target]
    if len(exact) > 0:
        return exact.iloc[0], []

    contains = lookup_df[names.str.lower().str.contains(lower_target, na=False, regex=False)]
    if len(contains) > 0:
        return contains.iloc[0], []

    suggestions = difflib.get_close_matches(name, names.tolist(), n=n_suggestions, cutoff=0.5)
    return None, suggestions


def predict_by_name(name: str):
    model, encoders, lookup_df = load_artifacts()
    row, suggestions = find_movie(lookup_df, name)

    if row is None:
        msg = f"'{name}' was not found in the training data."
        if suggestions:
            msg += f" Did you mean: {', '.join(suggestions)}?"
        else:
            msg += " Try --genre/--director/--actor1 etc. to enter its features manually."
        return None, msg

    X = _encode_row(
        encoders,
        genre=row["Genre"], director=row["Director"],
        a1=row["Actor 1"], a2=row["Actor 2"], a3=row["Actor 3"],
        year=row["Year"], duration=row["Duration"], votes=row["Votes"],
    )
    pred = float(model.predict(X)[0])
    info = (
        f"Found '{row['Name']}' ({int(row['Year'])}) — "
        f"Genre: {row['Genre']}, Director: {row['Director']}, "
        f"Cast: {row['Actor 1']}, {row['Actor 2']}, {row['Actor 3']}\n"
        f"Actual IMDb rating in the dataset: {row['Rating']}"
    )
    return pred, info


def predict_by_features(genre=None, director=None, actor1=None, actor2=None,
                         actor3=None, year=None, duration=None, votes=None):
    model, encoders, _ = load_artifacts()
    X = _encode_row(encoders, genre, director, actor1, actor2, actor3,
                     year, duration, votes)
    pred = float(model.predict(X)[0])
    return pred


def _interactive():
    print("=== Movie Rating Predictor ===")
    print("1) Predict by movie name (looks it up in the training data)")
    print("2) Predict by entering features manually (for a new/unseen movie)")
    choice = input("Choose 1 or 2: ").strip()

    if choice == "1":
        name = input("Movie name: ").strip()
        pred, info = predict_by_name(name)
        print("\n" + info)
        if pred is not None:
            print(f"Model-predicted rating: {pred:.2f} / 10")
    else:
        genre = input("Genre (comma-separated, e.g. 'Drama, Romance'): ").strip() or None
        director = input("Director: ").strip() or None
        actor1 = input("Actor 1: ").strip() or None
        actor2 = input("Actor 2: ").strip() or None
        actor3 = input("Actor 3: ").strip() or None
        year_in = input("Year (blank to skip): ").strip()
        dur_in = input("Duration in minutes (blank to skip): ").strip()
        year = int(year_in) if year_in else None
        duration = int(dur_in) if dur_in else None
        pred = predict_by_features(genre, director, actor1, actor2, actor3, year, duration)
        print(f"\nModel-predicted rating: {pred:.2f} / 10")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a movie's rating.")
    parser.add_argument("--name", help="Movie name to look up in the training data")
    parser.add_argument("--genre")
    parser.add_argument("--director")
    parser.add_argument("--actor1")
    parser.add_argument("--actor2")
    parser.add_argument("--actor3")
    parser.add_argument("--year", type=int)
    parser.add_argument("--duration", type=int)
    parser.add_argument("--votes", type=int)
    args = parser.parse_args()

    if args.name:
        pred, info = predict_by_name(args.name)
        print(info)
        if pred is not None:
            print(f"Model-predicted rating: {pred:.2f} / 10")
    elif any([args.genre, args.director, args.actor1, args.actor2, args.actor3]):
        pred = predict_by_features(
            args.genre, args.director, args.actor1, args.actor2, args.actor3,
            args.year, args.duration, args.votes,
        )
        print(f"Model-predicted rating: {pred:.2f} / 10")
    else:
        _interactive()
