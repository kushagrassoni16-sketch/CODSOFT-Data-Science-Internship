"""
predict.py
-----------
Predicts an Iris flower's species from its sepal/petal measurements,
using the model trained by train_model.py.

Usage:
    # pass measurements directly
    python predict.py --sepal_length 5.1 --sepal_width 3.5 --petal_length 1.4 --petal_width 0.2

    # or just run with no arguments and answer the prompts
    python predict.py
"""

import argparse
import os

import joblib
import numpy as np

from data_loader import FEATURE_COLUMNS
from train_model import ARTIFACT_DIR


def load_artifacts():
    model_path = os.path.join(ARTIFACT_DIR, "model.joblib")
    scaler_path = os.path.join(ARTIFACT_DIR, "scaler.joblib")
    encoder_path = os.path.join(ARTIFACT_DIR, "label_encoder.joblib")

    if not all(os.path.exists(p) for p in (model_path, scaler_path, encoder_path)):
        raise FileNotFoundError(
            "No trained model found. Run train_model.py first, e.g.:\n"
            "    python train_model.py"
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    label_encoder = joblib.load(encoder_path)
    return model, scaler, label_encoder


def predict_species(sepal_length, sepal_width, petal_length, petal_width):
    """Returns (predicted_species, {species: probability, ...})."""
    model, scaler, label_encoder = load_artifacts()

    X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    X_scaled = scaler.transform(X)

    pred_idx = model.predict(X_scaled)[0]
    species = label_encoder.inverse_transform([pred_idx])[0]

    probs = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[0]
        probs = dict(zip(label_encoder.classes_, proba.round(3).tolist()))

    return species, probs


def _validate(value, name):
    if value is None:
        return None
    if value <= 0 or value > 30:  # generous sanity bound in cm
        print(f"Warning: {name}={value} looks unusual for an Iris measurement (cm).")
    return value


def _interactive():
    print("=== Iris Species Predictor ===")
    print("Enter the flower's measurements in centimeters.\n")

    def ask(label):
        while True:
            raw = input(f"{label} (cm): ").strip()
            try:
                return float(raw)
            except ValueError:
                print("Please enter a number, e.g. 5.1")

    sepal_length = ask("Sepal length")
    sepal_width = ask("Sepal width")
    petal_length = ask("Petal length")
    petal_width = ask("Petal width")

    species, probs = predict_species(sepal_length, sepal_width, petal_length, petal_width)
    _print_result(species, probs)


def _print_result(species, probs):
    print(f"\nPredicted species: {species}")
    if probs:
        print("Class probabilities:")
        for cls, p in sorted(probs.items(), key=lambda kv: -kv[1]):
            print(f"  {cls:12s} {p:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict an Iris flower's species.")
    parser.add_argument("--sepal_length", type=float)
    parser.add_argument("--sepal_width", type=float)
    parser.add_argument("--petal_length", type=float)
    parser.add_argument("--petal_width", type=float)
    args = parser.parse_args()

    provided = [args.sepal_length, args.sepal_width, args.petal_length, args.petal_width]
    if all(v is not None for v in provided):
        for v, name in zip(provided, FEATURE_COLUMNS):
            _validate(v, name)
        species, probs = predict_species(*provided)
        _print_result(species, probs)
    elif any(v is not None for v in provided):
        parser.error("Please provide all four measurements together, or none (for interactive mode).")
    else:
        _interactive()
