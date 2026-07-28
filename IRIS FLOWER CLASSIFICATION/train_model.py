"""
train_model.py
----------------
Trains a classifier that predicts an Iris flower's species from its
sepal/petal length and width.

Usage:
    python train_model.py                      # uses sklearn's built-in Iris data
    python train_model.py --data "IRIS.csv"     # uses the real Kaggle CSV

Produces (in ./artifacts/):
    model.joblib      - the trained classifier
    scaler.joblib      - the fitted StandardScaler
    label_encoder.joblib
    metrics.json        - accuracy / F1 for every model tried
    confusion_matrix.json
"""

import argparse
import json
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_iris_data

ARTIFACT_DIR = "artifacts"


def main(data_path: str, test_size: float = 0.2, random_state: int = 42):
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    df = load_iris_data(data_path)
    print(f"Loaded {len(df)} rows.")
    print(df["species"].value_counts().to_string())

    X = df[FEATURE_COLUMNS].values
    y_raw = df[TARGET_COLUMN].values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Scaling matters for KNN/SVM/LogReg; harmless for tree-based models.
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=random_state),
        "SVM": SVC(kernel="rbf", probability=True, random_state=random_state),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="macro"))
        results[name] = {"accuracy": acc, "f1_macro": f1}
        fitted[name] = model
        print(f"{name:20s}  accuracy={acc:.3f}  f1_macro={f1:.3f}")

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model = fitted[best_name]
    best_preds = best_model.predict(X_test_s)

    print(f"\nBest model: {best_name}")
    print("\nClassification report:")
    print(classification_report(y_test, best_preds, target_names=label_encoder.classes_))

    cm = confusion_matrix(y_test, best_preds).tolist()

    joblib.dump(best_model, os.path.join(ARTIFACT_DIR, "model.joblib"))
    joblib.dump(scaler, os.path.join(ARTIFACT_DIR, "scaler.joblib"))
    joblib.dump(label_encoder, os.path.join(ARTIFACT_DIR, "label_encoder.joblib"))
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)
    with open(os.path.join(ARTIFACT_DIR, "confusion_matrix.json"), "w") as f:
        json.dump({"labels": label_encoder.classes_.tolist(), "matrix": cm}, f, indent=2)

    print(f"\nArtifacts saved to ./{ARTIFACT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Iris species classifier.")
    parser.add_argument(
        "--data", default=None,
        help='Path to the Kaggle CSV (e.g. "IRIS.csv"). Omit to use the built-in dataset.',
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()
    main(args.data, test_size=args.test_size)
