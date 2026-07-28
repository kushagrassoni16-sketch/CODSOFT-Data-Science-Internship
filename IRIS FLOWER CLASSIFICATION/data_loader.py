"""
data_loader.py
---------------
Loads the Iris dataset for training.

Two sources are supported:

1. The Kaggle CSV (https://www.kaggle.com/datasets/arshid/iris-flower-dataset)
   - pass its path via --data to train_model.py.
2. scikit-learn's bundled copy of the same classic Fisher Iris dataset,
   used automatically if no CSV is given (or the given path doesn't
   exist) so the project works with zero downloads.
"""

import os
import pandas as pd

FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COLUMN = "species"

# The Kaggle CSV's headers vary slightly between mirrors - normalize them all
# to the snake_case names above.
_COLUMN_ALIASES = {
    "sepal length": "sepal_length", "sepal_length_cm": "sepal_length", "sepallengthcm": "sepal_length",
    "sepal width": "sepal_width", "sepal_width_cm": "sepal_width", "sepalwidthcm": "sepal_width",
    "petal length": "petal_length", "petal_length_cm": "petal_length", "petallengthcm": "petal_length",
    "petal width": "petal_width", "petal_width_cm": "petal_width", "petalwidthcm": "petal_width",
    "class": "species", "variety": "species", "species": "species",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    new_cols = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "_")
        key = _COLUMN_ALIASES.get(col.strip().lower(), _COLUMN_ALIASES.get(key, key))
        new_cols[col] = key
    df = df.rename(columns=new_cols)
    # Drop a stray "Id"/index column some CSV mirrors include.
    for junk in ("id", "unnamed:_0"):
        if junk in df.columns:
            df = df.drop(columns=[junk])
    return df


def _clean_species(value: str) -> str:
    v = str(value).strip().lower().replace("iris-", "").replace("iris_", "")
    return v


def load_iris_data(csv_path: str = None) -> pd.DataFrame:
    """Returns a DataFrame with columns:
    sepal_length, sepal_width, petal_length, petal_width, species
    (species as lowercase 'setosa' / 'versicolor' / 'virginica')."""

    if csv_path and os.path.exists(csv_path):
        print(f"Loading Iris data from CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        df = _normalize_columns(df)
        missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
        if missing:
            raise ValueError(
                f"CSV is missing expected columns after normalization: {missing}. "
                f"Found columns: {list(df.columns)}"
            )
        df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(_clean_species)
        df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna().reset_index(drop=True)
        return df

    if csv_path:
        print(f"'{csv_path}' not found - falling back to scikit-learn's built-in Iris dataset.")
    else:
        print("No --data path given - using scikit-learn's built-in Iris dataset.")

    from sklearn.datasets import load_iris
    bunch = load_iris(as_frame=True)
    df = bunch.frame.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    })
    df["species"] = df["target"].apply(lambda i: bunch.target_names[i])
    return df[FEATURE_COLUMNS + [TARGET_COLUMN]]
