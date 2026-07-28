"""
preprocessing.py
-----------------
Cleaning and feature-engineering utilities for the IMDb-India movie
rating prediction project.

The raw Kaggle file ("IMDb Movies India.csv") has columns like:
    Name, Year, Duration, Genre, Rating, Votes, Director,
    Actor 1, Actor 2, Actor 3

Ratings are only known for a subset of rows (the rest are NaN) -
those rows can't be used for training and are dropped.
"""

import re
import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "Name", "Year", "Duration", "Genre", "Rating",
    "Votes", "Director", "Actor 1", "Actor 2", "Actor 3",
]


def load_raw_csv(path: str) -> pd.DataFrame:
    """Load the raw Kaggle CSV, trying a couple of common encodings."""
    for enc in ("utf-8", "latin1", "cp1252"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Could not read {path} with common encodings.")

    # Some dumps of this dataset ship without a header or with slightly
    # different column names - normalise what we can.
    df.columns = [c.strip() for c in df.columns]
    return df


def _extract_year(value):
    if pd.isna(value):
        return np.nan
    m = re.search(r"(\d{4})", str(value))
    return int(m.group(1)) if m else np.nan


def _extract_duration(value):
    if pd.isna(value):
        return np.nan
    m = re.search(r"(\d+)", str(value))
    return int(m.group(1)) if m else np.nan


def _extract_votes(value):
    if pd.isna(value):
        return np.nan
    digits = re.sub(r"[^\d]", "", str(value))
    return int(digits) if digits else np.nan


def _clean_text(value):
    if pd.isna(value):
        return np.nan
    v = str(value).strip()
    return v if v else np.nan


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Basic type cleaning: numeric extraction, whitespace trimming,
    and dropping rows without a target Rating."""
    df = df.copy()

    for col in ["Name", "Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]:
        if col in df.columns:
            df[col] = df[col].apply(_clean_text)

    if "Year" in df.columns:
        df["Year"] = df["Year"].apply(_extract_year)
    if "Duration" in df.columns:
        df["Duration"] = df["Duration"].apply(_extract_duration)
    if "Votes" in df.columns:
        df["Votes"] = df["Votes"].apply(_extract_votes)
    if "Rating" in df.columns:
        df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

    # Drop rows with no target - can't train on these.
    df = df.dropna(subset=["Rating"]).reset_index(drop=True)

    # Fill remaining numeric gaps with median (computed on train split later,
    # this is just a safety net if used standalone).
    for col in ["Year", "Duration", "Votes"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Genre / Director / Actor missing -> "Unknown" bucket
    for col in ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    return df


def split_genres(genre_str: str):
    """'Drama, Romance' -> ['Drama', 'Romance']"""
    if pd.isna(genre_str) or genre_str == "Unknown":
        return ["Unknown"]
    return [g.strip() for g in str(genre_str).split(",") if g.strip()]


class TargetEncoder:
    """Smoothed mean target-encoder for a single categorical column.

    encoded_value = prior * (1 - w) + category_mean * w
    where w grows toward 1 as the category's sample count grows
    (so rare categories fall back to the global mean instead of
    memorising a single training example).
    """

    def __init__(self, smoothing: float = 10.0, min_samples_leaf: float = 1.0):
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf
        self.mapping_ = {}
        self.prior_ = None

    def fit(self, categories: pd.Series, target: pd.Series):
        self.prior_ = float(target.mean())
        stats = target.groupby(categories).agg(["mean", "count"])
        smoove = 1 / (1 + np.exp(
            -(stats["count"] - self.min_samples_leaf) / self.smoothing
        ))
        encoded = self.prior_ * (1 - smoove) + stats["mean"] * smoove
        self.mapping_ = encoded.to_dict()
        return self

    def transform_one(self, category) -> float:
        if category in self.mapping_:
            return self.mapping_[category]
        return self.prior_

    def transform(self, categories: pd.Series) -> pd.Series:
        return categories.apply(self.transform_one)


class MultiValueTargetEncoder(TargetEncoder):
    """Same idea as TargetEncoder, but for columns that can hold several
    comma-separated values per row (used for Genre). A row's encoded
    value is the average of the encodings of each individual value it
    contains.
    """

    def fit(self, multi_categories: pd.Series, target: pd.Series):
        exploded_cats, exploded_target = [], []
        for cats, t in zip(multi_categories, target):
            for c in split_genres(cats):
                exploded_cats.append(c)
                exploded_target.append(t)
        return super().fit(pd.Series(exploded_cats), pd.Series(exploded_target))

    def transform_one_multi(self, multi_value) -> float:
        cats = split_genres(multi_value)
        vals = [self.transform_one(c) for c in cats]
        return float(np.mean(vals)) if vals else self.prior_

    def transform(self, multi_categories: pd.Series) -> pd.Series:
        return multi_categories.apply(self.transform_one_multi)
