"""
Titanic Survival Prediction
============================
End-to-end pipeline: load -> clean -> feature engineer -> train multiple
models -> evaluate -> save best model + plots + predictions.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

RANDOM_STATE = 42
sns.set_style("whitegrid")

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv("titanic.csv")
print("Raw shape:", df.shape)
print(df.isnull().sum())

# ---------------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------------
data = df.copy()

# Title extracted from name (captures social status / age group info)
data["Title"] = data["Name"].str.extract(r",\s*([^\.]*)\.")
title_map = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
    "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare",
    "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare"
}
data["Title"] = data["Title"].replace(title_map)
data.loc[~data["Title"].isin(["Mr", "Mrs", "Miss", "Master", "Rare"]), "Title"] = "Rare"

# Family size & alone flag
data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
data["IsAlone"] = (data["FamilySize"] == 1).astype(int)

# Cabin deck (first letter); missing -> "U" (unknown)
data["Deck"] = data["Cabin"].str[0].fillna("U")

# Impute Age by median within Title/Pclass group (more accurate than global median)
data["Age"] = data.groupby(["Title", "Pclass"])["Age"].transform(
    lambda x: x.fillna(x.median())
)
data["Age"] = data["Age"].fillna(data["Age"].median())

# Fare: impute missing with median by Pclass, then log-transform (skewed)
data["Fare"] = data.groupby("Pclass")["Fare"].transform(lambda x: x.fillna(x.median()))
data["FareLog"] = np.log1p(data["Fare"])

# Embarked: fill with mode
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

# Age bands / Fare bands as extra categorical signal
data["AgeBin"] = pd.cut(data["Age"], bins=[0, 12, 18, 35, 60, 100],
                         labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"])

# ---------------------------------------------------------------
# 3. Select features & encode
# ---------------------------------------------------------------
features = ["Pclass", "Sex", "Age", "FareLog", "Embarked", "Title",
            "FamilySize", "IsAlone", "Deck", "AgeBin"]
target = "Survived"

model_df = data[features + [target]].copy()
model_df = pd.get_dummies(model_df, columns=["Sex", "Embarked", "Title", "Deck", "AgeBin"],
                           drop_first=True)

X = model_df.drop(columns=[target])
y = model_df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------
# 4. Train multiple models
# ---------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6,
                                             random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "SVM (RBF)": SVC(probability=True, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []
fitted = {}

for name, model in models.items():
    use_scaled = name in ("Logistic Regression", "SVM (RBF)")
    Xtr = X_train_scaled if use_scaled else X_train
    Xte = X_test_scaled if use_scaled else X_test

    cv_scores = cross_val_score(model, Xtr, y_train, cv=cv, scoring="accuracy")
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    probs = model.predict_proba(Xte)[:, 1]

    results.append({
        "Model": name,
        "CV Accuracy (mean)": cv_scores.mean(),
        "CV Accuracy (std)": cv_scores.std(),
        "Test Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1": f1_score(y_test, preds),
        "ROC AUC": roc_auc_score(y_test, probs),
    })
    fitted[name] = {"model": model, "preds": preds, "probs": probs, "scaled": use_scaled}

results_df = pd.DataFrame(results).sort_values("ROC AUC", ascending=False).reset_index(drop=True)
print("\n=== Model comparison ===")
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best = fitted[best_name]["model"]
best_preds = fitted[best_name]["preds"]
best_probs = fitted[best_name]["probs"]
print(f"\nBest model: {best_name}")
print("\nClassification report (best model):")
print(classification_report(y_test, best_preds, target_names=["Died", "Survived"]))

# ---------------------------------------------------------------
# 5. Feature importance (Random Forest, always fit for interpretability)
# ---------------------------------------------------------------
rf = fitted["Random Forest"]["model"]
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

# ---------------------------------------------------------------
# 6. Save artifacts
# ---------------------------------------------------------------
results_df.to_csv("model_comparison.csv", index=False)
importances.to_csv("feature_importance.csv", header=["importance"])
joblib.dump({"model": best, "scaler": scaler if fitted[best_name]["scaled"] else None,
             "columns": list(X.columns), "name": best_name}, "titanic_best_model.joblib")

summary = {
    "best_model": best_name,
    "test_accuracy": float(results_df.iloc[0]["Test Accuracy"]),
    "roc_auc": float(results_df.iloc[0]["ROC AUC"]),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X.shape[1]),
}
with open("summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# ---------------------------------------------------------------
# 7. Plots
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# Survival by sex
sns.barplot(data=df, x="Sex", y="Survived", ax=axes[0, 0], palette="Set2")
axes[0, 0].set_title("Survival Rate by Sex")
axes[0, 0].set_ylabel("Survival Rate")

# Survival by class
sns.barplot(data=df, x="Pclass", y="Survived", ax=axes[0, 1], palette="Set2")
axes[0, 1].set_title("Survival Rate by Passenger Class")

# Age distribution by survival
sns.histplot(data=data, x="Age", hue="Survived", kde=True, bins=30, ax=axes[0, 2],
             palette=["#d62728", "#2ca02c"], alpha=0.6)
axes[0, 2].set_title("Age Distribution by Survival")
axes[0, 2].legend(labels=["Survived", "Died"])

# Confusion matrix (best model)
cm = confusion_matrix(y_test, best_preds)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1, 0],
            xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"])
axes[1, 0].set_title(f"Confusion Matrix — {best_name}")
axes[1, 0].set_ylabel("Actual")
axes[1, 0].set_xlabel("Predicted")

# ROC curves for all models
for name, info in fitted.items():
    fpr, tpr, _ = roc_curve(y_test, info["probs"])
    auc = roc_auc_score(y_test, info["probs"])
    axes[1, 1].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
axes[1, 1].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[1, 1].set_title("ROC Curves")
axes[1, 1].set_xlabel("False Positive Rate")
axes[1, 1].set_ylabel("True Positive Rate")
axes[1, 1].legend(fontsize=8, loc="lower right")

# Feature importance
top_imp = importances.head(12)[::-1]
axes[1, 2].barh(top_imp.index, top_imp.values, color="#4c72b0")
axes[1, 2].set_title("Top Feature Importances (Random Forest)")

plt.tight_layout()
plt.savefig("titanic_analysis.png", dpi=150)
print("\nSaved plots to titanic_analysis.png")
print("Saved model to titanic_best_model.joblib")
print("Saved comparison table to model_comparison.csv")
