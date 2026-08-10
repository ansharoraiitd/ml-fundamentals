# model_selection_framework.py
"""
WHAT THIS DOES:
Benchmarks every algorithm from this week (KNN through CatBoost)
on the same dataset — accuracy, stability (std), and speed — so
model choice becomes a data-driven comparison, not a guess.
"""
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def benchmark_all_models(X, y, cv=5):
    """
    Fit every Week 2 algorithm with sensible default settings,
    time it, cross-validate it, and return a ranked comparison
    table — the actual artifact worth keeping for interview prep.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)

    models = {
        "KNN": (KNeighborsClassifier(n_neighbors=5), X_scaled),
        "Naive Bayes": (GaussianNB(), X),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, random_state=42), X),
        "SVM (RBF)": (SVC(kernel="rbf", C=1.0), X_scaled),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42), X),
        "AdaBoost": (AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1), n_estimators=100, random_state=42
        ), X),
        "Gradient Boosting": (GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, random_state=42
        ), X),
        "XGBoost": (XGBClassifier(
            n_estimators=100, learning_rate=0.1, random_state=42, eval_metric="logloss"
        ), X),
        "LightGBM": (LGBMClassifier(
            n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1
        ), X),
        "CatBoost": (CatBoostClassifier(
            iterations=100, learning_rate=0.1, random_state=42, verbose=0
        ), X),
    }

    results = []
    for name, (model, data) in models.items():
        start = time.time()
        scores = cross_val_score(model, data, y, cv=kfold, scoring="accuracy")
        elapsed = time.time() - start

        results.append({
            "Model": name,
            "Mean Accuracy": scores.mean(),
            "Std": scores.std(),
            "Time (s)": elapsed,
        })
        print(f"{name:<20} acc={scores.mean():.4f} ± {scores.std():.4f}   time={elapsed:.2f}s")

    df = pd.DataFrame(results).sort_values("Mean Accuracy", ascending=False)
    return df