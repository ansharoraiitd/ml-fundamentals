# random_forest.py
"""
WHAT THIS DOES:
Compares a single tree vs a bagged ensemble vs a full Random
Forest, isolating exactly what each layer of randomness buys you.
Also demonstrates the out-of-bag score as a free validation
estimate.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score, KFold


def compare_single_vs_bagged_vs_forest(X, y, n_estimators=100, cv=5):
    """
    Isolates the two sources of variance reduction:
    - single deep tree: high variance baseline
    - bagged trees (row sampling only, all features every split): first fix
    - random forest (row + feature sampling): second fix on top
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)

    models = {
        "Single deep tree": DecisionTreeClassifier(random_state=42),
        "Bagged trees (rows only)": BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=n_estimators, random_state=42
        ),
        "Random Forest (rows + features)": RandomForestClassifier(
            n_estimators=n_estimators, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=kfold, scoring="accuracy")
        results[name] = scores
        print(f"{name}:")
        print(f"  mean: {scores.mean():.4f}   std: {scores.std():.4f}")

    return results


def n_estimators_curve(X, y, n_values=(1, 5, 10, 25, 50, 100, 200), cv=5):
    """
    How much does accuracy (and its stability) improve as you add
    more trees to the forest? Expect fast gains early, then
    diminishing returns — this directly informs how many trees
    are actually worth paying compute for.
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)
    means, stds = [], []

    for n in n_values:
        model = RandomForestClassifier(n_estimators=n, random_state=42)
        scores = cross_val_score(model, X, y, cv=kfold, scoring="accuracy")
        means.append(scores.mean())
        stds.append(scores.std())
        print(f"  n_estimators={n:>4}: {scores.mean():.4f} ± {scores.std():.4f}")

    plt.figure(figsize=(9, 5))
    plt.errorbar(n_values, means, yerr=stds, marker="o", capsize=3)
    plt.xlabel("Number of trees (n_estimators)")
    plt.ylabel("Cross-validated accuracy")
    plt.title("Random Forest: Accuracy vs Number of Trees")
    plt.xscale("log")
    plt.savefig("rf_n_estimators_curve.png")
    print("Saved rf_n_estimators_curve.png")


def oob_vs_cv_check(X, y, n_estimators=200):
    """
    Confirm the out-of-bag score actually approximates cross-
    validation — proving it's a legitimate free validation
    estimate, not just a theoretical claim.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators, oob_score=True, random_state=42
    )
    model.fit(X, y)

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        RandomForestClassifier(n_estimators=n_estimators, random_state=42),
        X, y, cv=kfold
    )

    print(f"OOB score:        {model.oob_score_:.4f}")
    print(f"5-fold CV mean:    {cv_scores.mean():.4f}")
    print(f"Difference:        {abs(model.oob_score_ - cv_scores.mean()):.4f}  "
          f"(should be small — OOB is a real substitute for CV)")

    return model