# day4_week2_random_forest.py
from sklearn.datasets import load_wine
from random_forest import (
    compare_single_vs_bagged_vs_forest,
    n_estimators_curve,
    oob_vs_cv_check,
)

data = load_wine(as_frame=True)
X, y = data.data, data.target

print("=" * 50)
print("SINGLE TREE vs BAGGED vs RANDOM FOREST")
print("=" * 50)
compare_single_vs_bagged_vs_forest(X, y)

print("\n" + "=" * 50)
print("HOW MANY TREES ARE ACTUALLY WORTH IT?")
print("=" * 50)
n_estimators_curve(X, y)

print("\n" + "=" * 50)
print("OOB SCORE vs CROSS-VALIDATION — is OOB a legit free estimate?")
print("=" * 50)
rf_model = oob_vs_cv_check(X, y)

print("\n" + "=" * 50)
print("FEATURE IMPORTANCE — averaged across the whole forest")
print("=" * 50)
importances = rf_model.feature_importances_
for name, imp in sorted(zip(X.columns, importances), key=lambda t: -t[1])[:8]:
    print(f"  {name}: {imp:.4f}")