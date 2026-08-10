# day5_week2_boosting.py
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from boosting import compare_boosting_methods, staged_error_curve, learning_rate_vs_n_estimators

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

print("=" * 50)
print("ADABOOST vs GRADIENT BOOSTING vs XGBOOST")
print("=" * 50)
compare_boosting_methods(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n" + "=" * 50)
print("STAGED ERROR — does more boosting always help?")
print("=" * 50)
staged_error_curve(X_train, y_train, X_test, y_test)

print("\n" + "=" * 50)
print("LEARNING RATE vs N_ESTIMATORS TRADEOFF")
print("=" * 50)
learning_rate_vs_n_estimators(X, y)