# boosting.py
"""
WHAT THIS DOES:
Compares AdaBoost, Gradient Boosting, and XGBoost head to head,
visualizes staged (round-by-round) error reduction to make
"sequential correction" concrete, and demonstrates the learning
rate / n_estimators tradeoff.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from xgboost import XGBClassifier


def compare_boosting_methods(X, y, cv=5):
    """Head-to-head: AdaBoost vs Gradient Boosting vs XGBoost."""
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)

    models = {
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1), n_estimators=100,
            random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            random_state=42, eval_metric="logloss"
        ),
    }

    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=kfold, scoring="accuracy")
        print(f"{name}: {scores.mean():.4f} ± {scores.std():.4f}")


def staged_error_curve(X_train, y_train, X_test, y_test, n_estimators=150):
    """
    Plot error after EACH boosting round — makes 'each tree fixes
    the previous mistakes' visible as a literal declining curve,
    using sklearn's staged_predict which gives predictions at
    every intermediate round, not just the final ensemble.
    """
    model = GradientBoostingClassifier(
        n_estimators=n_estimators, learning_rate=0.1, max_depth=3, random_state=42
    )
    model.fit(X_train, y_train)

    train_errors = []
    test_errors = []
    for train_pred, test_pred in zip(
        model.staged_predict(X_train), model.staged_predict(X_test)
    ):
        train_errors.append(1 - np.mean(train_pred == y_train))
        test_errors.append(1 - np.mean(test_pred == y_test))

    plt.figure(figsize=(9, 5))
    plt.plot(train_errors, label="Training error")
    plt.plot(test_errors, label="Test error")
    plt.xlabel("Boosting round (number of trees added)")
    plt.ylabel("Error rate")
    plt.title("Gradient Boosting: Error After Each Round")
    plt.legend()
    plt.savefig("boosting_staged_error.png")
    print("Saved boosting_staged_error.png")

    min_test_round = int(np.argmin(test_errors))
    print(f"Test error is lowest at round {min_test_round} "
          f"(error={test_errors[min_test_round]:.4f})")
    print(f"Final round {n_estimators}: test error={test_errors[-1]:.4f} "
          f"{'— OVERFITTING PAST THE MINIMUM' if test_errors[-1] > test_errors[min_test_round] else ''}")


def learning_rate_vs_n_estimators(X, y, cv=5):
    """
    The shrinkage tradeoff: small learning rate + many trees vs
    large learning rate + few trees. Both CAN reach similar
    accuracy — but not always similar generalization.
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)
    configs = [
        (0.3, 20, "high lr, few trees"),
        (0.1, 100, "medium lr, medium trees"),
        (0.01, 500, "low lr, many trees"),
    ]

    for lr, n_est, label in configs:
        model = GradientBoostingClassifier(
            n_estimators=n_est, learning_rate=lr, max_depth=3, random_state=42
        )
        scores = cross_val_score(model, X, y, cv=kfold, scoring="accuracy")
        print(f"  {label:<28} (lr={lr}, n={n_est}): "
              f"{scores.mean():.4f} ± {scores.std():.4f}")