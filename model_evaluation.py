"""
WHAT THIS DOES:
Visualize bias-variance tradeoff directly, and provide a reusable 
cross-validation function for every model going forward.
"""
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.model_selection import cross_val_score, KFold 
from sklearn.pipeline import make_pipeline 
from sklearn.preprocessing import PolynomialFeatures, StandardScaler 
from sklearn.linear_model import LinearRegression 


def plot_bias_variance(X, y, degrees=(1, 4, 15)):
    """
    Fit polynomial regression at increasing complexity and plot 
    the fits side by side - makes underfitting vs overfitting 
    visually undeniable instead of abstract.
    """
    fig, axes = plt.subplots(1, len(degrees), figsize=(15, 4))
    X_plot = np.linspace(X.min(), X.max(), 200).reshape(-1,1)

    for ax, degree in zip(axes, degrees):
        model = make_pipeline(
            PolynomialFeatures(degree),
            StandardScaler(),
            LinearRegression()
        )
        model.fit(X, y)
        y_plot = model.predict(X_plot)

        ax.scatter(X, y, alpha=0.4, s=15, label="data")
        ax.plot(X_plot, y_plot, color="red", label=f"degree={degree}")
        ax.set_title(f"Degree {degree}")
        ax.legend()

    plt.tight_layout()
    plt.savefig("bias_variance_demo.png")
    print("Saved bias_variance_demo.png — open it and look at all 3 plots")


def cross_validate_model(model, X, y, cv=5, scoring="accuracy"):
    """
    K-fold cross-validation. Returns mean AND std — std matters
    as much as the mean, since it tells you how stable the
    model's performance is across different data splits.
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=kfold, scoring=scoring)

    print(f"\n{cv}-fold CV ({scoring}):")
    print(f" Scores per fold: {np.round(scores, 3)}")
    print(f" Mean: {scores.mean():.3f}")
    print(f" Std:  {scores.std():.3f}")
    print(f" → Report as: {scores.mean():.3f} ± {scores.std():.3f}")

    return scores 
