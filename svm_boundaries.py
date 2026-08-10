# svm_boundaries.py
"""
WHAT THIS DOES:
Visualize SVM decision boundaries directly for linear vs RBF
kernels, and sweep C to show the margin/overfitting tradeoff —
makes "kernel trick" and "soft margin" visible, not abstract.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, KFold


def plot_decision_boundary(model, X, y, ax, title=""):
    """
    Plot the decision boundary of a fitted 2D classifier by
    predicting across a fine grid covering the data — the
    boundary is wherever predictions flip from one class to another.
    """
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=25)

    # Highlight the support vectors specifically — these are the
    # ONLY points that determined this boundary
    ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1],
               s=100, facecolors="none", edgecolors="black", linewidths=1.5,
               label=f"support vectors ({len(model.support_vectors_)})")
    ax.set_title(title)
    ax.legend(fontsize=8)


def kernel_comparison(X, y, kernels=("linear", "rbf", "poly")):
    """Fit and plot multiple kernels side by side on the same data."""
    fig, axes = plt.subplots(1, len(kernels), figsize=(5 * len(kernels), 5))
    for ax, kernel in zip(axes, kernels):
        model = SVC(kernel=kernel, C=1.0)
        model.fit(X, y)
        plot_decision_boundary(model, X, y, ax, title=f"kernel='{kernel}'")
    plt.tight_layout()
    plt.savefig("svm_kernel_comparison.png")
    print("Saved svm_kernel_comparison.png")


def C_sweep(X, y, C_values=(0.01, 1, 100), kernel="rbf"):
    """Show margin width / overfitting shift as C changes."""
    fig, axes = plt.subplots(1, len(C_values), figsize=(5 * len(C_values), 5))
    for ax, C in zip(axes, C_values):
        model = SVC(kernel=kernel, C=C)
        model.fit(X, y)
        plot_decision_boundary(model, X, y, ax, title=f"C={C}")
    plt.tight_layout()
    plt.savefig("svm_C_sweep.png")
    print("Saved svm_C_sweep.png")