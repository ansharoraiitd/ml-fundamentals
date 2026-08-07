"""
WHAT THIS DOES:
Compare KNN across different K values, and Naive Bayes, on the same dataset-
showing the bias-variance curve for K directly, and confirming Naive Bayes' 
independence assumption doesn't tank it in practice.
"""
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.naive_bayes import GaussianNB 
from sklearn.model_selection import cross_val_score, KFold 

def knn_k_sweep(X, y, k_values=range(1, 31), cv=5):
    """
    Cross-validate KNN across a range of K values. Plots the classic 
    bias-variance U-shape curve - small K overfits, large K underfits,
    and there's a sweet spot in between.
    """

    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)
    mean_scores=[]
    std_scores=[]

    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(model, X, y, cv=kfold, scoring="accuracy")
        mean_scores.append(scores.mean())
        std_scores.append(scores.std())

    best_k = k_values[np.argmax(mean_scores)]
    print(f"Best K: {best_k} (accuracy: {max(mean_scores):.4f})")

    plt.figure(figsize=(9, 5))
    plt.errorbar(k_values, mean_scores, yerr=std_scores, capsize=3, alpha=0.7)
    plt.axvline(best_k, color="red", linestyle="--", alpha=0.5, label=f"best K={best_k}")
    plt.xlabel("K (number of neighbors)")
    plt.ylabel("Cross-validated accuracy")
    plt.title("KNN: Accuracy vs K (bias-variance tradeoff)")
    plt.legend()
    plt.savefig("knn_k_sweep.png")
    print("Saved knn_k_sweep.png")

    return best_k, mean_scores 


def compare_knn_naive_bayes(X, y, best_k, cv=5):
    """Head to head comparison using the same cross-validation toolkit from earlier."""
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)

    models={
        "KNN (unscaled)": KNeighborsClassifier(n_neighbors=best_k),
        "Gaussian Naive Bayes": GaussianNB()
    }    

    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=kfold, scoring="accuracy")
        print(f"{name}: {scores.mean():.4f} ± {scores.std():.4f}")

