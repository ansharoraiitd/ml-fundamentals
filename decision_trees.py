"""
WHAT THIS DOES:
Visualize Gini impurity directly, compare tree depths for overfitting, and 
extract feature importances - makes "what is a decision tree actually doing"
concrete instead of abstract.
"""
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import cross_val_score, KFold 


def gini_impurity(class_counts: list) -> float:
    """
    Manual Gini calculation - so 'impurity' can be computed by hand from a set of 
    class counts in a node.
    """
    total = sum(class_counts)
    if total == 0: 
        return 0.0
    proportions = [c / total for c in class_counts]
    return 1 - sum(p ** 2 for p in proportions)


def depth_sweep(X, y, depths=range(1, 16), cv=5):
    """
    Cross-validate tree depth - same bias-variance U-shape as before's 
    KNN K-sweep, different algorithm, same underlying pattern.
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)
    train_scores, val_scores = [], []

    for depth in depths:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        val = cross_val_score(model, X, y, cv=kfold, scoring="accuracy")
        model.fit(X, y) 
        train_acc = model.score(X, y)   #accuracy on the same data it trained on 
        
        train_scores.append(train_acc)
        val_scores.append(val.mean())

    plt.figure(figsize=(9, 5))
    plt.plot(depths, train_scores, marker="o", label="Training accuracy")
    plt.plot(depths, val_scores, marker="o", label="Cross-val accuracy")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.title("Decision Tree: Training vs Validation Accuracy by Depth")
    plt.legend()
    plt.savefig("tree_depth_sweep.png")
    print("Saved tree_depth_sweep.png")

    gap = np.array(train_scores) - np.array(val_scores)
    best_depth = depths[np.argmax(val_scores)]
    print(f"Best depth (by cross-val): {best_depth}")
    print(f"Train-val gap at that depth: {gap[best_depth - 1]:.4f}")

    return best_depth 

def feature_importance_report(model, feature_names, top_n=10):
    """
    Which features did the tree actually rely on? Importance here
    means: how much did splits on this feature reduce impurity,
    summed across the whole tree. 
    """
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:top_n]
    print("\nTop features by importance:")
    for i in order:
        print(f"{feature_names[i]}: {importances[i]:.4f}")



