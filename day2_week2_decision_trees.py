from sklearn.datasets import load_breast_cancer 
from sklearn.model_selection import train_test_split 
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt 
from decision_trees import gini_impurity, depth_sweep, feature_importance_report

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target 

#Manual Gini check - confirming the formula against a known case 
print("=" * 50)
print("MANUAL GINI CHECK")
print("=" * 50)
print(f"Pure node [50, 0]:  Gini = {gini_impurity([50, 0]):.4f}  (expect 0.0)")
print(f"50/50 node [25, 25]: Gini = {gini_impurity([25, 25]):.4f}  (expect 0.5)")
print(f"This dataset's actual class split {list(y.value_counts())}: "
      f"Gini = {gini_impurity(list(y.value_counts())):.4f}")

print("\n" + "=" * 50)
print("DEPTH SWEEP — finding the overfitting point")
print("=" * 50)
best_depth = depth_sweep(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n" + "=" * 50)
print(f"FITTING FINAL TREE at best depth ({best_depth})")
print("="*50)
best_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
best_tree.fit(X_train, y_train)
print(f"Test accuracy: {best_tree.score(X_test, y_test):.4f}")

feature_importance_report(best_tree, X.columns)

# Visualize the actual tree structure — top 3 levels only,
# a full tree is unreadable but this makes the split logic visible
print("\n" + "=" * 50)
print("VISUALIZING TREE (top 3 levels)")
print("=" * 50)
plt.figure(figsize=(20, 10))
plot_tree(best_tree, max_depth=3, feature_names=X.columns,
          class_names=data.target_names, filled=True, fontsize=8)
plt.savefig("tree_visualization.png", dpi=150, bbox_inches="tight")
print("Saved tree_visualization.png")
