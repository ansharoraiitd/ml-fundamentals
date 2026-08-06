import numpy as np 
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier 
from model_evaluation import plot_bias_variance, cross_validate_model 

#Part 1: visualizing the bias-variance on synthetic curved data 
np.random.seed(42)
X = np.sort(np.random.rand(60, 1) * 6 - 3, axis=0)
y = np.sin(X).ravel() + np.random.normal(0, 0.3, X.shape[0])

plot_bias_variance(X, y, degrees=(1, 4, 15))

#Part 2: cross-validate a shallow tree vs a deep tree on real data - 
#same comparison, in classification form 
data = load_breast_cancer(as_frame=True)
X_real, y_real = data.data, data.target 

print("\n" + "="*50)
print("SHALLOW TREE (max_depth=2) - expect underfitting")
print("="*50)
shallow_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
cross_validate_model(shallow_tree, X_real, y_real)

print("\n" + "=" * 50)
print("DEEP TREE (no max_depth) — expect overfitting")
print("=" * 50)
deep_tree = DecisionTreeClassifier(random_state=42)
cross_validate_model(deep_tree, X_real, y_real)

print("\n" + "=" * 50)
print("MODERATE TREE (max_depth=5) — the sweet spot")
print("=" * 50)
moderate_tree = DecisionTreeClassifier(max_depth=5, random_state=42)
cross_validate_model(moderate_tree, X_real, y_real)