# day3_week2_svm.py
import numpy as np
from sklearn.datasets import make_circles, make_classification
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from svm_boundaries import kernel_comparison, C_sweep

# Part 1: the concentric-circles case from the explanation above —
# a linear kernel CANNOT separate this, RBF can
print("=" * 50)
print("LINEAR vs RBF on non-linearly-separable data")
print("=" * 50)
X_circles, y_circles = make_circles(n_samples=300, noise=0.1, factor=0.4, random_state=42)
kernel_comparison(X_circles, y_circles, kernels=("linear", "rbf", "poly"))

# Part 2: C sweep on a noisier, overlapping dataset — makes the
# soft-margin tradeoff visible
print("\n" + "=" * 50)
print("C SWEEP — margin width vs overfitting")
print("=" * 50)
X_class, y_class = make_classification(
    n_samples=300, n_features=2, n_redundant=0, n_informative=2,
    n_clusters_per_class=1, class_sep=1.0, flip_y=0.1, random_state=42
)
C_sweep(X_class, y_class, C_values=(0.01, 1, 100))

# Part 3: real dataset — confirm kernel choice matters quantitatively,
# not just visually, and that scaling matters here too (distance-based
# again, like KNN)
print("\n" + "=" * 50)
print("REAL DATA: breast cancer, scaled vs unscaled, linear vs RBF")
print("=" * 50)
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
X_real, y_real = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X_real, y_real, test_size=0.2, random_state=42, stratify=y_real
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
for label, Xtr in [("unscaled", X_train), ("scaled", X_train_scaled)]:
    for kernel in ("linear", "rbf"):
        model = SVC(kernel=kernel, C=1.0)
        scores = cross_val_score(model, Xtr, y_train, cv=kfold)
        print(f"  {label:>10} | kernel={kernel:<6} | {scores.mean():.4f} ± {scores.std():.4f}")