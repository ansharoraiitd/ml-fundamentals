import numpy as np 
from sklearn.datasets import load_wine 
from sklearn.model_selection import train_test_split, cross_val_score, KFold 
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB 
from knn_naive_bayes import knn_k_sweep, compare_knn_naive_bayes 

# Wine dataset: 3 class, 13 features on very different scales 
# (e.g. "proline" ranges into hundreds, "hue" ranges under 2)
# I have deliberately picked this to make scaling problem visible.

data = load_wine(as_frame=True)
X, y = data.data, data.target 
print(f"Classes: {data.target_names}")
print(f"Feature scale examples: \n{X[['proline', 'hue']].describe()}")

print("\n" + "=" * 50)
print("UNSCALED — KNN should struggle here")
print("=" * 50)
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
unscaled_scores = cross_val_score(KNeighborsClassifier(n_neighbors=5), X, y, cv=kfold)
print(f"KNN (K=5, unscaled): {unscaled_scores.mean():.4f} ± {unscaled_scores.std():.4f}")

print("\n" + "=" * 50)
print("SCALED — KNN K-sweep")
print("=" * 50)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
best_k, _ = knn_k_sweep(X_scaled, y)

print("\n" + "=" * 50)
print("HEAD-TO-HEAD: best KNN vs Naive Bayes (both on scaled data)")
print("=" * 50)
compare_knn_naive_bayes(X_scaled, y, best_k)

# Naive Bayes doesn't actually need scaling — it works with
# probability distributions per feature, not distances. Confirm
# that directly rather than assuming it:
print("\n" + "=" * 50)
print("Does Naive Bayes care about scaling? (it shouldn't)")
print("=" * 50)
nb_unscaled = cross_val_score(GaussianNB(), X, y, cv=kfold)
nb_scaled = cross_val_score(GaussianNB(), X_scaled, y, cv=kfold)
print(f"Naive Bayes unscaled: {nb_unscaled.mean():.4f}")
print(f"Naive Bayes scaled:   {nb_scaled.mean():.4f}")