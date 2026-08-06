import numpy as np 
from sklearn.datasets import make_classification 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LogisticRegression
from classification_metrics import full_report, plot_roc_and_pr 

#Now I will build a deliberately imbalanced dataset (95% class 0, 5% class 1)
# so the ROC vs PR disagreement is visible, not hypothetical 

X, y = make_classification(
    n_samples=5000, n_features=10, n_informative=5, 
    weights=[0.95, 0.05], random_state=42
)
print(f"Class balance: {np.bincount(y)} -> {y.mean()*100:.1f}% positive")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y 
)

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n" + "=" * 50)
print("IMBALANCED DATASET (95/5 split)")
print("=" * 50)
full_report(y_test, y_pred, y_proba)
plot_roc_and_pr(y_test, y_proba, title="imbalanced")

