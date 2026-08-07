import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.datasets import load_breast_cancer 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, log_loss 
from logistic_regression_scratch import LogisticRegressionScratch

data = load_breast_cancer(as_frame=True)
X, y = data.data.values, data.target.values 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("="*50)
print("FROM SCRATCH (no-regularization)")
print("="*50)
scratch_model = LogisticRegressionScratch(learning_rate=0.1, n_iterations=1000)
scratch_model.fit(X_train_scaled, y_train)
y_pred_scratch = scratch_model.predict(X_test_scaled)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred_scratch):.4f}")

print("\n"+"="*50)
print("SKLEARN - comparing regularization strengths")
print("="*50)
# C is INVERSE regularization strength: small C = strong regularization 
for C in [0.01, 1.0, 100.0]:
    model = LogisticRegression(C=C, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train_scaled))
    test_acc = accuracy_score(y_test, model.predict(X_test_scaled))
    weight_norm = np.linalg.norm(model.coef_)
    print(f"C={C:>6} -> train acc: {train_acc:.4f}, test acc: {test_acc:.4f}, "
          f"||weights||: {weight_norm:.3f}")


# Plot cost decreasing
plt.figure(figsize=(8, 5))
plt.plot(scratch_model.cost_history)
plt.xlabel("Iteration")
plt.ylabel("Log-loss")
plt.title("Logistic Regression: Log-loss Decreasing Over Time")
plt.savefig("logloss_convergence.png")
print("\nSaved logloss_convergence.png")
