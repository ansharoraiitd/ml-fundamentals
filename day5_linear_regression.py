import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_squared_error, r2_score 
from linear_regression_scratch import LinearRegressionScratch 

housing = fetch_california_housing(as_frame=True)
X, y = housing.data.values, housing.target.values 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Scaling matters A LOT for gradient descent specifically 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("=" * 50)
print("FROM-SCRATCH MODEL (gradient descent)")
print("=" * 50)
scratch_model = LinearRegressionScratch(learning_rate=0.1, n_iterations=1000)
scratch_model.fit(X_train_scaled, y_train)
y_pred_scratch = scratch_model.predict(X_test_scaled)

print(f"\nFrom-scratch R²: {r2_score(y_test, y_pred_scratch):.4f}")
print(f"From-scratch RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_scratch)):.4f}")

print("\n"+ "="*50)
print("SKLEARN MODEL (closed-form solution)")
print("="*50)
sklearn_model = LinearRegression()
sklearn_model.fit(X_train_scaled, y_train)
y_pred_sklearn = sklearn_model.predict(X_test_scaled)

print(f"Sklearn R²: {r2_score(y_test, y_pred_sklearn):.4f}")
print(f"Sklearn RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_sklearn)):.4f}")

#Plot cost decreasing over iterations - the actual "learning" happening 
plt.figure(figsize=(8, 5))
plt.plot(scratch_model.cost_history)
plt.xlabel("Iteration")
plt.ylabel("Cost (MSE)")
plt.title("Gradient Descent: Cost Decreasing Over Time")
plt.savefig("gradient_descent_cost.png")
print("\nSaved gradient_descent_cost.png")

#Diagnostics: residual plot - is the model's error random, or is there a pattern it's missing?
residuals = y_test - y_pred_sklearn 
plt.figure(figsize=(8, 5))
plt.scatter(y_pred_sklearn, residuals, alpha=0.3, s=10)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted values")
plt.ylabel("Residuals (actual - predicted)")
plt.title("Residual Plot")
plt.savefig("residual_plot.png")
print("Saved residual_plot.png")

