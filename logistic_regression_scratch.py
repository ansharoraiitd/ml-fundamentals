"""
WHAT THIS DOES:
Logistic regression from sratch - sigmoid + log-loss + gradient descent,
with optimal L2 regularization. Reuses the same gradient descent structure 
as before's linear regression, adapted for classification.
"""
import numpy as np 


class LogisticRegressionScratch:
    def __init__(self, learning_rate: float = 0.1, n_iterations: int = 1000, l2_penalty: float = 0.0):
        self.lr = learning_rate 
        self.n_iterations = n_iterations 
        self.l2_penalty = l2_penalty   # 0 = no regularization 
        self.weights = None 
        self.bias = None 
        self.cost_history = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        # Clip z to avoid overflow in exp() for extreme values - 
        # a real numerical-stability detail
        z = np.clip(z, -500, 500)
        return 1/(1 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape 
        self.weights = np.zeros(n_features)
        self.bias = 0

        for i in range(self.n_iterations):
            z = X @ self.weights + self.bias 
            y_pred = self._sigmoid(z)

            #Log-loss, with tiny epsilon to avoid log(0)
            eps = 1e-15
            y_pred_clipped = np.clip(y_pred, eps, 1-eps)
            cost = -np.mean(
                y * np.log(y_pred_clipped) + (1-y) * np.log(1 - y_pred_clipped)
            )        
            #L2 penalty added to the reported cost (doesn't include bias - 
            #standard convention, only weights are regularized)
            cost += (self.l2_penalty / (2 * n_samples)) * np.sum(self.weights ** 2)
            self.cost_history.append(cost)

            error = y_pred - y 
            dw = (1 / n_samples) * (X.T @ error) + (self.l2_penalty / n_samples) * self.weights
            db = (1 / n_samples) * np.sum(error)

            self.weights -= self.lr * dw 
            self.bias -= self.lr * db 

            if i%100 == 0:
                print(f"Iteration {i}: log-loss = {cost:.4f}")

        return self 

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(X@self.weights + self.bias)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)





