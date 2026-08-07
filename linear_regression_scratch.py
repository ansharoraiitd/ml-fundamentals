"""
WHAT THIS DOES:
Linear regression implemented from scratch with gradient descent -
no sklearn. Lets us watch the cost decrease step by step and see 
exactly what "the model is learning" means mechanically.
"""
import numpy as np 


class LinearRegressionScratch:
    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        self.lr = learning_rate 
        self.n_iterations = n_iterations 
        self.weights = None 
        self.bias = None 
        self.cost_history = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape 
        self.weights = np.zeros(n_features)   #starts at zero - any starting 
        self.bias = 0                         #point works, gradient descent
                                              #will move away from it 
        
        for i in range(self.n_iterations):
            y_pred = X @ self.weights + self.bias 

            cost = np.mean((y - y_pred) ** 2)
            self.cost_history.append(cost)

            # Gradients: how much the cost changes per unit change 
            #in each weight / the bias. These formulas come directly
            #from taking the derivative of MSE with respect to each.
            error = y_pred - y 
            dw = (2 / n_samples) * (X.T @ error)
            db = (2 / n_samples) * np.sum(error)

            #Step downhill: move opposite to the gradient direction 
            self.weights -= self.lr * dw 
            self.bias -= self.lr * db 

            if i%100 == 0:
                print(f"Iteration {i}: cost = {cost:.4f}")

        return self 

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.bias     

