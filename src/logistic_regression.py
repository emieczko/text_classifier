from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix


class LogisticRegression:
    def __init__(self, num_features: int, num_classes: int):
        """initializes the weight and bias"""
        self.W = np.zeros((num_features, num_classes)) # matrix
        self.b = np.zeros(num_classes) # vector


    def forward(self, X: csr_matrix) -> np.ndarray:
        """forward pass"""
        return X @ self.W + self.b


    def softmax(self, Z: np.ndarray) -> np.ndarray:
        """performs softmax on an array"""
        max_val = np.max(Z, axis=1, keepdims=True)

        shifted = Z - max_val
        exp_Z = np.exp(shifted)
        denom = np.sum(exp_Z, axis=1, keepdims=True)
        probs = exp_Z / denom
        return probs


    def cross_entropy(self, probs: np.ndarray, y: np.ndarray, class_weights: Optional[np.ndarray] = None) -> float:
        """calculates cross-entropy loss given predicted probs and correct choices"""
        correct = probs[np.arange(len(y)), y]
        logs = np.log(np.clip(correct, 1e-15, 1.0))

        if class_weights is not None:
            logs *= class_weights[y]

        return float(-np.mean(logs))


    def compute_gradients(self, X: csr_matrix, probs: np.ndarray, y: np.ndarray, class_weights: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        """computes the gradients from the probability matrix"""
        error = probs.copy()
        error[np.arange(len(y)), y] -= 1

        if class_weights is not None:
            error *= class_weights[y, None]

        dW = (X.T @ error) / len(y)
        db = np.mean(error, axis=0)

        return (dW, db)


    def update_parameters(self, dW: np.ndarray, db: np.ndarray, learning_rate: float) -> None:
        """performs gradient descent on gradients found"""
        self.W -= learning_rate * dW
        self.b -= learning_rate * db


    def fit(self, X: csr_matrix, y: np.ndarray, learning_rate: float = 1.0, epochs: int = 100, class_weight_alpha: float = 0.0) -> list[float]:
        """full-batch gradient descent training loop"""
        loss_history = []

        class_weights = (self.compute_class_weights(y, class_weight_alpha) if class_weight_alpha != 0 else None)

        for epoch in range(epochs):
            Z = self.forward(X)
            probs = self.softmax(Z)
            loss = self.cross_entropy(probs, y, class_weights)
            loss_history.append(loss)
            (dW, db) = self.compute_gradients(X, probs, y, class_weights)
            self.update_parameters(dW, db, learning_rate)

        return loss_history


    def compute_class_weights(self, y: np.ndarray, alpha: float) -> np.ndarray:
        N = len(y)
        C = self.b.shape[0]
        counts = np.bincount(y, minlength=C)
        return (N / (C * counts))**alpha
