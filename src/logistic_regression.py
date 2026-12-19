from typing import Optional, cast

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


    def compute_gradients(self, X: csr_matrix, probs: np.ndarray, y: np.ndarray, class_weights: Optional[np.ndarray] = None, l2: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """computes the gradients from the probability matrix"""
        error = probs.copy()
        error[np.arange(len(y)), y] -= 1

        if class_weights is not None:
            error *= class_weights[y, None]

        dW = (X.T @ error) / len(y) + l2 * self.W
        db = np.mean(error, axis=0)

        return (dW, db)


    def update_parameters(self, dW: np.ndarray, db: np.ndarray, learning_rate: float) -> None:
        """performs gradient descent on gradients found"""
        self.W -= learning_rate * dW
        self.b -= learning_rate * db


    def fit(
        self,
        X: csr_matrix,
        y: np.ndarray,
        learning_rate: float = 1.0,
        epochs: int = 100,
        class_weight_alpha: float = 0.0,
        l2: float = 0.0,
        batch_size: Optional[int] = None,
        seed: int = 42
    ) -> list[float]:
        """trains a model using either full-batch or mini-batch gradient descent"""
        loss_history = []

        class_weights = (self.compute_class_weights(y, class_weight_alpha) if class_weight_alpha != 0 else None)

        if batch_size is None:
            batch_size = len(y)
        
        rng = np.random.default_rng(seed)


        for epoch in range(epochs):
            epoch_loss = 0.0
            indices = rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                batch_indices = indices[start:start + batch_size]
                X_batch = cast(csr_matrix, X[batch_indices])
                y_batch = y[batch_indices]
                Z = self.forward(X_batch)
                probs = self.softmax(Z)
                loss = self.cross_entropy(probs, y_batch, class_weights) + self.l2_penalty(l2)
                epoch_loss += loss * len(y_batch)
                (dW, db) = self.compute_gradients(X_batch, probs, y_batch, class_weights, l2)
                self.update_parameters(dW, db, learning_rate)
            loss_history.append(epoch_loss / len(y))

        return loss_history


    def compute_class_weights(self, y: np.ndarray, alpha: float) -> np.ndarray:
        """determines seperate weights for classes to avoid excessive bias towards a more popular class in a corpus"""
        N = len(y)
        C = self.b.shape[0]
        counts = np.bincount(y, minlength=C)
        return (N / (C * counts))**alpha


    def l2_penalty(self, l2: float) -> float:
        """calculates an l2-penalty for regularization"""
        return float((l2 / 2) * np.sum(self.W**2))