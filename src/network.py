"""
network.py
-----------
Stacks Dense + activation layers into a full feedforward network and
orchestrates forward propagation, backpropagation, and mini-batch training.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import List

import numpy as np

from src.layers import Dense, ReLU, Sigmoid, Layer, softmax
from src.losses import cross_entropy_loss
from src.optimizers import Adam, SGD

ACTIVATION_REGISTRY = {"relu": ReLU, "sigmoid": Sigmoid}
OPTIMIZER_REGISTRY = {"adam": Adam, "sgd": SGD}


@dataclass
class TrainingHistory:
    train_loss: List[float] = field(default_factory=list)
    train_accuracy: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_accuracy: List[float] = field(default_factory=list)


class NeuralNetwork:
    """
    A configurable multi-layer perceptron.

    Example:
        net = NeuralNetwork(layer_sizes=[64, 32, 16, 10],
                             activations=["relu", "relu"],
                             seed=42)
        history = net.fit(X_train, y_train, X_val, y_val, epochs=100)
        predictions = net.predict(X_test)
    """

    def __init__(self, layer_sizes: List[int], activations: List[str], seed: int | None = None):
        if len(activations) != len(layer_sizes) - 2:
            raise ValueError(
                "activations must have exactly len(layer_sizes) - 2 entries "
                "(one per hidden layer; the output layer uses softmax implicitly)."
            )

        self.layer_sizes = layer_sizes
        self.layers: List[Layer] = []

        seed_counter = itertools.count(seed if seed is not None else 0)
        for i in range(len(layer_sizes) - 1):
            self.layers.append(
                Dense(layer_sizes[i], layer_sizes[i + 1], seed=next(seed_counter))
            )
            if i < len(activations):
                activation_cls = ACTIVATION_REGISTRY[activations[i]]
                self.layers.append(activation_cls())

    # ------------------------------------------------------------------ #
    # Forward / backward
    # ------------------------------------------------------------------ #
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Runs the input through every layer, returning raw logits
        (pre-softmax) from the final Dense layer."""
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad_logits: np.ndarray) -> None:
        """Propagates the loss gradient backward through every layer in
        reverse order, populating each Dense layer's .dW / .db."""
        grad = grad_logits
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def _all_params_and_grads(self):
        for layer in self.layers:
            yield from layer.params_and_grads()

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = self.forward(x)
        return softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        X_train: np.ndarray,
        y_train_onehot: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val_onehot: np.ndarray | None = None,
        epochs: int = 100,
        batch_size: int = 32,
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        verbose: bool = True,
        seed: int | None = None,
    ) -> TrainingHistory:
        opt_cls = OPTIMIZER_REGISTRY[optimizer]
        opt = opt_cls(learning_rate=learning_rate)

        rng = np.random.default_rng(seed)
        history = TrainingHistory()
        n_samples = X_train.shape[0]

        start = time.time()
        for epoch in range(1, epochs + 1):
            permutation = rng.permutation(n_samples)
            X_shuffled = X_train[permutation]
            y_shuffled = y_train_onehot[permutation]

            epoch_losses = []
            for start_idx in range(0, n_samples, batch_size):
                end_idx = start_idx + batch_size
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]

                logits = self.forward(X_batch)
                loss, grad_logits = cross_entropy_loss(logits, y_batch)
                self.backward(grad_logits)
                opt.step(self._all_params_and_grads())

                epoch_losses.append(loss)

            train_loss = float(np.mean(epoch_losses))
            train_acc = self._accuracy(X_train, y_train_onehot)
            history.train_loss.append(train_loss)
            history.train_accuracy.append(train_acc)

            log_line = f"Epoch {epoch:3d}/{epochs} | train_loss={train_loss:.4f} | train_acc={train_acc:.4f}"

            if X_val is not None and y_val_onehot is not None:
                val_logits = self.forward(X_val)
                val_loss, _ = cross_entropy_loss(val_logits, y_val_onehot)
                val_acc = self._accuracy(X_val, y_val_onehot)
                history.val_loss.append(val_loss)
                history.val_accuracy.append(val_acc)
                log_line += f" | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"

            if verbose and (epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs):
                print(log_line)

        if verbose:
            print(f"\nTraining completed in {time.time() - start:.2f}s")

        return history

    def _accuracy(self, X: np.ndarray, y_onehot: np.ndarray) -> float:
        predictions = self.predict(X)
        true_labels = np.argmax(y_onehot, axis=1)
        return float(np.mean(predictions == true_labels))

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        params = {}
        dense_idx = 0
        for layer in self.layers:
            if isinstance(layer, Dense):
                params[f"W{dense_idx}"] = layer.W
                params[f"b{dense_idx}"] = layer.b
                dense_idx += 1
        np.savez(path, layer_sizes=np.array(self.layer_sizes), **params)

    @classmethod
    def load(cls, path: str, activations: List[str]) -> "NeuralNetwork":
        data = np.load(path)
        layer_sizes = data["layer_sizes"].tolist()
        net = cls(layer_sizes=layer_sizes, activations=activations)

        dense_idx = 0
        for layer in net.layers:
            if isinstance(layer, Dense):
                layer.W = data[f"W{dense_idx}"]
                layer.b = data[f"b{dense_idx}"]
                dense_idx += 1
        return net
