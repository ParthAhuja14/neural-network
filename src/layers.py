"""
layers.py
----------
The building blocks of the network — implemented with nothing but NumPy.

Every layer exposes the same contract:
    forward(x)          -> output, and internally caches whatever it needs
                            for the backward pass
    backward(grad_output) -> grad_input (and, for parametric layers, stores
                            gradients w.r.t. its own weights/biases)

This mirrors the interface real frameworks (PyTorch's `nn.Module`,
TensorFlow's `Layer`) use — the point of this project is to show what's
happening *inside* that abstraction.
"""

from __future__ import annotations

import numpy as np


class Layer:
    """Base class. Every layer is a differentiable function."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params_and_grads(self):
        """Yields (param, grad) pairs for layers that have learnable weights.
        Layers with no parameters (activations) simply yield nothing."""
        return
        yield  # pragma: no cover — makes this a generator with no items


class Dense(Layer):
    """
    A fully-connected layer: Z = X @ W + b

    Weight initialization uses He initialization (good default for ReLU
    networks): W ~ N(0, sqrt(2 / fan_in)).
    """

    def __init__(self, input_dim: int, output_dim: int, seed: int | None = None):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, np.sqrt(2.0 / input_dim), size=(input_dim, output_dim))
        self.b = np.zeros((1, output_dim))

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        self._x_cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_cache = x
        return x @ self.W + self.b

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        x = self._x_cache
        batch_size = x.shape[0]

        # dL/dW = X^T . dL/dZ   (averaged over the batch)
        self.dW = (x.T @ grad_output) / batch_size
        # dL/db = sum over batch of dL/dZ
        self.db = grad_output.sum(axis=0, keepdims=True) / batch_size
        # dL/dX = dL/dZ . W^T   (what gets passed to the previous layer)
        grad_input = grad_output @ self.W.T
        return grad_input

    def params_and_grads(self):
        yield self.W, self.dW
        yield self.b, self.db


class ReLU(Layer):
    """f(x) = max(0, x).  f'(x) = 1 if x > 0 else 0."""

    def __init__(self):
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * self._mask


class Sigmoid(Layer):
    """f(x) = 1 / (1 + e^-x).  f'(x) = f(x) * (1 - f(x))."""

    def __init__(self):
        self._out_cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        self._out_cache = out
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        out = self._out_cache
        return grad_output * out * (1 - out)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically-stable softmax: subtract the row-max before exponentiating
    so large logits don't overflow `exp`."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
