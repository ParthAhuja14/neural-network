"""
test_network.py
-----------------
Unit tests for the from-scratch network — including GRADIENT CHECKING,
the standard technique for proving a hand-derived backpropagation
implementation is mathematically correct.

Gradient checking works by comparing:
    1. The ANALYTIC gradient — computed by our backward() implementation
    2. The NUMERICAL gradient — approximated via finite differences:

           dL/dW[i,j] ≈ (L(W[i,j] + eps) - L(W[i,j] - eps)) / (2 * eps)

If backprop is implemented correctly, these two should agree to within a
tiny relative error (~1e-7 for float64). This is the single most important
test in this repository: it's proof the math is right, not just that the
code runs without crashing.

Run with:
    pytest -v
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.layers import Dense, ReLU, Sigmoid, softmax
from src.losses import cross_entropy_loss
from src.network import NeuralNetwork
from src.optimizers import SGD, Adam
from src.utils import one_hot_encode, confusion_matrix, classification_report


def numerical_gradient(f, param: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """Central-difference numerical gradient of scalar function f() w.r.t. `param`."""
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        original_value = param[idx]

        param[idx] = original_value + epsilon
        loss_plus = f()

        param[idx] = original_value - epsilon
        loss_minus = f()

        param[idx] = original_value  # restore
        grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)
        it.iternext()
    return grad


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    numerator = np.linalg.norm(a - b)
    denominator = np.linalg.norm(a) + np.linalg.norm(b) + 1e-12
    return float(numerator / denominator)


# ---------------------------------------------------------------------- #
# Gradient checking — the core correctness proof
# ---------------------------------------------------------------------- #

@pytest.fixture
def tiny_network():
    """A small network — big enough to be non-trivial, small enough that
    numerical gradient checking runs in well under a second."""
    np.random.seed(0)
    net = NeuralNetwork(layer_sizes=[5, 4, 3], activations=["relu"], seed=1)
    X = np.random.randn(6, 5)
    y_labels = np.random.randint(0, 3, size=6)
    y_onehot = one_hot_encode(y_labels, 3)
    return net, X, y_onehot


def test_gradient_check_dense_weights(tiny_network):
    net, X, y_onehot = tiny_network

    def compute_loss():
        logits = net.forward(X)
        loss, _ = cross_entropy_loss(logits, y_onehot)
        return loss

    # Analytic gradient via backprop
    logits = net.forward(X)
    _, grad_logits = cross_entropy_loss(logits, y_onehot)
    net.backward(grad_logits)

    dense_layers = [l for l in net.layers if isinstance(l, Dense)]

    for layer in dense_layers:
        analytic_grad = layer.dW.copy()  # already averaged over the batch, matching compute_loss()'s mean loss
        numeric_grad = numerical_gradient(compute_loss, layer.W)

        err = relative_error(analytic_grad, numeric_grad)
        assert err < 1e-5, f"Gradient check FAILED for a Dense layer's weights: relative error = {err}"


def test_gradient_check_dense_bias(tiny_network):
    net, X, y_onehot = tiny_network

    def compute_loss():
        logits = net.forward(X)
        loss, _ = cross_entropy_loss(logits, y_onehot)
        return loss

    logits = net.forward(X)
    _, grad_logits = cross_entropy_loss(logits, y_onehot)
    net.backward(grad_logits)

    dense_layers = [l for l in net.layers if isinstance(l, Dense)]

    for layer in dense_layers:
        analytic_grad = layer.db.copy()
        numeric_grad = numerical_gradient(compute_loss, layer.b)
        err = relative_error(analytic_grad, numeric_grad)
        assert err < 1e-5, f"Gradient check FAILED for a Dense layer's bias: relative error = {err}"


# ---------------------------------------------------------------------- #
# Layer-level unit tests
# ---------------------------------------------------------------------- #

def test_relu_forward_zeroes_negatives():
    relu = ReLU()
    x = np.array([[-2.0, -0.5, 0.0, 1.5, 3.0]])
    out = relu.forward(x)
    assert np.array_equal(out, np.array([[0.0, 0.0, 0.0, 1.5, 3.0]]))


def test_relu_backward_blocks_gradient_for_negative_inputs():
    relu = ReLU()
    x = np.array([[-1.0, 2.0]])
    relu.forward(x)
    grad_out = np.array([[1.0, 1.0]])
    grad_in = relu.backward(grad_out)
    assert np.array_equal(grad_in, np.array([[0.0, 1.0]]))


def test_sigmoid_output_range():
    sigmoid = Sigmoid()
    x = np.array([[-100.0, 0.0, 100.0]])
    out = sigmoid.forward(x)
    assert np.all(out >= 0.0) and np.all(out <= 1.0)
    assert np.isclose(out[0, 1], 0.5)


def test_softmax_rows_sum_to_one():
    logits = np.array([[1.0, 2.0, 3.0], [0.1, 0.2, 0.3]])
    probs = softmax(logits)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_softmax_numerical_stability_with_large_logits():
    logits = np.array([[1000.0, 1001.0, 1002.0]])
    probs = softmax(logits)
    assert not np.any(np.isnan(probs))
    assert np.isclose(probs.sum(), 1.0)


# ---------------------------------------------------------------------- #
# Loss function
# ---------------------------------------------------------------------- #

def test_cross_entropy_loss_is_zero_for_perfect_prediction():
    logits = np.array([[100.0, -100.0, -100.0]])  # near-certain class 0
    y_true = np.array([[1.0, 0.0, 0.0]])
    loss, _ = cross_entropy_loss(logits, y_true)
    assert loss < 1e-3


def test_cross_entropy_loss_is_high_for_wrong_confident_prediction():
    logits = np.array([[-100.0, 100.0, -100.0]])  # confidently predicts class 1
    y_true = np.array([[1.0, 0.0, 0.0]])           # but true class is 0
    loss, _ = cross_entropy_loss(logits, y_true)
    assert loss > 10.0


# ---------------------------------------------------------------------- #
# Optimizers
# ---------------------------------------------------------------------- #

def test_sgd_step_moves_param_in_descent_direction():
    param = np.array([1.0, 1.0])
    grad = np.array([1.0, 1.0])
    opt = SGD(learning_rate=0.1, momentum=0.0)
    opt.step([(param, grad)])
    assert np.allclose(param, [0.9, 0.9])


def test_adam_step_reduces_loss_on_simple_quadratic():
    # Minimize f(w) = w^2, gradient = 2w
    param = np.array([5.0])
    opt = Adam(learning_rate=0.5)
    for _ in range(50):
        grad = 2 * param
        opt.step([(param, grad)])
    assert abs(param[0]) < 0.5  # should converge close to the minimum at 0


# ---------------------------------------------------------------------- #
# End-to-end: the network can actually learn
# ---------------------------------------------------------------------- #

def test_network_overfits_tiny_dataset():
    """A sanity check every from-scratch implementation should pass: a
    reasonably sized network should be able to memorize a handful of
    examples given enough epochs. If it can't even overfit, something in
    forward/backward is broken."""
    np.random.seed(0)
    X = np.random.randn(8, 4)
    y_labels = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    y_onehot = one_hot_encode(y_labels, 3)

    net = NeuralNetwork(layer_sizes=[4, 16, 3], activations=["relu"], seed=42)
    history = net.fit(X, y_onehot, epochs=300, batch_size=8, optimizer="adam", learning_rate=0.05, verbose=False)

    final_train_acc = history.train_accuracy[-1]
    assert final_train_acc >= 0.9, f"Network failed to overfit a tiny dataset (train_acc={final_train_acc})"


# ---------------------------------------------------------------------- #
# Utility functions
# ---------------------------------------------------------------------- #

def test_one_hot_encode():
    labels = np.array([0, 2, 1])
    encoded = one_hot_encode(labels, 3)
    expected = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    assert np.array_equal(encoded, expected)


def test_confusion_matrix_diagonal_for_perfect_predictions():
    y_true = np.array([0, 1, 2, 0, 1])
    y_pred = np.array([0, 1, 2, 0, 1])
    cm = confusion_matrix(y_true, y_pred, 3)
    assert np.array_equal(cm, np.diag([2, 2, 1]))


def test_classification_report_runs_and_reports_accuracy():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    report = classification_report(y_true, y_pred, 2)
    assert "Overall accuracy" in report
