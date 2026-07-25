"""
losses.py
----------
Softmax + Cross-Entropy Loss.

These two are combined into a single function rather than composed as
separate layers because their combined gradient collapses into a
beautifully simple form:

    dL/dLogits = predicted_probabilities - true_one_hot_labels

Deriving this is the classic backpropagation exercise — computing softmax's
Jacobian and cross-entropy's gradient separately and multiplying them
through the chain rule algebraically cancels almost everything out. Using
this combined form is also what makes training numerically stable.
"""

import numpy as np

from src.layers import softmax


def cross_entropy_loss(logits: np.ndarray, y_true_onehot: np.ndarray) -> tuple:
    """
    Args:
        logits: raw (pre-softmax) output of the final Dense layer, shape (N, C)
        y_true_onehot: one-hot encoded true labels, shape (N, C)

    Returns:
        (loss: float, grad_logits: np.ndarray) — the gradient to hand
        directly to the final layer's backward() call.

    Note on normalization: `grad_logits` is intentionally returned
    UN-normalized by batch size (probs - y_true, not divided by N).
    Each `Dense.backward()` call divides its own weight/bias gradient by
    the batch size exactly once (see layers.py). Dividing here too would
    silently double-average the gradient and shrink every update by a
    factor of N — an easy, hard-to-notice bug this project deliberately
    avoids by keeping the "average once" responsibility in a single place.
    """
    n_samples = logits.shape[0]
    probs = softmax(logits)

    # Clip to avoid log(0)
    clipped_probs = np.clip(probs, 1e-12, 1.0)
    loss = -np.sum(y_true_onehot * np.log(clipped_probs)) / n_samples

    grad_logits = probs - y_true_onehot  # left un-normalized, see note above
    return loss, grad_logits
