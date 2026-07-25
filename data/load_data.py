"""
load_data.py
-------------
Loads the handwritten digits dataset (8x8 grayscale images, 10 classes,
1797 samples) bundled directly with scikit-learn — no internet or external
download required, which keeps this project fully reproducible offline.

This is the classic "MNIST, but small enough to train from scratch in pure
NumPy in seconds" dataset.
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from src.utils import one_hot_encode

N_CLASSES = 10
IMAGE_SHAPE = (8, 8)


def load_and_split(test_size: float = 0.2, val_size: float = 0.1, seed: int = 42):
    """
    Returns normalized, split, one-hot-encoded data ready for training:
        (X_train, y_train_onehot, X_val, y_val_onehot, X_test, y_test_onehot,
         y_train_labels, y_val_labels, y_test_labels)

    The last three (raw integer labels) are returned alongside the one-hot
    versions since metrics/plots want integer class labels, not one-hot.
    """
    digits = load_digits()
    X, y = digits.data, digits.target

    # Normalize pixel intensities (0-16 range in this dataset) to [0, 1]
    X = X / 16.0

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    relative_val_size = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, random_state=seed, stratify=y_temp
    )

    return {
        "X_train": X_train,
        "y_train": one_hot_encode(y_train, N_CLASSES),
        "y_train_labels": y_train,
        "X_val": X_val,
        "y_val": one_hot_encode(y_val, N_CLASSES),
        "y_val_labels": y_val,
        "X_test": X_test,
        "y_test": one_hot_encode(y_test, N_CLASSES),
        "y_test_labels": y_test,
    }
