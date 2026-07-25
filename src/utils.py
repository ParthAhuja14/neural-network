"""
utils.py
---------
One-hot encoding, evaluation metrics, and matplotlib visualizations.
"""

import os

import matplotlib.pyplot as plt
import numpy as np


def one_hot_encode(labels: np.ndarray, n_classes: int) -> np.ndarray:
    encoded = np.zeros((labels.shape[0], n_classes))
    encoded[np.arange(labels.shape[0]), labels] = 1
    return encoded


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> str:
    """Per-class precision, recall, and F1 score — computed manually."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    lines = [f"{'Class':<8}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}"]

    f1_scores = []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

        lines.append(f"{c:<8}{precision:<12.3f}{recall:<12.3f}{f1:<12.3f}")

    accuracy = np.mean(y_true == y_pred)
    lines.append("")
    lines.append(f"Overall accuracy : {accuracy:.4f}")
    lines.append(f"Macro-avg F1     : {np.mean(f1_scores):.4f}")
    return "\n".join(lines)


def plot_training_curves(history, save_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.train_loss, label="Train Loss", color="#185FA5")
    if history.val_loss:
        axes[0].plot(history.val_loss, label="Val Loss", color="#993C1D")
    axes[0].set_title("Loss over Training")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.train_accuracy, label="Train Accuracy", color="#185FA5")
    if history.val_accuracy:
        axes[1].plot(history.val_accuracy, label="Val Accuracy", color="#993C1D")
    axes[1].set_title("Accuracy over Training")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, save_path: str, class_names=None) -> None:
    n_classes = cm.shape[0]
    class_names = class_names or [str(i) for i in range(n_classes)]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — Test Set")

    thresh = cm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(
                j, i, format(cm[i, j], "d"), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black", fontsize=8,
            )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_sample_predictions(X, y_true, y_pred, save_path: str, image_shape=(8, 8), n_samples=15) -> None:
    """Grid of sample digit images with predicted vs. true labels — misclassifications in red."""
    rows, cols = 3, 5
    fig, axes = plt.subplots(rows, cols, figsize=(10, 6))
    indices = np.random.default_rng(0).choice(len(X), size=n_samples, replace=False)

    for ax, idx in zip(axes.flatten(), indices):
        ax.imshow(X[idx].reshape(image_shape), cmap="gray")
        correct = y_true[idx] == y_pred[idx]
        color = "green" if correct else "red"
        ax.set_title(f"pred={y_pred[idx]} true={y_true[idx]}", color=color, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_first_layer_weights(W: np.ndarray, save_path: str, image_shape=(8, 8), n_units=16) -> None:
    """
    Visualizes what each first-layer neuron has learned to detect, by
    reshaping its incoming weight vector back into image space. This is a
    classic interpretability trick: each neuron's weights literally show
    the pixel pattern it fires most strongly for.
    """
    n_units = min(n_units, W.shape[1])
    cols = 4
    rows = (n_units + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(8, 2 * rows))

    for i, ax in enumerate(axes.flatten()):
        if i < n_units:
            ax.imshow(W[:, i].reshape(image_shape), cmap="coolwarm")
            ax.set_title(f"neuron {i}", fontsize=8)
        ax.axis("off")

    plt.suptitle("First Hidden Layer — Learned Weight Patterns")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)
