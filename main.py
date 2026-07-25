"""
main.py
--------
Command-line entry point.

Usage:
    # Train a fresh network and generate all evaluation artifacts
    python main.py --train --epochs 200 --hidden-layers 32 16

    # Evaluate a previously saved model
    python main.py --evaluate --model-path models/trained_model.npz
"""

import argparse
import os

import numpy as np

from data.load_data import load_and_split, N_CLASSES, IMAGE_SHAPE
from src.network import NeuralNetwork
from src.utils import (
    classification_report,
    confusion_matrix,
    plot_confusion_matrix,
    plot_first_layer_weights,
    plot_sample_predictions,
    plot_training_curves,
)

ROOT = os.path.dirname(__file__)
MODEL_PATH = os.path.join(ROOT, "models", "trained_model.npz")
ASSETS_DIR = os.path.join(ROOT, "assets")

DEFAULT_HIDDEN_LAYERS = [32, 16]
DEFAULT_ACTIVATIONS = ["relu", "relu"]


def build_network(input_dim: int, hidden_layers, n_classes: int, seed: int = 42) -> NeuralNetwork:
    layer_sizes = [input_dim] + list(hidden_layers) + [n_classes]
    activations = ["relu"] * len(hidden_layers)
    return NeuralNetwork(layer_sizes=layer_sizes, activations=activations, seed=seed)


def train(args):
    print("Loading data (sklearn digits dataset — offline, bundled)...")
    data = load_and_split()

    print(f"Train: {data['X_train'].shape[0]} | Val: {data['X_val'].shape[0]} | Test: {data['X_test'].shape[0]}")

    net = build_network(
        input_dim=data["X_train"].shape[1],
        hidden_layers=args.hidden_layers,
        n_classes=N_CLASSES,
    )
    print(f"Architecture: {net.layer_sizes}\n")

    history = net.fit(
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        epochs=args.epochs,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        learning_rate=args.lr,
        seed=42,
    )

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    net.save(MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    evaluate_and_visualize(net, data, history)


def evaluate_and_visualize(net: NeuralNetwork, data: dict, history=None):
    y_test_pred = net.predict(data["X_test"])
    y_test_true = data["y_test_labels"]

    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    print(classification_report(y_test_true, y_test_pred, N_CLASSES))

    cm = confusion_matrix(y_test_true, y_test_pred, N_CLASSES)

    os.makedirs(ASSETS_DIR, exist_ok=True)
    if history is not None:
        plot_training_curves(history, os.path.join(ASSETS_DIR, "training_curves.png"))
    plot_confusion_matrix(cm, os.path.join(ASSETS_DIR, "confusion_matrix.png"))
    plot_sample_predictions(
        data["X_test"], y_test_true, y_test_pred,
        os.path.join(ASSETS_DIR, "sample_predictions.png"), image_shape=IMAGE_SHAPE,
    )

    first_dense = next(layer for layer in net.layers if hasattr(layer, "W"))
    plot_first_layer_weights(
        first_dense.W, os.path.join(ASSETS_DIR, "learned_weights.png"), image_shape=IMAGE_SHAPE,
    )

    print(f"\nVisualizations saved to: {ASSETS_DIR}/")


def evaluate(args):
    print(f"Loading model from: {args.model_path}")
    net = NeuralNetwork.load(args.model_path, activations=DEFAULT_ACTIVATIONS)
    data = load_and_split()
    evaluate_and_visualize(net, data)


def main():
    parser = argparse.ArgumentParser(description="Neural Network From Scratch (pure NumPy)")
    parser.add_argument("--train", action="store_true", help="Train a new network")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved model")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--hidden-layers", type=int, nargs="+", default=DEFAULT_HIDDEN_LAYERS)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()

    if args.train:
        train(args)
    elif args.evaluate:
        evaluate(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
