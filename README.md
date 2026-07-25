# 🧠 Neural Network From Scratch

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Built%20with-NumPy%20only-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-15%2F15%20passing-brightgreen)](tests/test_network.py)
[![Gradient Check](https://img.shields.io/badge/gradient%20check-1e--11%20error-success)](tests/test_network.py)
[![Test Accuracy](https://img.shields.io/badge/test%20accuracy-97.2%25-brightgreen)]()

> A fully-connected feedforward neural network — forward propagation,
> backpropagation, and gradient descent — implemented from first principles
> using **nothing but NumPy**. No PyTorch, no TensorFlow, no autograd. Every
> gradient in this repository is hand-derived and then *proven* correct
> against numerical differentiation.

---

## 📖 Table of Contents
- [Why This Project Exists](#-why-this-project-exists)
- [Results](#-results)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [The Math](#-the-math)
- [Gradient Checking — Proving the Math is Right](#-gradient-checking--proving-the-math-is-right)
- [Interpretability: What Did the Network Learn?](#-interpretability-what-did-the-network-learn)
- [Testing](#-testing)
- [Tech Stack](#-tech-stack)
- [Future Improvements](#-future-improvements)
- [Author](#-author)
- [License](#-license)

---

## 🎯 Why This Project Exists

Calling `model.fit()` in scikit-learn or `loss.backward()` in PyTorch is one
line of code that hides an enormous amount of linear algebra and calculus.
This project exists to answer one question honestly: **do I actually
understand what's happening inside that call?**

It implements, from scratch:
- Forward propagation through configurable Dense (fully-connected) layers
- Backpropagation — the chain rule, applied by hand, layer by layer
- Two optimizers: SGD with momentum, and Adam (with bias correction)
- Softmax + Cross-Entropy loss, combined for numerical stability
- He weight initialization
- Mini-batch training with shuffling
- **Numerical gradient checking** — the standard technique for proving a
  hand-derived backward pass is mathematically correct, not just
  "doesn't crash"

...and then trains it on a real classification task (handwritten digit
recognition) to **97.2% test accuracy**.

---

## 📊 Results

Trained on scikit-learn's digits dataset (1,797 samples, 8×8 grayscale
images, 10 classes) with a `64 → 32 → 16 → 10` architecture, Adam optimizer,
200 epochs (~2 seconds on CPU):

| Metric | Score |
|---|---|
| Test Accuracy | **97.22%** |
| Macro-avg F1 | **0.9719** |
| Gradient check relative error | **~1e-11** (effectively exact) |

```
Class   Precision   Recall      F1-Score
0       1.000       0.944       0.971
1       0.921       0.972       0.946
2       0.946       1.000       0.972
3       1.000       0.973       0.986
4       0.947       1.000       0.973
5       1.000       1.000       1.000
6       1.000       0.972       0.986
7       0.947       1.000       0.973
8       0.969       0.886       0.925
9       1.000       0.972       0.986

Overall accuracy : 0.9722
Macro-avg F1      : 0.9719
```

![Training Curves](assets/training_curves.png)
![Confusion Matrix](assets/confusion_matrix.png)

---

## 🏗 Architecture

![Architecture Diagram](assets/architecture_diagram.png)

Every layer implements the same two-method contract (`forward` /
`backward`), mirroring the abstraction real frameworks use — the goal here
is to demystify that abstraction, not avoid it.

---

## 🗂 Project Structure

```
neural-network-from-scratch/
├── src/
│   ├── layers.py          # Dense layer, ReLU, Sigmoid, softmax — with manual gradients
│   ├── losses.py          # Softmax + Cross-Entropy (combined, numerically stable)
│   ├── optimizers.py      # SGD (+ momentum) and Adam, from scratch
│   ├── network.py         # NeuralNetwork: layer stacking, training loop, save/load
│   └── utils.py           # Metrics (confusion matrix, F1) + visualizations
├── data/
│   └── load_data.py       # Loads sklearn's digits dataset (offline, no download needed)
├── tests/
│   └── test_network.py    # 15 tests, including numerical gradient checking
├── models/
│   └── trained_model.npz  # Pre-trained weights (97.22% test accuracy)
├── assets/                # Generated plots (training curves, confusion matrix, etc.)
├── main.py                # CLI: train / evaluate
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## 💻 Installation

```bash
git clone https://github.com/<your-username>/neural-network-from-scratch.git
cd neural-network-from-scratch

python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

No dataset download required — `sklearn.datasets.load_digits()` ships the
data directly with scikit-learn.

---

## 🚀 Usage

**Train a fresh network** (regenerates all plots + a new checkpoint):
```bash
python main.py --train --epochs 200 --hidden-layers 32 16 --optimizer adam --lr 0.01
```

**Evaluate the pre-trained checkpoint:**
```bash
python main.py --evaluate --model-path models/trained_model.npz
```

**Use the network programmatically:**
```python
from data.load_data import load_and_split
from src.network import NeuralNetwork

data = load_and_split()
net = NeuralNetwork(layer_sizes=[64, 32, 16, 10], activations=["relu", "relu"], seed=42)

history = net.fit(
    data["X_train"], data["y_train"],
    data["X_val"], data["y_val"],
    epochs=200, batch_size=32, optimizer="adam", learning_rate=0.01,
)

predictions = net.predict(data["X_test"])
```

---

## 🧮 The Math

### Forward Propagation
For each Dense layer: `Z = X·W + b`, followed by an activation `A = f(Z)`.

### Backpropagation
The chain rule, applied layer by layer, back to front. For a Dense layer,
given the gradient of the loss w.r.t. its output (`dL/dZ`):

```
dL/dW = Xᵀ · (dL/dZ)         # gradient w.r.t. this layer's weights
dL/db = sum(dL/dZ, axis=0)    # gradient w.r.t. this layer's bias
dL/dX = (dL/dZ) · Wᵀ          # gradient passed to the PREVIOUS layer
```

### Softmax + Cross-Entropy (combined)
Deriving the softmax Jacobian and the cross-entropy gradient separately and
multiplying them through the chain rule algebraically collapses into a
remarkably simple form:

```
dL/dLogits = predicted_probabilities − true_one_hot_labels
```

This combined form (implemented in `src/losses.py`) is both simpler and
more numerically stable than composing the two as separate layers.

### Adam Optimizer
Maintains running averages of the gradient (`m`) and squared gradient (`v`)
per parameter, with bias correction for early training steps:

```
m_t = β1·m_(t-1) + (1-β1)·grad
v_t = β2·v_(t-1) + (1-β2)·grad²
param -= lr · (m_t / (1-β1ᵗ)) / (sqrt(v_t / (1-β2ᵗ)) + ε)
```

---

## ✅ Gradient Checking — Proving the Math is Right

This is the single most important test in the repository. It's easy to
write a `backward()` method that runs without errors but computes the
*wrong* gradient — and a network can sometimes still appear to learn a
little, masking the bug. **Gradient checking catches this.**

For every weight, we compare:
1. The **analytic gradient** — computed by `backward()`
2. The **numerical gradient** — a finite-difference approximation:

```
dL/dW[i,j] ≈ ( L(W[i,j] + ε) − L(W[i,j] − ε) ) / (2ε)
```

If backprop is correct, these should agree almost exactly. This repo's
implementation achieves a **relative error of ~1e-11** — effectively exact,
well within the ~1e-7 threshold considered a "passing" gradient check.

```bash
pytest tests/test_network.py -k gradient_check -v
```

---

## 🔍 Interpretability: What Did the Network Learn?

Reshaping each first-hidden-layer neuron's incoming weight vector back into
an 8×8 image reveals the pixel patterns it fires most strongly for —
literally visualizing what the network learned to detect:

![Learned Weights](assets/learned_weights.png)
![Sample Predictions](assets/sample_predictions.png)

---

## 🧪 Testing

15 tests covering layer-level correctness, loss/optimizer behavior, an
end-to-end "can it actually learn" sanity check, and — most importantly —
gradient checking:

```bash
pytest -v
```

| Test category | What it proves |
|---|---|
| Gradient checking (2 tests) | Backprop math is analytically correct |
| Layer unit tests (5 tests) | ReLU, Sigmoid, Softmax behave correctly at edge cases |
| Loss function (2 tests) | Cross-entropy responds correctly to right/wrong predictions |
| Optimizers (2 tests) | SGD and Adam actually descend toward a minimum |
| End-to-end (1 test) | The full network can overfit a tiny dataset (a required sanity check) |
| Utilities (3 tests) | One-hot encoding, confusion matrix, and reporting are correct |

---

## 🛠 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.9+ |
| Core Math | NumPy (the *only* numerical dependency) |
| Dataset | scikit-learn's bundled `load_digits()` |
| Visualization | matplotlib |
| Testing | pytest, numerical gradient checking |

---

## 🔮 Future Improvements

- [ ] Add convolutional layers (Conv2D from scratch) for image-native features
- [ ] Add dropout and batch normalization layers
- [ ] Learning rate scheduling (cosine annealing, warm restarts)
- [ ] Extend to full MNIST (28×28, 60k samples) for a larger-scale benchmark
- [ ] Compare against a scikit-learn `MLPClassifier` baseline on the same split

---

## 👤 Author

Built as a flagship AI/ML portfolio project — demonstrating first-principles
understanding of neural network training, not just framework usage.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
