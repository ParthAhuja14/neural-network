"""
optimizers.py
--------------
Parameter update rules, implemented from scratch.

Both optimizers operate on (param, grad) pairs yielded by a layer's
`params_and_grads()`. State (momentum buffers, Adam's moment estimates) is
keyed by `id(param)` so each parameter array gets its own independent
running statistics.
"""

import numpy as np


class SGD:
    """Stochastic Gradient Descent with optional momentum:

        v = momentum * v - learning_rate * grad
        param += v
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9):
        self.lr = learning_rate
        self.momentum = momentum
        self._velocity = {}

    def step(self, params_and_grads):
        for param, grad in params_and_grads:
            key = id(param)
            v = self._velocity.get(key, np.zeros_like(param))
            v = self.momentum * v - self.lr * grad
            self._velocity[key] = v
            param += v


class Adam:
    """
    Adam (Adaptive Moment Estimation) — maintains a running average of both
    the gradient (first moment, m) and the squared gradient (second moment,
    v) for every parameter, with bias correction for the early training
    steps when those running averages start at zero.

        m_t = beta1 * m_(t-1) + (1 - beta1) * grad
        v_t = beta2 * v_(t-1) + (1 - beta2) * grad^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        param -= learning_rate * m_hat / (sqrt(v_hat) + epsilon)
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._m = {}
        self._v = {}
        self._t = 0

    def step(self, params_and_grads):
        self._t += 1
        for param, grad in params_and_grads:
            key = id(param)
            m = self._m.get(key, np.zeros_like(param))
            v = self._v.get(key, np.zeros_like(param))

            m = self.beta1 * m + (1 - self.beta1) * grad
            v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)
            self._m[key] = m
            self._v[key] = v

            m_hat = m / (1 - self.beta1 ** self._t)
            v_hat = v / (1 - self.beta2 ** self._t)

            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
