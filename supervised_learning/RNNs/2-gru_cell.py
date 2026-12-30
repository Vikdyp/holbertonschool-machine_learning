#!/usr/bin/env python3
"""A gated recurrent unit with reset and update gates."""
import numpy as np


def _sigmoid(values):
    """Compute the logistic function without exponentiating large values."""
    return np.exp(-np.logaddexp(0, -values))


class GRUCell:
    """Control how much of the previous hidden state to retain."""

    def __init__(self, i, h, o):
        """Initialize the gates, candidate state and output projection."""
        self.Wz = np.random.randn(h + i, h)
        self.Wr = np.random.randn(h + i, h)
        self.Wh = np.random.randn(h + i, h)
        self.Wy = np.random.randn(h, o)
        self.bz = np.zeros((1, h))
        self.br = np.zeros((1, h))
        self.bh = np.zeros((1, h))
        self.by = np.zeros((1, o))

    def forward(self, h_prev, x_t):
        """Mix the old and candidate states and predict class probabilities."""
        inputs = np.concatenate((h_prev, x_t), axis=1)
        update = _sigmoid(inputs @ self.Wz + self.bz)
        reset = _sigmoid(inputs @ self.Wr + self.br)
        filtered = np.concatenate((reset * h_prev, x_t), axis=1)
        candidate = np.tanh(filtered @ self.Wh + self.bh)
        h_next = (1 - update) * h_prev + update * candidate
        logits = h_next @ self.Wy + self.by
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        return h_next, scores / scores.sum(axis=1, keepdims=True)
