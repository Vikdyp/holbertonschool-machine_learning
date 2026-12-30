#!/usr/bin/env python3
"""One long short-term memory cell and its output projection."""
import numpy as np


def _sigmoid(values):
    """Compute the logistic function without exponentiating large values."""
    return np.exp(-np.logaddexp(0, -values))


class LSTMCell:
    """Propagate a cell state separately from the hidden state."""

    def __init__(self, i, h, o):
        """Initialize gate, candidate and prediction parameters."""
        self.Wf = np.random.randn(h + i, h)
        self.Wu = np.random.randn(h + i, h)
        self.Wc = np.random.randn(h + i, h)
        self.Wo = np.random.randn(h + i, h)
        self.Wy = np.random.randn(h, o)
        self.bf = np.zeros((1, h))
        self.bu = np.zeros((1, h))
        self.bc = np.zeros((1, h))
        self.bo = np.zeros((1, h))
        self.by = np.zeros((1, o))

    def forward(self, h_prev, c_prev, x_t):
        """Return the new hidden state, memory and class probabilities."""
        inputs = np.concatenate((h_prev, x_t), axis=1)
        forget = _sigmoid(inputs @ self.Wf + self.bf)
        update = _sigmoid(inputs @ self.Wu + self.bu)
        candidate = np.tanh(inputs @ self.Wc + self.bc)
        output = _sigmoid(inputs @ self.Wo + self.bo)
        c_next = forget * c_prev + update * candidate
        h_next = output * np.tanh(c_next)
        logits = h_next @ self.Wy + self.by
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        return h_next, c_next, scores / scores.sum(axis=1, keepdims=True)
