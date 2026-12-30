#!/usr/bin/env python3
"""A recurrent cell with a tanh hidden state and softmax output."""
import numpy as np


class RNNCell:
    """Process a batch of inputs at one time step."""

    def __init__(self, i, h, o):
        """Initialize input, recurrent and output parameters."""
        self.Wh = np.random.randn(h + i, h)
        self.Wy = np.random.randn(h, o)
        self.bh = np.zeros((1, h))
        self.by = np.zeros((1, o))

    def forward(self, h_prev, x_t):
        """Return the next hidden state and per-example probabilities."""
        inputs = np.concatenate((h_prev, x_t), axis=1)
        h_next = np.tanh(inputs @ self.Wh + self.bh)
        logits = h_next @ self.Wy + self.by
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        return h_next, scores / scores.sum(axis=1, keepdims=True)
