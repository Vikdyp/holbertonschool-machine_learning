#!/usr/bin/env python3
"""A cell with separate recurrent parameters for each direction."""
import numpy as np


class BidirectionalCell:
    """Track past and future context in two independent hidden states."""

    def __init__(self, i, h, o):
        """Initialize both directions and their joint output projection."""
        self.Whf = np.random.randn(h + i, h)
        self.Whb = np.random.randn(h + i, h)
        self.Wy = np.random.randn(2 * h, o)
        self.bhf = np.zeros((1, h))
        self.bhb = np.zeros((1, h))
        self.by = np.zeros((1, o))

    def forward(self, h_prev, x_t):
        """Update the forward state from the previous time step."""
        inputs = np.concatenate((h_prev, x_t), axis=1)
        return np.tanh(inputs @ self.Whf + self.bhf)

    def backward(self, h_next, x_t):
        """Update the backward state from the following time step."""
        inputs = np.concatenate((h_next, x_t), axis=1)
        return np.tanh(inputs @ self.Whb + self.bhb)

    def output(self, H):
        """Normalize class scores independently for each step and example."""
        logits = H @ self.Wy + self.by
        scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return scores / scores.sum(axis=-1, keepdims=True)
