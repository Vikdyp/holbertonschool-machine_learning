#!/usr/bin/env python3
"""Forward propagation through a single recurrent layer."""
import numpy as np


def rnn(rnn_cell, X, h_0):
    """Return all hidden states, including h_0, and stepwise predictions."""
    steps, batch, _ = X.shape
    H = np.empty((steps + 1, *h_0.shape))
    Y = np.empty((steps, batch, rnn_cell.Wy.shape[1]))
    H[0] = h_0
    for t, x_t in enumerate(X):
        H[t + 1], Y[t] = rnn_cell.forward(H[t], x_t)
    return H, Y
