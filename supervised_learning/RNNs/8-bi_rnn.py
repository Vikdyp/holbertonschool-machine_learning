#!/usr/bin/env python3
"""Run the two directions of a bidirectional recurrent network."""
import numpy as np


def bi_rnn(bi_cell, X, h_0, h_t):
    """Align the two hidden states at each input and compute predictions."""
    batch, hidden = h_0.shape
    H = np.empty((len(X), batch, 2 * hidden))
    forward = h_0
    for t, x_t in enumerate(X):
        forward = bi_cell.forward(forward, x_t)
        H[t, :, :hidden] = forward
    backward = h_t
    for t in range(len(X) - 1, -1, -1):
        backward = bi_cell.backward(backward, X[t])
        H[t, :, hidden:] = backward
    return H, bi_cell.output(H)
