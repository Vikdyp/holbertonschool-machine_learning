#!/usr/bin/env python3
"""Forward propagation through stacked recurrent layers."""
import numpy as np


def deep_rnn(rnn_cells, X, h_0):
    """Return all layer states and predictions from the last layer."""
    steps, batch, _ = X.shape
    H = np.empty((steps + 1, *h_0.shape))
    Y = np.empty((steps, batch, rnn_cells[-1].Wy.shape[1]))
    H[0] = h_0
    for t, inputs in enumerate(X):
        for layer, cell in enumerate(rnn_cells):
            inputs, output = cell.forward(H[t, layer], inputs)
            H[t + 1, layer] = inputs
        Y[t] = output
    return H, Y
