#!/usr/bin/env python3
"""Encode a vector of integer class labels in column order."""
import numpy as np


def one_hot_encode(Y, classes):
    """Return one indicator column per label or None for invalid input."""
    if type(classes) is not int or classes <= 0:
        return None
    if not isinstance(Y, np.ndarray) or Y.ndim != 1:
        return None
    if not np.issubdtype(Y.dtype, np.integer):
        return None
    if np.any(Y < 0) or np.any(Y >= classes):
        return None
    encoded = np.zeros((classes, Y.size))
    encoded[Y, np.arange(Y.size)] = 1
    return encoded
