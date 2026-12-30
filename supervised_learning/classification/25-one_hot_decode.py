#!/usr/bin/env python3
"""Decode a one-hot matrix into a vector of class labels."""
import numpy as np


def one_hot_decode(one_hot):
    """Return the active row of each column or None for invalid input."""
    if not isinstance(one_hot, np.ndarray) or one_hot.ndim != 2:
        return None
    if not one_hot.shape[0] or one_hot.dtype.kind not in 'buif':
        return None
    if not np.all((one_hot == 0) | (one_hot == 1)):
        return None
    if not np.all(np.sum(one_hot, axis=0) == 1):
        return None
    return np.argmax(one_hot, axis=0)
