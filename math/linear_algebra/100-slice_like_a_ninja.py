#!/usr/bin/env python3
"""Slice selected axes of an array."""


def np_slice(matrix, axes={}):
    """Apply slice arguments by axis and return an independent array."""
    if not axes:
        return matrix.copy()
    indices = [slice(None)] * matrix.ndim
    for axis, bounds in axes.items():
        indices[axis] = slice(*bounds)
    return matrix[tuple(indices)].copy()
