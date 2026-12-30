#!/usr/bin/env python3
"""Concatenate nested lists along a selected dimension."""


def _shape(matrix):
    """Return the lengths of the axes of a rectangular nested list."""
    shape = []
    while isinstance(matrix, list):
        shape.append(len(matrix))
        matrix = matrix[0]
    return shape


def _copy(matrix):
    """Copy all list levels while keeping immutable numeric values."""
    if not isinstance(matrix[0], list):
        return matrix[:]
    return [_copy(row) for row in matrix]


def _join(left, right, axis):
    """Descend to the target axis and join independent slices."""
    if axis == 0:
        return _copy(left) + _copy(right)
    return [_join(a, b, axis - 1) for a, b in zip(left, right)]


def cat_matrices(mat1, mat2, axis=0):
    """Return a new concatenation or None if the dimensions disagree."""
    first = _shape(mat1)
    second = _shape(mat2)
    if len(first) != len(second) or not isinstance(axis, int):
        return None
    if axis < 0:
        axis += len(first)
    if not 0 <= axis < len(first):
        return None
    first.pop(axis)
    second.pop(axis)
    if first != second:
        return None
    return _join(mat1, mat2, axis)
