#!/usr/bin/env python3
"""Elementwise addition for nested lists of any rank."""


def add_matrices(mat1, mat2):
    """Return a new sum for equal shapes, or None for incompatible shapes."""
    if len(mat1) != len(mat2):
        return None
    nested = isinstance(mat1[0], list)
    if nested != isinstance(mat2[0], list):
        return None
    if not nested:
        return [a + b for a, b in zip(mat1, mat2)]

    result = []
    for left, right in zip(mat1, mat2):
        total = add_matrices(left, right)
        if total is None:
            return None
        result.append(total)
    return result
