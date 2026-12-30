#!/usr/bin/env python3
"""A deep neural network for binary classification."""
import numpy as np


class DeepNeuralNetwork:
    """Represent a fully connected network with sigmoid output."""

    def __init__(self, nx, layers):
        """Initialize the layers with He weights and zero biases."""
        if type(nx) is not int:
            raise TypeError("nx must be an integer")
        if nx < 1:
            raise ValueError("nx must be a positive integer")
        if type(layers) is not list or not layers:
            raise TypeError("layers must be a list of positive integers")

        self.L = len(layers)
        self.cache = {}
        self.weights = {}
        for layer, nodes in enumerate(layers, 1):
            if type(nodes) is not int or nodes < 1:
                raise TypeError("layers must be a list of positive integers")
            weights = np.random.randn(nodes, nx) * np.sqrt(2 / nx)
            self.weights[f"W{layer}"] = weights
            self.weights[f"b{layer}"] = np.zeros((nodes, 1))
            nx = nodes
