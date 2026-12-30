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

        self.__L = len(layers)
        self.__cache = {}
        self.__weights = {}
        for layer, nodes in enumerate(layers, 1):
            if type(nodes) is not int or nodes < 1:
                raise TypeError("layers must be a list of positive integers")
            weights = np.random.randn(nodes, nx) * np.sqrt(2 / nx)
            self.__weights[f"W{layer}"] = weights
            self.__weights[f"b{layer}"] = np.zeros((nodes, 1))
            nx = nodes

    @property
    def L(self):
        """Return the number of layers."""
        return self.__L

    @property
    def cache(self):
        """Return the inputs and activations from the latest pass."""
        return self.__cache

    @property
    def weights(self):
        """Return each layer's weights and biases."""
        return self.__weights

    def forward_prop(self, X):
        """Cache each layer's activations for a column-wise batch."""
        self.__cache["A0"] = X
        A = X
        for layer in range(1, self.__L + 1):
            Z = np.matmul(self.__weights[f"W{layer}"], A)
            Z += self.__weights[f"b{layer}"]
            with np.errstate(over='ignore'):
                A = 1 / (1 + np.exp(-Z))
            self.__cache[f"A{layer}"] = A
        return A, self.__cache

    def cost(self, Y, A):
        """Return the mean binary cross-entropy over examples."""
        log_prob = np.log(np.where(A > 0, A, 1e-15))
        loss = Y * log_prob + (1 - Y) * np.log(1.0000001 - A)
        return -np.sum(loss) / Y.shape[1]

    def evaluate(self, X, Y):
        """Predict labels and measure the cost of the probabilities."""
        A, _ = self.forward_prop(X)
        prediction = (A >= 0.5).astype(int)
        return prediction, self.cost(Y, A)
