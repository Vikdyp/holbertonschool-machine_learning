#!/usr/bin/env python3
"""A deep neural network for multiclass classification."""
import pickle
import matplotlib.pyplot as plt
import numpy as np


class DeepNeuralNetwork:
    """Represent a fully connected network with softmax output."""

    def __init__(self, nx, layers, activation='sig'):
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
        if activation not in ('sig', 'tanh'):
            raise ValueError("activation must be 'sig' or 'tanh'")
        self.__activation = activation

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

    @property
    def activation(self):
        """Return the hidden layer activation name."""
        return self.__activation

    def forward_prop(self, X):
        """Cache each layer's activations for a column-wise batch."""
        self.__cache["A0"] = X
        A = X
        for layer in range(1, self.__L + 1):
            Z = np.matmul(self.__weights[f"W{layer}"], A)
            Z += self.__weights[f"b{layer}"]
            if layer == self.__L:
                scores = np.exp(Z - np.max(Z, axis=0, keepdims=True))
                A = scores / np.sum(scores, axis=0, keepdims=True)
            elif self.__activation == 'tanh':
                A = np.tanh(Z)
            else:
                with np.errstate(over='ignore'):
                    A = 1 / (1 + np.exp(-Z))
            self.__cache[f"A{layer}"] = A
        return A, self.__cache

    def cost(self, Y, A):
        """Return the mean categorical cross-entropy over examples."""
        log_prob = np.log(np.where(A > 0, A, 1e-15))
        return -np.sum(Y * log_prob) / Y.shape[1]

    def evaluate(self, X, Y):
        """Predict labels and measure the cost of the probabilities."""
        A, _ = self.forward_prop(X)
        prediction = np.zeros_like(A, dtype=int)
        prediction[np.argmax(A, axis=0), np.arange(A.shape[1])] = 1
        return prediction, self.cost(Y, A)

    def gradient_descent(self, Y, cache, alpha=0.05):
        """Backpropagate each error before updating its layer's weights."""
        m = Y.shape[1]
        dZ = cache[f"A{self.__L}"] - Y
        for layer in range(self.__L, 0, -1):
            previous = cache[f"A{layer - 1}"]
            W = self.__weights[f"W{layer}"]
            dW = np.matmul(dZ, previous.T) / m
            db = np.sum(dZ, axis=1, keepdims=True) / m
            if layer > 1:
                if self.__activation == 'tanh':
                    derivative = 1 - previous ** 2
                else:
                    derivative = previous * (1 - previous)
                dZ = np.matmul(W.T, dZ) * derivative
            self.__weights[f"W{layer}"] = W - alpha * dW
            self.__weights[f"b{layer}"] -= alpha * db

    def train(self, X, Y, iterations=5000, alpha=0.05,
              verbose=True, graph=True, step=100):
        """Run full-batch updates and evaluate the final network."""
        if type(iterations) is not int:
            raise TypeError("iterations must be an integer")
        if iterations <= 0:
            raise ValueError("iterations must be a positive integer")
        if type(alpha) is not float:
            raise TypeError("alpha must be a float")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if verbose or graph:
            if type(step) is not int:
                raise TypeError("step must be an integer")
            if step <= 0 or step > iterations:
                raise ValueError("step must be positive and <= iterations")

        steps, costs = [], []
        for i in range(iterations):
            A, cache = self.forward_prop(X)
            if (verbose or graph) and i % step == 0:
                loss = self.cost(Y, A)
                if verbose:
                    print(f"Cost after {i} iterations: {loss}")
                if graph:
                    steps.append(i)
                    costs.append(loss)
            self.gradient_descent(Y, cache, alpha)

        prediction, loss = self.evaluate(X, Y)
        if verbose:
            print(f"Cost after {iterations} iterations: {loss}")
        if graph:
            plt.plot(steps + [iterations], costs + [loss], 'b')
            plt.xlabel('iteration')
            plt.ylabel('cost')
            plt.title('Training Cost')
            plt.show()
        return prediction, loss

    def save(self, filename):
        """Save the complete network with a .pkl extension."""
        filename = str(filename)
        if not filename.endswith('.pkl'):
            filename += '.pkl'
        with open(filename, 'wb') as stream:
            pickle.dump(self, stream)

    @staticmethod
    def load(filename):
        """Load a trusted network pickle, or return None for a missing file."""
        try:
            with open(filename, 'rb') as stream:
                return pickle.load(stream)
        except FileNotFoundError:
            return None
