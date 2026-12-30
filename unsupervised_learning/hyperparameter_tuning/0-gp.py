#!/usr/bin/env python3
"""Noiseless Gaussian process regression for one-dimensional inputs."""
import numpy as np


class GaussianProcess:
    """Model a function with a zero mean and a radial basis kernel."""

    def __init__(self, X_init, Y_init,
                 l=1, sigma_f=1):
        """Store the observations and compute their covariance matrix."""
        self.X = X_init
        self.Y = Y_init
        self.l, self.sigma_f = l, sigma_f
        self.K = self.kernel(self.X, self.X)

    def kernel(self, X1, X2):
        """Return the pairwise RBF covariances of two column vectors."""
        distance = np.subtract(X1, X2.T, dtype=float) / self.l
        return self.sigma_f ** 2 * np.exp(-0.5 * distance ** 2)
