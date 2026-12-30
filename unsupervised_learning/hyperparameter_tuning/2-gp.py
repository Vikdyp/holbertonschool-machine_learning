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

    def predict(self, X_s):
        """Return posterior means and marginal variances at X_s."""
        cross = self.kernel(self.X, X_s)
        try:
            weights = np.linalg.solve(self.K, cross)
        except np.linalg.LinAlgError:
            # Repeated observations can make the noiseless kernel singular.
            weights = np.linalg.pinv(self.K) @ cross
        mu = (weights.T @ self.Y).ravel()
        variance = self.sigma_f ** 2 - np.sum(cross * weights, axis=0)
        return mu, np.maximum(variance, 0)

    def update(self, X_new, Y_new):
        """Append one sample and extend the covariance matrix."""
        point = X_new.reshape(1, 1)
        cross = self.kernel(self.X, point)
        self.K = np.block([[self.K, cross],
                           [cross.T, self.kernel(point, point)]])
        self.X = np.vstack((self.X, point))
        self.Y = np.vstack((self.Y, Y_new))
