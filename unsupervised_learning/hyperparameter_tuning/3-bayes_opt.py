#!/usr/bin/env python3
"""Bayesian optimization on a bounded one-dimensional grid."""
import numpy as np
GP = __import__('2-gp').GaussianProcess


class BayesianOptimization:
    """Search for an optimum of a noiseless black-box function."""

    def __init__(self, f, X_init, Y_init, bounds, ac_samples,
                 l=1, sigma_f=1, xsi=0.01, minimize=True):
        """Set up the Gaussian process and the acquisition grid."""
        self.f = f
        self.gp = GP(X_init, Y_init, l, sigma_f)
        self.X_s = np.linspace(*bounds, ac_samples).reshape(-1, 1)
        self.xsi = xsi
        self.minimize = minimize
