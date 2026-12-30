#!/usr/bin/env python3
"""Bayesian optimization on a bounded one-dimensional grid."""
import numpy as np
from scipy.stats import norm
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

    def acquisition(self):
        """Return the next candidate and expected improvement on the grid."""
        mu, sigma = self.gp.predict(self.X_s)
        if self.minimize:
            gain = np.min(self.gp.Y) - mu - self.xsi
        else:
            gain = mu - np.max(self.gp.Y) - self.xsi
        # The project uses the returned marginal variance as the EI scale.
        z = np.divide(gain, sigma, out=np.zeros_like(mu), where=sigma > 0)
        ei = gain * norm.cdf(z) + sigma * norm.pdf(z)
        ei[sigma == 0] = 0
        return self.X_s[np.argmax(ei)], ei
