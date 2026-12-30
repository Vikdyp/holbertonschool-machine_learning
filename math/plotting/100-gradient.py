#!/usr/bin/env python3
"""Sample mountain elevations and display them on a color scale."""
import numpy as np
import matplotlib.pyplot as plt


def gradient():
    """Plot sampled coordinates with a colorbar for elevation in meters."""
    np.random.seed(5)

    x = np.random.randn(2000) * 10
    y = np.random.randn(2000) * 10
    z = np.random.rand(2000) + 40 - np.sqrt(np.square(x) + np.square(y))
    plt.figure(figsize=(6.4, 4.8))

    points = plt.scatter(x, y, c=z, cmap='viridis')
    plt.xlabel('x coordinate (m)')
    plt.ylabel('y coordinate (m)')
    plt.title('Mountain Elevation')
    plt.colorbar(points, label='elevation (m)')
    plt.show()
