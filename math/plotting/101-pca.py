#!/usr/bin/env python3
"""Visualize Iris species on their first three principal components."""
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import numpy as np


with np.load("pca.npz") as lib:
    data = lib["data"]
    labels = lib["labels"]

data_means = np.mean(data, axis=0)
norm_data = data - data_means
_, _, Vh = np.linalg.svd(norm_data)
pca_data = np.matmul(norm_data, Vh[:3].T)

fig = plt.figure()
ax = fig.add_subplot(projection=Axes3D.name)
ax.scatter(*pca_data.T, c=labels, cmap='plasma')
ax.set(xlabel='U1', ylabel='U2', zlabel='U3', title='PCA of Iris Dataset')
plt.show()
