# Autoencoders

Each function returns the encoder, decoder and compiled autoencoder. The
three Keras models share weights, so training the composed model updates
both components. Inputs are scaled to the interval from zero to one.

- `0-vanilla.py` compresses a vector using dense ReLU layers and mirrors
  the hidden widths in the decoder.
- `3-variational.py` returns a sampled latent vector, mean and log variance
  from its encoder. It combines summed binary cross-entropy with the KL
  divergence of the learned diagonal Gaussian from the standard normal.

The exercises target TensorFlow 2.15 and NumPy 1.25.2.
