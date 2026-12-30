# Autoencoders

Each function returns the encoder, decoder and compiled autoencoder. The
three Keras models share weights, so training the composed model updates
both components. Supply inputs scaled to the interval from zero to one.

- `0-vanilla.py` compresses a vector using dense ReLU layers and mirrors
  the hidden widths in the decoder.
- `1-sparse.py` adds an L1 penalty on encoded activations.
- `2-convolutional.py` downsamples images with max pooling. For the
  28 × 28 example, three pooling layers yield 4 × 4 feature maps. Valid
  padding before the final upsampling restores the original size.
- `3-variational.py` returns a sampled latent vector, mean and log variance
  from its encoder. It combines summed binary cross-entropy with the KL
  divergence of the learned diagonal Gaussian from the standard normal.

The exercises target TensorFlow 2.15 and NumPy 1.25.2.
