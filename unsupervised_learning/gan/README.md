# Generative adversarial networks

The numbered modules build on each other. Keep them together on the
Python import path and use TensorFlow 2.15 with NumPy 1.25.2.

- `0-simple_gan.py` alternates least-squares discriminator and generator
  updates. Each model has its own Adam optimizer.
- `1-wgan_clip.py` changes the objectives and clips the critic's trainable
  parameters after each update.
- `2-wgan_gp.py` replaces clipping with a penalty on the critic's input
  gradient norm, evaluated along real-to-generated line segments.
- `3-generate_faces.py` builds the two convolutional networks for 16 × 16
  single-channel images and 16-dimensional latent vectors.
- `4-wgan_gp.py` accepts separate generator and discriminator weight files
  through `replace_weights`. The singular spelling is also supported.

Each training step samples from the supplied real examples and draws new
latent vectors. The returned critic loss excludes the gradient penalty,
which is reported separately as `gp`.
