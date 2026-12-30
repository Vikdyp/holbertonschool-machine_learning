#!/usr/bin/env python3
"""Restore pretrained generator and critic weights for a WGAN-GP."""
BaseWGAN = __import__('2-wgan_gp').WGAN_GP


class WGAN_GP(BaseWGAN):
    """Gradient-penalized Wasserstein GAN with separate weight files."""

    def replace_weights(self, gen_h5, disc_h5):
        """Load the generator and discriminator from their respective files."""
        self.generator.load_weights(gen_h5)
        self.discriminator.load_weights(disc_h5)

    replace_weight = replace_weights
