#!/usr/bin/env python3
"""Wasserstein GAN training with weight clipping."""
import tensorflow as tf
Simple_GAN = __import__('0-simple_gan').Simple_GAN


class WGAN_clip(Simple_GAN):
    """Train a Wasserstein critic with parameters constrained to [-1, 1]."""

    @staticmethod
    def generator_loss(fake):
        """Increase the critic's average score on generated data."""
        return -tf.math.reduce_mean(fake)

    @staticmethod
    def discriminator_loss(real, fake):
        """Minimize the fake score minus the real score."""
        return tf.math.reduce_mean(fake) - tf.math.reduce_mean(real)

    def _discriminator_step(self):
        """Clip each trainable critic variable after every Adam update."""
        logs = super()._discriminator_step()
        for weight in self.discriminator.trainable_variables:
            weight.assign(tf.clip_by_value(weight, -1.0, 1.0))
        return logs
