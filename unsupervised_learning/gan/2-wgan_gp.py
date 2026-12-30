#!/usr/bin/env python3
"""Wasserstein GAN training with an input-gradient penalty."""
import tensorflow as tf
WGAN_clip = __import__('1-wgan_clip').WGAN_clip


class WGAN_GP(WGAN_clip):
    """Use a soft unit-gradient constraint in place of weight clipping."""

    beta_1 = 0.3

    def __init__(self, generator, discriminator, latent_generator,
                 real_examples, batch_size=200, disc_iter=2,
                 learning_rate=0.005, lambda_gp=10):
        """Set up the critic and broadcast one random weight per example."""
        super().__init__(generator, discriminator, latent_generator,
                         real_examples, batch_size, disc_iter, learning_rate)
        self.lambda_gp = lambda_gp
        if (self.real_examples.shape.rank == 3
                and len(generator.output_shape) == 4
                and generator.output_shape[-1] == 1):
            self.real_examples = self.real_examples[..., None]
        self.dims = self.real_examples.shape
        self.len_dims = tf.rank(self.real_examples)
        self.axis = tf.range(1, self.len_dims)
        self.scal_shape = tf.constant(
            [batch_size] + [1] * (len(self.dims) - 1))

    def get_interpolated_sample(self, real_sample, fake_sample):
        """Sample one point on each segment joining a real and a fake input."""
        shape = tf.concat([tf.shape(real_sample)[:1], self.scal_shape[1:]], 0)
        weight = tf.random.uniform(shape, dtype=fake_sample.dtype)
        real_sample = tf.cast(real_sample, fake_sample.dtype)
        return weight * real_sample + (1 - weight) * fake_sample

    def gradient_penalty(self, interpolated_sample):
        """Penalize input-gradient norms that differ from one."""
        with tf.GradientTape() as tape:
            tape.watch(interpolated_sample)
            scores = self.discriminator(interpolated_sample, training=True)
        gradient = tape.gradient(scores, interpolated_sample)
        squared = tf.reduce_sum(tf.square(gradient), axis=self.axis)
        norm = tf.sqrt(tf.maximum(squared, 1e-20))
        return tf.reduce_mean(tf.square(norm - 1.0))

    def _discriminator_step(self):
        """Optimize the penalized critic and log its two terms separately."""
        real = self.get_real_sample()
        fake = self.get_fake_sample()
        mixed = self.get_interpolated_sample(real, fake)
        with tf.GradientTape() as tape:
            loss = self.discriminator.loss(
                self.discriminator(real, training=True),
                self.discriminator(fake, training=True))
            gp = self.gradient_penalty(mixed)
            objective = loss + self.lambda_gp * gp
        self._apply(self.discriminator, tape, objective)
        return {'discr_loss': loss, 'gp': gp}
