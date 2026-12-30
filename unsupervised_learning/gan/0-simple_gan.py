#!/usr/bin/env python3
"""Train a least-squares GAN with alternating Adam updates."""
import tensorflow as tf
from tensorflow import keras


class Simple_GAN(keras.Model):
    """Train a generator and discriminator on independently sampled batches."""

    beta_1 = 0.5
    beta_2 = 0.9

    def __init__(self, generator, discriminator, latent_generator,
                 real_examples, batch_size=200, disc_iter=2,
                 learning_rate=0.005):
        """Configure separate optimizers and losses for the two networks."""
        super().__init__()
        if disc_iter < 1:
            raise ValueError('disc_iter must be positive')
        self.generator = generator
        self.discriminator = discriminator
        self.latent_generator = latent_generator
        self.real_examples = tf.convert_to_tensor(real_examples)
        self.batch_size = batch_size
        self.disc_iter = disc_iter
        self.learning_rate = learning_rate
        for model, loss in ((generator, self.generator_loss),
                            (discriminator, self.discriminator_loss)):
            optimizer = keras.optimizers.Adam(
                learning_rate=learning_rate, beta_1=self.beta_1,
                beta_2=self.beta_2)
            model.compile(optimizer=optimizer, loss=loss)

    @staticmethod
    def generator_loss(fake):
        """Drive the discriminator's scores on generated samples toward one."""
        return tf.reduce_mean(tf.square(fake - 1.0))

    @staticmethod
    def discriminator_loss(real, fake):
        """Match real scores to one and generated scores to negative one."""
        return (tf.reduce_mean(tf.square(real - 1.0))
                + tf.reduce_mean(tf.square(fake + 1.0)))

    def get_fake_sample(self, size=None, training=False):
        """Generate a batch of examples from fresh latent vectors."""
        noise = self.latent_generator(size or self.batch_size)
        return self.generator(noise, training=training)

    def get_real_sample(self, size=None):
        """Draw a batch without replacement from the supplied data."""
        indices = tf.random.shuffle(tf.range(tf.shape(self.real_examples)[0]))
        return tf.gather(self.real_examples, indices[:size or self.batch_size])

    @staticmethod
    def _apply(model, tape, loss):
        """Apply one gradient step to the selected network only."""
        variables = model.trainable_variables
        gradients = tape.gradient(loss, variables)
        model.optimizer.apply_gradients(zip(gradients, variables))

    def _discriminator_step(self):
        """Update the discriminator while keeping the generator fixed."""
        real = self.get_real_sample()
        fake = self.get_fake_sample()
        with tf.GradientTape() as tape:
            loss = self.discriminator.loss(
                self.discriminator(real, training=True),
                self.discriminator(fake, training=True))
        self._apply(self.discriminator, tape, loss)
        return {'discr_loss': loss}

    def train_step(self, useless_argument):
        """Run the discriminator steps followed by one generator update."""
        for _ in range(self.disc_iter):
            logs = self._discriminator_step()
        with tf.GradientTape() as tape:
            fake = self.get_fake_sample(training=True)
            scores = self.discriminator(fake, training=False)
            loss = self.generator.loss(scores)
        self._apply(self.generator, tape, loss)
        logs['gen_loss'] = loss
        return logs
