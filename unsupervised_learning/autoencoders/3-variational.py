#!/usr/bin/env python3
"""Build a variational autoencoder with a standard normal prior."""
import tensorflow.keras as keras


class Sampling(keras.layers.Layer):
    """Sample a diagonal Gaussian and penalize divergence from the prior."""

    def call(self, inputs):
        """Reparameterize a latent sample and add the mean batch KL loss."""
        mean, log_var = inputs
        backend = keras.backend
        divergence = backend.square(mean) + backend.exp(log_var) - 1 - log_var
        self.add_loss(0.5 * backend.mean(backend.sum(divergence, axis=-1)))
        noise = backend.random_normal(backend.shape(mean))
        return mean + backend.exp(0.5 * log_var) * noise


def autoencoder(input_dims, hidden_layers, latent_dims):
    """Return the probabilistic encoder, decoder and compiled VAE."""
    inputs = keras.Input(shape=(input_dims,))
    x = inputs
    for units in hidden_layers:
        x = keras.layers.Dense(units, activation='relu')(x)
    mean = keras.layers.Dense(latent_dims)(x)
    log_var = keras.layers.Dense(latent_dims)(x)
    code = Sampling()([mean, log_var])
    encoder = keras.Model(inputs, [code, mean, log_var])

    latent = keras.Input(shape=(latent_dims,))
    x = latent
    for units in reversed(hidden_layers):
        x = keras.layers.Dense(units, activation='relu')(x)
    outputs = keras.layers.Dense(input_dims, activation='sigmoid')(x)
    decoder = keras.Model(latent, outputs)

    auto = keras.Model(inputs, decoder(encoder(inputs)[0]))
    # Sum reconstruction errors over features before adding the KL term.
    auto.compile(optimizer='adam', loss='binary_crossentropy',
                 loss_weights=[float(input_dims)])
    return encoder, decoder, auto
