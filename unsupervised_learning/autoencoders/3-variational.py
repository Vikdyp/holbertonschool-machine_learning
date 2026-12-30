#!/usr/bin/env python3
"""Build a variational autoencoder with a standard normal prior."""
import tensorflow.keras as keras


def sample(inputs):
    """Draw a latent vector using the Gaussian reparameterization trick."""
    mean, log_var = inputs
    backend = keras.backend
    noise = backend.random_normal(backend.shape(mean))
    return mean + backend.exp(0.5 * log_var) * noise


def variance_penalty(log_var):
    """Return the variance contribution to KL divergence from N(0, I)."""
    backend = keras.backend
    return 0.5 * backend.sum(backend.exp(log_var) - 1 - log_var)


def autoencoder(input_dims, hidden_layers, latent_dims):
    """Return the probabilistic encoder, decoder and compiled VAE."""
    inputs = keras.Input(shape=(input_dims,))
    x = inputs
    for units in hidden_layers:
        x = keras.layers.Dense(units, activation='relu')(x)
    # Keras divides both parts of the KL penalty by the batch size.
    mean_penalty = keras.regularizers.l2(0.5)
    mean = keras.layers.Dense(
        latent_dims, activity_regularizer=mean_penalty)(x)
    log_var = keras.layers.Dense(
        latent_dims, activity_regularizer=variance_penalty)(x)
    code = keras.layers.Lambda(sample)([mean, log_var])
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
