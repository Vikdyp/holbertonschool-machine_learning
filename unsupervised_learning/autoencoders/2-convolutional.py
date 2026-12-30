#!/usr/bin/env python3
"""Build a convolutional autoencoder for images."""
import tensorflow.keras as keras


def autoencoder(input_dims, filters, latent_dims):
    """Return a pooling encoder, upsampling decoder and compiled model."""
    inputs = keras.Input(shape=input_dims)
    x = inputs
    for channels in filters:
        x = keras.layers.Conv2D(channels, (3, 3), padding='same',
                                activation='relu')(x)
        x = keras.layers.MaxPooling2D((2, 2), padding='same')(x)
    encoder = keras.Model(inputs, x)

    latent = keras.Input(shape=latent_dims)
    x = latent
    for index, channels in enumerate(reversed(filters)):
        padding = 'valid' if index == len(filters) - 1 else 'same'
        x = keras.layers.Conv2D(channels, (3, 3), padding=padding,
                                activation='relu')(x)
        x = keras.layers.UpSampling2D((2, 2))(x)
    outputs = keras.layers.Conv2D(input_dims[-1], (3, 3), padding='same',
                                  activation='sigmoid')(x)
    decoder = keras.Model(latent, outputs)

    auto = keras.Model(inputs, decoder(encoder(inputs)))
    auto.compile(optimizer='adam', loss='binary_crossentropy')
    return encoder, decoder, auto
