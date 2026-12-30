#!/usr/bin/env python3
"""Convolutional GAN components for 16 by 16 grayscale images."""
from tensorflow import keras


def convolutional_GenDiscr():
    """Return a generator from 16 latent inputs and a scalar discriminator."""
    layers = keras.layers
    latent = keras.Input(shape=(16,))
    x = layers.Dense(2048, activation='tanh')(latent)
    x = layers.Reshape((2, 2, 512))(x)
    for channels in (64, 16, 1):
        x = layers.UpSampling2D((2, 2))(x)
        x = layers.Conv2D(channels, (3, 3), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('tanh')(x)
    generator = keras.Model(latent, x, name='generator')

    image = keras.Input(shape=(16, 16, 1))
    x = image
    for channels in (32, 64, 128, 256):
        x = layers.Conv2D(channels, (3, 3), padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Activation('tanh')(x)
    x = layers.Flatten()(x)
    score = layers.Dense(1, activation='tanh')(x)
    discriminator = keras.Model(image, score, name='discriminator')
    return generator, discriminator
