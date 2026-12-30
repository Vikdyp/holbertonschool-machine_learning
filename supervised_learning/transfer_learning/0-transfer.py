#!/usr/bin/env python3
"""Train a CIFAR-10 classifier on frozen ImageNet features."""
from tensorflow import keras as K


def preprocess_data(X, Y):
    """Keep pixels in the 0–255 range and one-hot encode CIFAR labels."""
    return X.astype('float32'), K.utils.to_categorical(Y, num_classes=10)


def feature_extractor():
    """Resize CIFAR images inside a frozen EfficientNetV2B0 feature model."""
    backbone = K.applications.EfficientNetV2B0(
        include_top=False, weights='imagenet', input_shape=(224, 224, 3),
        pooling='avg', include_preprocessing=True)
    backbone.trainable = False
    images = K.Input(shape=(32, 32, 3))
    resized = K.layers.Resizing(224, 224, interpolation='bilinear')(images)
    features = backbone(resized, training=False)
    return K.Model(images, features, name='feature_extractor')


def train_classifier(features, labels):
    """Train a ten-class head, keeping the best validation checkpoint."""
    head = K.Sequential([
        K.Input(shape=features.shape[1:]),
        K.layers.BatchNormalization(),
        K.layers.Dropout(0.35),
        K.layers.Dense(10, activation='softmax')
    ], name='classifier')
    head.compile(optimizer=K.optimizers.Adam(learning_rate=0.001),
                 loss='categorical_crossentropy', metrics=['accuracy'])
    callbacks = [
        K.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                                      patience=2, min_lr=1e-5),
        K.callbacks.EarlyStopping(monitor='val_loss', patience=5,
                                  restore_best_weights=True)
    ]
    head.fit(features, labels, validation_split=0.1, epochs=30,
             batch_size=128, callbacks=callbacks, verbose=2)
    return head


def save_classifier(extractor, head):
    """Export a compiled model accepting the original 32 by 32 images."""
    model = K.Sequential([extractor, head])
    model.compile(optimizer='adam', loss='categorical_crossentropy',
                  metrics=['accuracy'])
    model.save('cifar10.h5')


def main():
    """Extract training features once, fit the head and export the model."""
    K.utils.set_random_seed(42)
    (images, labels), _ = K.datasets.cifar10.load_data()
    images, labels = preprocess_data(images, labels)
    extractor = feature_extractor()
    features = extractor.predict(images, batch_size=32, verbose=2)
    head = train_classifier(features, labels)
    save_classifier(extractor, head)


if __name__ == '__main__':
    main()
