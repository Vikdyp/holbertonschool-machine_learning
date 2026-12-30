# Transfer learning on CIFAR-10

Run `python3 0-transfer.py` with TensorFlow 2.15 and NumPy 1.25.2. The
first run downloads CIFAR-10 and ImageNet weights for EfficientNetV2B0.
The compiled model is saved as `cifar10.h5` in the working directory.

The feature extractor resizes 32 × 32 RGB images to 224 × 224 using a
serializable Keras resizing layer. The backbone handles pixel normalization
internally. The classifier trains on cached feature vectors with 10% of the
training split reserved for validation. The separate test set is excluded
from fitting. Call `preprocess_data` on raw CIFAR images and labels before
evaluating the saved model.

## Measured performance

With seed 42, the restored classifier reached 91.82% accuracy on the
5,000 validation images. Loading the compiled HDF5 model and evaluating
the 10,000 held-out images in batches of 128 gave 91.73% accuracy
(9,173 correct) and a cross-entropy loss of 0.2449. These figures describe
one CPU run. Different kernels and hardware can affect the result.

```python
from tensorflow import keras as K

preprocess_data = __import__('0-transfer').preprocess_data
_, (images, labels) = K.datasets.cifar10.load_data()
model = K.models.load_model('cifar10.h5')
model.evaluate(*preprocess_data(images, labels), batch_size=128)
```
