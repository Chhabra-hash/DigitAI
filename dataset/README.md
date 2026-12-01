# MNIST Handwritten Digit Dataset

## Overview
The **MNIST (Modified National Institute of Standards and Technology)** dataset is the standard benchmark in computer vision and machine learning for handwritten digit recognition.

- **Classes**: 10 digits (`0` through `9`)
- **Total Samples**: 70,000 grayscale images
  - **Training Set**: 60,000 images
  - **Testing Set**: 10,000 images
- **Image Dimensions**: 28 × 28 pixels (784 total pixels per image)
- **Color Depth**: 8-bit Grayscale (pixel intensities 0 to 255)
- **Background & Foreground**: Light digits (white/near-white values up to 255) centered on a dark background (black/0).

## How the Dataset is Loaded
In this project, the dataset is loaded directly and reproducibly using TensorFlow/Keras:
```python
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()
```
When running `train_model.py` or `evaluate_model.py`, TensorFlow automatically caches the dataset archive in the user's home directory (`~/.keras/datasets/mnist.npz`), ensuring fast, reliable offline runs after the initial download.

## Normalization and Preprocessing
1. **Pixel Scaling**: Raw values `[0, 255]` are scaled to `[0.0, 1.0]` by dividing by 255.0.
2. **Flattening / Reshaping**: The 28 × 28 2D matrix is flattened into a 1D vector of 784 features for the Deep Neural Network (DNN) input layer.
