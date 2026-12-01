"""
Train Deep Neural Network (DNN) on MNIST Handwritten Digit Dataset.

Architecture:
  - Input Layer: (28, 28)
  - Flatten Layer: 784 input features
  - Dense Hidden Layer 1: 128 neurons, ReLU activation
  - Dense Hidden Layer 2: 64 neurons, ReLU activation
  - Output Layer: 10 neurons, Softmax activation

Compilation:
  - Optimizer: Adam
  - Loss: Sparse Categorical Cross-Entropy
  - Metric: Accuracy
"""

import argparse
import json
import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for generating plots
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_dnn_model(input_shape=(28, 28), num_classes=10):
    """
    Constructs the Deep Neural Network (DNN) model.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape, name="input_layer"),
        layers.Flatten(name="flatten_layer"),
        layers.Dense(128, activation="relu", name="dense_hidden_1"),
        layers.Dense(64, activation="relu", name="dense_hidden_2"),
        layers.Dense(num_classes, activation="softmax", name="output_layer")
    ], name="mnist_dnn_model")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_training_history(history, output_path: str):
    """
    Generates and saves the loss and accuracy curves for training and validation.
    """
    epochs = range(1, len(history.history["loss"]) + 1)
    
    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.history["accuracy"], "o-", color="#2563eb", label="Train Accuracy")
    if "val_accuracy" in history.history:
        plt.plot(epochs, history.history["val_accuracy"], "s--", color="#16a34a", label="Val Accuracy")
    plt.title("Model Accuracy over Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.history["loss"], "o-", color="#dc2626", label="Train Loss")
    if "val_loss" in history.history:
        plt.plot(epochs, history.history["val_loss"], "s--", color="#ea580c", label="Val Loss")
    plt.title("Model Loss over Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[INFO] Training curves saved to: {output_path}")


def train_model(epochs: int = 10, batch_size: int = 64, val_split: float = 0.1, model_dir: str = "model"):
    """
    Executes the complete MNIST dataset training pipeline and persists model & metrics.
    """
    set_seed(42)
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "digit_model.keras")
    history_path = os.path.join(model_dir, "training_history.json")
    metrics_path = os.path.join(model_dir, "evaluation_metrics.json")
    plot_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "images", "training_metrics.png"))

    print("[INFO] Loading MNIST dataset from Keras...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize pixel values [0, 255] -> [0.0, 1.0]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    print(f"[INFO] Training set shape: {x_train.shape}, labels: {y_train.shape}")
    print(f"[INFO] Test set shape: {x_test.shape}, labels: {y_test.shape}")

    # Build model
    model = build_dnn_model()
    model.summary()

    # Train model
    print(f"\n[INFO] Starting training for {epochs} epochs with batch size {batch_size}...")
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        verbose=1
    )

    # Evaluate on test set
    print("\n[INFO] Evaluating trained model on test dataset...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[RESULT] Test Loss: {test_loss:.4f}")
    print(f"[RESULT] Test Accuracy: {test_acc * 100:.2f}%")

    # Save model in native Keras format
    model.save(model_path)
    print(f"[INFO] Trained model successfully saved to: {model_path}")

    # Save training history JSON
    history_dict = {
        "epochs": epochs,
        "batch_size": batch_size,
        "final_train_loss": float(history.history["loss"][-1]),
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]) if "val_loss" in history.history else None,
        "final_val_accuracy": float(history.history["val_accuracy"][-1]) if "val_accuracy" in history.history else None,
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()}
    }
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)
    print(f"[INFO] Training history saved to: {history_path}")

    # Save evaluation metrics JSON
    eval_metrics = {
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_acc * 100), 2),
        "test_samples": int(len(x_test)),
        "train_samples": int(len(x_train)),
        "architecture": {
            "input_layer": "28x28 (784 features)",
            "hidden_layer_1": "128 neurons, ReLU activation",
            "hidden_layer_2": "64 neurons, ReLU activation",
            "output_layer": "10 neurons, Softmax activation"
        },
        "optimizer": "Adam",
        "loss_function": "Sparse Categorical Cross-Entropy",
        "batch_size": batch_size,
        "epochs": epochs
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(eval_metrics, f, indent=2)
    print(f"[INFO] Evaluation metrics saved to: {metrics_path}")

    # Plot and save curves
    plot_training_history(history, plot_path)
    print("[SUCCESS] Training and evaluation pipeline completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DNN on MNIST Handwritten Digits")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction (default: 0.1)")
    args = parser.parse_args()

    train_model(epochs=args.epochs, batch_size=args.batch_size, val_split=args.val_split)
