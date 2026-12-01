"""
Evaluate trained Deep Neural Network (DNN) on MNIST Test Dataset.
Computes test loss, test accuracy, per-class accuracy, confusion matrix,
and updates evaluation metrics and plots.
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras


def plot_confusion_matrix(cm, class_names, output_path: str):
    """
    Plots and saves a styled Confusion Matrix heatmap.
    """
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("MNIST Test Set Confusion Matrix", fontsize=14, fontweight="bold", pad=15)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, fontsize=11)
    plt.yticks(tick_marks, class_names, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            plt.text(
                j, i, format(val, "d"),
                horizontalalignment="center",
                color="white" if val > thresh else "black",
                fontsize=9,
                fontweight="bold"
            )

    plt.ylabel("True Label", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[INFO] Confusion matrix saved to: {output_path}")


def evaluate_model(model_path: str = "model/digit_model.keras", metrics_path: str = "model/evaluation_metrics.json"):
    """
    Loads trained model and performs thorough evaluation on MNIST test split.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at '{model_path}'. Please train the model first by running train_model.py")

    print(f"[INFO] Loading trained model from: {model_path} ...")
    model = keras.models.load_model(model_path)

    print("[INFO] Loading MNIST test dataset...")
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test_norm = x_test.astype("float32") / 255.0

    print(f"[INFO] Evaluating {len(x_test)} test samples...")
    test_loss, test_acc = model.evaluate(x_test_norm, y_test, verbose=0)

    # Get predictions for all test samples
    y_pred_probs = model.predict(x_test_norm, batch_size=256, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Calculate per-class accuracy and confusion matrix
    num_classes = 10
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(y_test, y_pred):
        cm[true, pred] += 1

    per_class_acc = {}
    for i in range(num_classes):
        class_total = np.sum(cm[i, :])
        class_correct = cm[i, i]
        acc_pct = (class_correct / class_total) * 100 if class_total > 0 else 0.0
        per_class_acc[str(i)] = {
            "total_samples": int(class_total),
            "correct_predictions": int(class_correct),
            "accuracy_percent": round(acc_pct, 2)
        }

    print("\n" + "="*50)
    print("           MODEL EVALUATION SUMMARY           ")
    print("="*50)
    print(f"Overall Test Loss    : {test_loss:.4f}")
    print(f"Overall Test Accuracy: {test_acc * 100:.2f}%")
    print("-" * 50)
    print("Digit | Total Samples | Correct | Accuracy")
    print("-" * 50)
    for digit, stats in per_class_acc.items():
        print(f"  {digit}   |     {stats['total_samples']:4d}      |  {stats['correct_predictions']:4d}   |  {stats['accuracy_percent']:5.2f}%")
    print("="*50 + "\n")

    # Read existing metrics or initialize
    eval_data = {}
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
        except Exception:
            eval_data = {}

    eval_data.update({
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_acc * 100), 2),
        "test_samples": int(len(x_test)),
        "per_class_accuracy": per_class_acc,
        "status": "Evaluated successfully"
    })

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)
    print(f"[INFO] Updated evaluation metrics saved to: {metrics_path}")

    # Plot Confusion Matrix
    cm_plot_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "images", "confusion_matrix.png"))
    plot_confusion_matrix(cm, [str(i) for i in range(10)], cm_plot_path)

    return test_loss, test_acc, per_class_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Trained DNN on MNIST")
    parser.add_argument("--model", type=str, default="model/digit_model.keras", help="Path to trained model")
    parser.add_argument("--metrics", type=str, default="model/evaluation_metrics.json", help="Path to save metrics")
    args = parser.parse_args()

    evaluate_model(args.model, args.metrics)
