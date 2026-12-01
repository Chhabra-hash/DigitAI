"""
Flask Application for Handwritten Digit, Character & Word Recognition System.
Combines a local TensorFlow/Keras Deep Neural Network (MNIST DNN) for single/multi-digit
recognition with a HuggingFace TrOCR Handwriting Transformer for letters and words.
"""

import os
import re
import json
import threading
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.exceptions import RequestEntityTooLarge

from utils.image_processing import (
    preprocess_image,
    segment_characters,
    preprocess_for_ocr,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))

# App configuration
app = Flask(
    __name__,
    template_folder=os.path.join(FRONTEND_DIR, "templates"),
    static_folder=os.path.join(FRONTEND_DIR, "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max upload limit
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

MODEL_PATH = os.path.join(BASE_DIR, "model", "digit_model.keras")
METRICS_PATH = os.path.join(BASE_DIR, "model", "evaluation_metrics.json")
TROCR_MODEL_NAME = "microsoft/trocr-small-handwritten"

# Global model containers
_MODEL = None
_MODEL_LOAD_ERROR = None

_TROCR_PROCESSOR = None
_TROCR_MODEL = None
_TROCR_LOAD_ERROR = None
_TROCR_LOCK = threading.Lock()


def load_digit_model():
    """Load the trained Keras MNIST DNN model into memory once."""
    global _MODEL, _MODEL_LOAD_ERROR
    if os.path.exists(MODEL_PATH):
        try:
            import tensorflow as tf
            _MODEL = tf.keras.models.load_model(MODEL_PATH)
            _MODEL_LOAD_ERROR = None
            print(f"[INFO] Model successfully loaded from '{MODEL_PATH}'.")
        except Exception as e:
            _MODEL = None
            _MODEL_LOAD_ERROR = f"Failed to load model: {str(e)}"
            print(f"[ERROR] {_MODEL_LOAD_ERROR}")
    else:
        _MODEL = None
        _MODEL_LOAD_ERROR = f"Model file not found at '{MODEL_PATH}'. Please run 'python train_model.py' first."
        print(f"[WARNING] {_MODEL_LOAD_ERROR}")


def load_trocr_model():
    """Lazy-load TrOCR handwriting model (prefers local cache first)."""
    global _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_LOAD_ERROR
    if _TROCR_PROCESSOR is not None and _TROCR_MODEL is not None:
        return True

    with _TROCR_LOCK:
        if _TROCR_PROCESSOR is not None and _TROCR_MODEL is not None:
            return True
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            try:
                _TROCR_PROCESSOR = TrOCRProcessor.from_pretrained(TROCR_MODEL_NAME, local_files_only=True)
                _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL_NAME, local_files_only=True)
            except Exception:
                _TROCR_PROCESSOR = TrOCRProcessor.from_pretrained(TROCR_MODEL_NAME)
                _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL_NAME)

            _TROCR_MODEL.eval()
            _TROCR_LOAD_ERROR = None
            print(f"[INFO] TrOCR handwriting model loaded: '{TROCR_MODEL_NAME}'.")
            return True
        except Exception as e:
            _TROCR_PROCESSOR = None
            _TROCR_MODEL = None
            _TROCR_LOAD_ERROR = f"Failed to load TrOCR model: {str(e)}"
            print(f"[WARNING] {_TROCR_LOAD_ERROR}")
            return False


# Attempt initial MNIST DNN model load
load_digit_model()


def allowed_file(filename: str) -> bool:
    """Validate allowed file extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _predict_single_digit_tensor(tensor: np.ndarray):
    """Run MNIST DNN inference on a (1, 28, 28) tensor."""
    raw_predictions = _MODEL.predict(tensor, verbose=0)
    probs_arr = raw_predictions[0]
    predicted_class = int(np.argmax(probs_arr))
    confidence_percent = round(float(probs_arr[predicted_class] * 100.0), 2)
    probabilities_dict = {
        str(i): round(float(probs_arr[i] * 100.0), 2)
        for i in range(10)
    }
    return predicted_class, confidence_percent, probabilities_dict


def _clean_ocr_text(raw_text: str, single_component: bool = False) -> str:
    """Normalize TrOCR output, removing spurious punctuation artifacts on isolated inputs."""
    text = re.sub(r"\s+", " ", (raw_text or "")).strip()
    if not text:
        return ""

    # Strip leading/trailing punctuation artifacts like '# 7' or '" 8'
    cleaned = re.sub(r'^[^A-Za-z0-9]+|[^A-Za-z0-9]+$', '', text).strip()
    if cleaned:
        text = cleaned

    tokens = text.split(" ")
    if single_component:
        # Collapse duplicate single tokens like '3 3' or '1 1'
        alnum_tokens = [re.sub(r'[^A-Za-z0-9]', '', t) for t in tokens]
        alnum_tokens = [t for t in alnum_tokens if t]
        if alnum_tokens and len(set(alnum_tokens)) == 1 and len(alnum_tokens[0]) == 1:
            return alnum_tokens[0]
        if len(alnum_tokens) == 1:
            return alnum_tokens[0]

    # If TrOCR spaced out characters of a single drawn word like 's a r', join them
    if len(tokens) >= 2 and all(len(t) == 1 and t.isalnum() for t in tokens):
        return "".join(tokens)

    return text


def _run_trocr_inference(rgb_pil_img, single_component: bool = False):
    """Run TrOCR VisionEncoderDecoder inference and compute token confidence."""
    import torch

    if not load_trocr_model():
        raise RuntimeError(_TROCR_LOAD_ERROR or "TrOCR handwriting model is unavailable.")

    pixel_values = _TROCR_PROCESSOR(images=rgb_pil_img, return_tensors="pt").pixel_values
    with torch.no_grad():
        outputs = _TROCR_MODEL.generate(
            pixel_values,
            max_new_tokens=32,
            return_dict_in_generate=True,
            output_scores=True,
        )

    raw_text = _TROCR_PROCESSOR.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
    cleaned_text = _clean_ocr_text(raw_text, single_component=single_component)

    token_probs = []
    for step_scores in outputs.scores:
        probs = torch.softmax(step_scores[0], dim=-1)
        token_probs.append(float(torch.max(probs).item()))
    confidence = round(float(np.mean(token_probs) * 100.0), 2) if token_probs else 0.0
    return cleaned_text or raw_text.strip(), confidence


@app.errorhandler(413)
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    return jsonify({
        "success": False,
        "error": "Uploaded file is too large. Maximum allowed size is 5MB."
    }), 413


@app.errorhandler(500)
def handle_internal_server_error(e):
    return jsonify({
        "success": False,
        "error": "An internal server error occurred. Please verify your input and try again."
    }), 500


@app.route("/", methods=["GET"])
def index():
    """Render the main single-page web interface."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint returning application status, model status, and metrics."""
    model_loaded = _MODEL is not None
    metrics = None
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = None

    return jsonify({
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "trocr_loaded": _TROCR_MODEL is not None,
        "model_path": MODEL_PATH,
        "load_error": _MODEL_LOAD_ERROR if not model_loaded else None,
        "metrics": metrics
    }), 200


@app.route("/api/model-info", methods=["GET"])
def model_info():
    """Returns architecture details and real evaluated performance metrics."""
    metrics = {}
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            pass

    return jsonify({
        "success": True,
        "model_loaded": _MODEL is not None,
        "trocr_loaded": _TROCR_MODEL is not None,
        "framework": "TensorFlow / Keras",
        "ocr_framework": "HuggingFace TrOCR",
        "dataset": "MNIST + IAM Handwritten Text (TrOCR)",
        "input_shape": "28x28 grayscale (784 features) / 384x384 RGB (TrOCR)",
        "architecture": [
            {"layer": "Input", "details": "28x28 grayscale pixel array (center-of-mass aligned)"},
            {"layer": "Flatten", "details": "Converts 2D 28x28 matrix to 784 1D feature vector"},
            {"layer": "Dense Hidden 1", "details": "128 neurons, ReLU activation function"},
            {"layer": "Dense Hidden 2", "details": "64 neurons, ReLU activation function"},
            {"layer": "Dense Output", "details": "10 neurons (classes 0-9), Softmax activation function"}
        ],
        "supported_modes": ["auto", "word", "digit", "multi_digit"],
        "optimizer": "Adam",
        "loss_function": "Sparse Categorical Cross-Entropy",
        "metrics": metrics
    }), 200


@app.route("/api/predict", methods=["POST"])
def predict_digit():
    """
    Predict handwritten digit, letter, multi-digit number, or full word
    from either canvas base64 image or uploaded image file.

    Optional 'mode':
      - 'digit' (default for API compatibility): single-digit MNIST DNN
      - 'multi_digit': segmented multi-digit MNIST DNN
      - 'word': TrOCR handwriting recognition for words & letters
      - 'auto': smart routing across single digits, letters, and words
    """
    global _MODEL, _MODEL_LOAD_ERROR

    raw_image_input = None
    requested_mode = "digit"

    # Case 1: JSON payload with Base64 data (Canvas drawing)
    if request.is_json:
        data = request.get_json(silent=True)
        if not data or "image" not in data or not data["image"]:
            return jsonify({
                "success": False,
                "error": "Missing 'image' field in JSON request payload."
            }), 400
        raw_image_input = data["image"]
        requested_mode = str(data.get("mode", "digit")).strip().lower()

    # Case 2: Multipart Form File Upload
    elif "file" in request.files:
        uploaded_file = request.files["file"]
        if uploaded_file.filename == "":
            return jsonify({
                "success": False,
                "error": "No file was selected for upload."
            }), 400

        if not allowed_file(uploaded_file.filename):
            return jsonify({
                "success": False,
                "error": f"Unsupported file type. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            }), 400

        raw_image_input = uploaded_file.read()
        if not raw_image_input or len(raw_image_input) == 0:
            return jsonify({
                "success": False,
                "error": "Uploaded file is empty."
            }), 400
        requested_mode = str(request.form.get("mode", "digit")).strip().lower()

    else:
        return jsonify({
            "success": False,
            "error": "Invalid request. Please provide an image via base64 JSON payload or file upload."
        }), 400

    if requested_mode not in {"digit", "multi_digit", "word", "auto"}:
        return jsonify({
            "success": False,
            "error": f"Unsupported recognition mode '{requested_mode}'."
        }), 400

    # Ensure MNIST DNN is loaded when needed
    if requested_mode in {"digit", "multi_digit", "auto"} and _MODEL is None:
        load_digit_model()
        if _MODEL is None and requested_mode != "auto":
            return jsonify({
                "success": False,
                "error": f"Model is not loaded. {_MODEL_LOAD_ERROR}"
            }), 503

    try:
        # 1) Single-Digit Mode (original MNIST DNN schema)
        if requested_mode == "digit":
            processed_tensor, preview_base64 = preprocess_image(raw_image_input)
            pred_digit, confidence, probs_dict = _predict_single_digit_tensor(processed_tensor)
            return jsonify({
                "success": True,
                "mode": "digit",
                "engine": "MNIST Deep Neural Network (DNN)",
                "predicted_digit": pred_digit,
                "predicted_text": str(pred_digit),
                "confidence": confidence,
                "probabilities": probs_dict,
                "preprocessed_image": preview_base64,
            }), 200

        # 2) Multi-Digit Number Mode (horizontal segmentation + MNIST DNN)
        if requested_mode == "multi_digit":
            segments = segment_characters(raw_image_input)
            seg_results = []
            confs = []
            chars = []
            for seg in segments:
                pred_digit, conf, probs = _predict_single_digit_tensor(seg["tensor"])
                chars.append(str(pred_digit))
                confs.append(conf)
                seg_results.append({
                    "char": str(pred_digit),
                    "confidence": conf,
                    "preprocessed_image": seg["preview"],
                    "probabilities": probs,
                })

            combined_text = "".join(chars)
            avg_conf = round(float(np.mean(confs)), 2) if confs else 0.0
            return jsonify({
                "success": True,
                "mode": "multi_digit",
                "engine": "Segmented MNIST DNN",
                "predicted_digit": int(combined_text) if len(combined_text) == 1 else None,
                "predicted_text": combined_text,
                "confidence": avg_conf,
                "probabilities": seg_results[0]["probabilities"] if len(seg_results) == 1 else None,
                "preprocessed_image": seg_results[0]["preprocessed_image"],
                "segments": seg_results,
            }), 200

        # 3) Word / Text Mode (TrOCR Handwriting Transformer)
        if requested_mode == "word":
            ocr_rgb, ocr_preview, layout_info = preprocess_for_ocr(raw_image_input)
            single_comp = layout_info["num_segments"] <= 1 and layout_info["aspect_ratio"] < 1.35
            pred_text, confidence = _run_trocr_inference(ocr_rgb, single_component=single_comp)
            return jsonify({
                "success": True,
                "mode": "word",
                "engine": "TrOCR Handwriting Transformer",
                "predicted_digit": int(pred_text) if len(pred_text) == 1 and pred_text.isdigit() else None,
                "predicted_text": pred_text,
                "confidence": confidence,
                "probabilities": None,
                "preprocessed_image": ocr_preview,
                "layout": layout_info,
            }), 200

        # 4) Smart Auto Mode (handles single digits, single letters, and words like "sar")
        ocr_rgb, ocr_preview, layout_info = preprocess_for_ocr(raw_image_input)
        is_multi_char = layout_info["num_segments"] >= 2 or layout_info["aspect_ratio"] >= 1.35

        if is_multi_char:
            pred_text, confidence = _run_trocr_inference(ocr_rgb, single_component=False)
            seg_results = None
            if pred_text.isdigit() and _MODEL is not None:
                try:
                    segments = segment_characters(raw_image_input)
                    if len(segments) == len(pred_text):
                        seg_results = []
                        for seg in segments:
                            d, c, probs = _predict_single_digit_tensor(seg["tensor"])
                            seg_results.append({
                                "char": str(d),
                                "confidence": c,
                                "preprocessed_image": seg["preview"],
                                "probabilities": probs,
                            })
                except Exception:
                    seg_results = None

            return jsonify({
                "success": True,
                "mode": "auto",
                "detected_type": "word_or_sequence",
                "engine": "TrOCR Handwriting Transformer",
                "predicted_digit": None,
                "predicted_text": pred_text,
                "confidence": confidence,
                "probabilities": None,
                "preprocessed_image": ocr_preview,
                "segments": seg_results,
                "layout": layout_info,
            }), 200

        # Single-character input in Auto mode: evaluate both DNN and TrOCR to distinguish digits vs letters
        processed_tensor, dnn_preview = preprocess_image(raw_image_input)
        if _MODEL is not None:
            dnn_digit, dnn_conf, probs_dict = _predict_single_digit_tensor(processed_tensor)
        else:
            dnn_digit, dnn_conf, probs_dict = None, 0.0, None

        ocr_text, ocr_conf = "", 0.0
        try:
            ocr_text, ocr_conf = _run_trocr_inference(ocr_rgb, single_component=True)
        except Exception:
            if _MODEL is None:
                raise

        # Prefer TrOCR when it clearly identifies a single letter (and isn't just a visually ambiguous digit
        # or low-confidence misread of a high-confidence digit like '7' -> 'T')
        ambiguous_letters = {"O", "o", "I", "l", "S", "s", "Z", "z"}
        use_letter = (
            len(ocr_text) == 1
            and ocr_text.isalpha()
            and (
                _MODEL is None
                or (
                    ocr_text not in ambiguous_letters
                    and (ocr_conf >= 70.0 or (dnn_conf < 98.0 and ocr_conf >= 30.0))
                )
                or (dnn_conf < 85.0 and ocr_conf >= 30.0)
            )
        )

        if use_letter:
            return jsonify({
                "success": True,
                "mode": "auto",
                "detected_type": "single_letter",
                "engine": "TrOCR Handwriting Transformer",
                "predicted_digit": None,
                "predicted_text": ocr_text,
                "confidence": ocr_conf,
                "probabilities": probs_dict,
                "preprocessed_image": ocr_preview,
                "layout": layout_info,
            }), 200

        return jsonify({
            "success": True,
            "mode": "auto",
            "detected_type": "single_digit",
            "engine": "MNIST Deep Neural Network (DNN)",
            "predicted_digit": dnn_digit,
            "predicted_text": str(dnn_digit),
            "confidence": dnn_conf,
            "probabilities": probs_dict,
            "preprocessed_image": dnn_preview,
            "layout": layout_info,
        }), 200

    except ValueError as ve:
        return jsonify({
            "success": False,
            "error": str(ve)
        }), 400
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Prediction inference failed: {str(e)}"
        }), 500


if __name__ == "__main__":
    # Preload TrOCR in background so first word prediction in browser is fast
    threading.Thread(target=load_trocr_model, daemon=True).start()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
