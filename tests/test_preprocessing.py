"""
Unit tests for Image Preprocessing Pipeline (utils/image_processing.py).
Tests tensor output shapes, normalization, color formats, transparency,
polarity detection, aspect ratio preservation, and error handling.
"""

import io
import base64
import pytest
import numpy as np
from PIL import Image, ImageDraw

from utils.image_processing import (
    preprocess_image,
    decode_base64_image,
    segment_characters,
    preprocess_for_ocr,
)


def create_synthetic_digit_image(mode="RGB", bg_color=255, stroke_color=0, size=(100, 100)):
    """Helper to create a test image containing a clear synthetic stroke."""
    if mode == "RGBA":
        img = Image.new("RGBA", size, (255, 255, 255, 0) if bg_color is None else (bg_color, bg_color, bg_color, 255))
        draw = ImageDraw.Draw(img)
        draw.line([(30, 20), (30, 80)], fill=(stroke_color, stroke_color, stroke_color, 255), width=8)
        draw.line([(30, 20), (20, 30)], fill=(stroke_color, stroke_color, stroke_color, 255), width=8)
    elif mode == "RGB":
        img = Image.new("RGB", size, (bg_color, bg_color, bg_color))
        draw = ImageDraw.Draw(img)
        draw.line([(30, 20), (30, 80)], fill=(stroke_color, stroke_color, stroke_color), width=8)
        draw.line([(30, 20), (20, 30)], fill=(stroke_color, stroke_color, stroke_color), width=8)
    elif mode == "L":
        img = Image.new("L", size, bg_color)
        draw = ImageDraw.Draw(img)
        draw.line([(30, 20), (30, 80)], fill=stroke_color, width=8)
        draw.line([(30, 20), (20, 30)], fill=stroke_color, width=8)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return img


def test_preprocessing_output_shape_and_range():
    """Verify output tensor is exactly (1, 28, 28) and values are in [0.0, 1.0]."""
    img = create_synthetic_digit_image(mode="RGB", bg_color=255, stroke_color=0)
    tensor, preview_b64 = preprocess_image(img)

    assert isinstance(tensor, np.ndarray), "Output must be a numpy ndarray"
    assert tensor.shape == (1, 28, 28), f"Expected shape (1, 28, 28), got {tensor.shape}"
    assert tensor.dtype == np.float32, f"Expected float32, got {tensor.dtype}"
    assert np.all(tensor >= 0.0), "Normalized values must be >= 0.0"
    assert np.all(tensor <= 1.0), "Normalized values must be <= 1.0"
    assert np.max(tensor) > 0.0, "Processed image should have foreground stroke pixels"
    assert preview_b64.startswith("data:image/png;base64,"), "Preview must be a PNG data URL"


def test_rgb_and_grayscale_handling():
    """Verify both RGB and Grayscale images are preprocessed properly."""
    img_rgb = create_synthetic_digit_image(mode="RGB", bg_color=255, stroke_color=0)
    tensor_rgb, _ = preprocess_image(img_rgb)

    img_gray = create_synthetic_digit_image(mode="L", bg_color=255, stroke_color=0)
    tensor_gray, _ = preprocess_image(img_gray)

    assert tensor_rgb.shape == (1, 28, 28)
    assert tensor_gray.shape == (1, 28, 28)


def test_transparent_canvas_handling():
    """Verify transparent canvas exports (RGBA) are composited cleanly."""
    img_rgba = create_synthetic_digit_image(mode="RGBA", bg_color=None, stroke_color=0)
    tensor, _ = preprocess_image(img_rgba)
    assert tensor.shape == (1, 28, 28)
    assert np.max(tensor) > 0.5


def test_polarity_normalization():
    """
    Verify both black-on-white (scanned paper) and white-on-black (chalkboard/drawing)
    result in MNIST polarity (white digit > 0 on black background ~ 0).
    """
    # 1. Black stroke on white background
    img_dark_on_light = create_synthetic_digit_image(mode="L", bg_color=255, stroke_color=0)
    tensor_1, _ = preprocess_image(img_dark_on_light)

    # 2. White stroke on black background
    img_light_on_dark = create_synthetic_digit_image(mode="L", bg_color=0, stroke_color=255)
    tensor_2, _ = preprocess_image(img_light_on_dark)

    # In both cases, background edges should be 0.0, and the stroke center should be positive
    assert tensor_1[0, 0, 0] == 0.0, "Background edge should be 0 in inverted MNIST format"
    assert tensor_2[0, 0, 0] == 0.0, "Background edge should be 0 in standard MNIST format"
    assert np.max(tensor_1) > 0.5, "Stroke intensity should be bright"
    assert np.max(tensor_2) > 0.5, "Stroke intensity should be bright"


def test_base64_data_url_input():
    """Verify base64 data URLs from HTML5 canvas are accepted and decoded correctly."""
    img = create_synthetic_digit_image(mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_str = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    tensor, _ = preprocess_image(b64_str)
    assert tensor.shape == (1, 28, 28)


def test_empty_blank_image_rejection():
    """Verify completely blank/white or black canvas raises ValueError."""
    blank_white = Image.new("RGB", (100, 100), (255, 255, 255))
    with pytest.raises(ValueError, match="Empty or blank image|No handwritten digit stroke"):
        preprocess_image(blank_white)

    blank_black = Image.new("RGB", (100, 100), (0, 0, 0))
    with pytest.raises(ValueError, match="Empty or blank image|No handwritten digit stroke"):
        preprocess_image(blank_black)


def test_corrupt_or_invalid_image_rejection():
    """Verify corrupt bytes or invalid base64 raise appropriate ValueError."""
    corrupt_bytes = b"this-is-not-an-image-data-stream"
    with pytest.raises(Exception):
        preprocess_image(corrupt_bytes)

    with pytest.raises(ValueError):
        decode_base64_image("invalid_base64_string!!!")


def test_segment_characters_multi_digit():
    """Verify multi-character images are segmented left-to-right into 28x28 tensors."""
    img = Image.new("L", (240, 120), 0)
    draw = ImageDraw.Draw(img)
    # Draw two separated digits: '1' on left, '0' on right
    draw.line([(45, 20), (45, 100)], fill=255, width=10)
    draw.ellipse([135, 20, 195, 100], outline=255, width=10)

    segments = segment_characters(img)
    assert len(segments) == 2
    assert segments[0]["tensor"].shape == (1, 28, 28)
    assert segments[1]["tensor"].shape == (1, 28, 28)
    assert segments[0]["bbox"][0] < segments[1]["bbox"][0]


def test_preprocess_for_ocr_polarity_and_layout():
    """Verify OCR preprocessing normalizes dark/light polarity and detects multi-char layout."""
    img = Image.new("RGB", (320, 120), (17, 24, 39))
    draw = ImageDraw.Draw(img)
    draw.line([(40, 25), (40, 95)], fill=(255, 255, 255), width=10)
    draw.ellipse([120, 25, 180, 95], outline=(255, 255, 255), width=10)

    ocr_img, preview_b64, layout = preprocess_for_ocr(img)
    assert ocr_img.mode == "RGB"
    assert preview_b64.startswith("data:image/png;base64,")
    assert layout["num_segments"] == 2
    # Corners of OCR image should be crisp white (255) for TrOCR
    assert ocr_img.getpixel((0, 0)) == (255, 255, 255)
