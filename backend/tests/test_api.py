"""
Integration and API tests for the Handwritten Digit Recognition Flask Backend (app.py).
Tests health check, model info, base64 predictions, file upload predictions,
validation errors, and response schema.
"""

import io
import base64
import pytest
from PIL import Image, ImageDraw, ImageFont

import app as flask_app_module
from app import app


@pytest.fixture
def client():
    """Create a Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def create_test_image_bytes():
    """Create a valid PNG image in bytes containing a handwritten '1' stroke."""
    img = Image.new("RGB", (120, 120), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.line([(60, 20), (60, 100)], fill=(0, 0, 0), width=10)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_home_page_renders(client):
    """Verify GET / returns HTTP 200 and HTML content."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Handwritten Digit Recognition" in response.data or b"html" in response.data.lower()


def test_health_check_endpoint(client):
    """Verify GET /api/health returns healthy status and metrics."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.get_json()
    assert "status" in data
    assert "model_loaded" in data


def test_model_info_endpoint(client):
    """Verify GET /api/model-info returns architectural specs and metrics."""
    response = client.get("/api/model-info")
    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert "architecture" in data
    assert data["framework"] == "TensorFlow / Keras"


def test_predict_endpoint_valid_base64(client):
    """Verify POST /api/predict returns valid prediction schema with base64 input."""
    img_bytes = create_test_image_bytes()
    b64_data = "data:image/png;base64," + base64.b64encode(img_bytes).decode("ascii")

    response = client.post(
        "/api/predict",
        json={"image": b64_data}
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert "predicted_digit" in data
    assert isinstance(data["predicted_digit"], int)
    assert 0 <= data["predicted_digit"] <= 9
    assert "confidence" in data
    assert isinstance(data["confidence"], (int, float))
    assert "probabilities" in data
    assert len(data["probabilities"]) == 10
    # Verify probabilities correspond to digits '0' through '9'
    for digit in range(10):
        assert str(digit) in data["probabilities"]
    assert "preprocessed_image" in data
    assert data["preprocessed_image"].startswith("data:image/png;base64,")


def test_predict_endpoint_valid_file_upload(client):
    """Verify POST /api/predict accepts multipart/form-data file uploads."""
    img_bytes = create_test_image_bytes()
    data = {
        "file": (io.BytesIO(img_bytes), "digit_sample.png")
    }
    response = client.post(
        "/api/predict",
        data=data,
        content_type="multipart/form-data"
    )
    assert response.status_code == 200
    res_data = response.get_json()
    assert res_data["success"] is True
    assert 0 <= res_data["predicted_digit"] <= 9


def test_predict_empty_payload(client):
    """Verify empty JSON payload returns 400 Bad Request."""
    response = client.post("/api/predict", json={})
    assert response.status_code == 400
    data = response.get_json()
    assert data["success"] is False
    assert "error" in data


def test_predict_invalid_file_extension(client):
    """Verify uploading an unsupported file format returns 400 Bad Request."""
    data = {
        "file": (io.BytesIO(b"fake txt content"), "test.txt")
    }
    response = client.post(
        "/api/predict",
        data=data,
        content_type="multipart/form-data"
    )
    assert response.status_code == 400
    res_data = response.get_json()
    assert res_data["success"] is False
    assert "Unsupported file type" in res_data["error"]


def test_predict_blank_image(client):
    """Verify an entirely blank/empty canvas returns 400 with a helpful message."""
    blank_img = Image.new("RGB", (100, 100), (255, 255, 255))
    buf = io.BytesIO()
    blank_img.save(buf, format="PNG")
    b64_blank = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    response = client.post("/api/predict", json={"image": b64_blank})
    assert response.status_code == 400
    res_data = response.get_json()
    assert res_data["success"] is False
    assert "blank" in res_data["error"].lower() or "empty" in res_data["error"].lower()


def test_missing_model_behavior(client, monkeypatch):
    """Verify 503 response when model is not available."""
    monkeypatch.setattr(flask_app_module, "_MODEL", None)
    monkeypatch.setattr(flask_app_module, "_MODEL_LOAD_ERROR", "Simulated missing model for test")
    monkeypatch.setattr(flask_app_module, "load_digit_model", lambda: None)

    response = client.post("/api/predict", json={"image": "dummy"})
    assert response.status_code == 503
    res_data = response.get_json()
    assert res_data["success"] is False
    assert "Model is not loaded" in res_data["error"]


def test_predict_invalid_mode(client):
    """Verify unsupported mode returns 400 Bad Request."""
    img_bytes = create_test_image_bytes()
    b64_data = "data:image/png;base64," + base64.b64encode(img_bytes).decode("ascii")
    response = client.post("/api/predict", json={"image": b64_data, "mode": "unknown_mode"})
    assert response.status_code == 400
    assert response.get_json()["success"] is False


def test_predict_multi_digit_mode(client):
    """Verify multi_digit mode segments and predicts multiple digits."""
    img = Image.new("L", (260, 120), 0)
    draw = ImageDraw.Draw(img)
    draw.ellipse([30, 20, 90, 100], outline=255, width=10)
    draw.line([(170, 20), (170, 100)], fill=255, width=10)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    response = client.post("/api/predict", json={"image": b64_data, "mode": "multi_digit"})
    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert data["mode"] == "multi_digit"
    assert len(data["segments"]) == 2
    assert len(data["predicted_text"]) == 2


def test_predict_word_and_auto_modes_sar(client):
    """Verify word and auto modes recognize handwritten word 'sar' accurately."""
    img = Image.new("RGB", (480, 200), (17, 24, 39))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\segoepr.ttf", 72)
    except Exception:
        font = ImageFont.load_default()
    draw.text((40, 30), "sar", fill=(255, 255, 255), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    res_word = client.post("/api/predict", json={"image": b64_data, "mode": "word"})
    assert res_word.status_code == 200
    word_data = res_word.get_json()
    assert word_data["success"] is True
    assert word_data["predicted_text"].lower() == "sar"

    res_auto = client.post("/api/predict", json={"image": b64_data, "mode": "auto"})
    assert res_auto.status_code == 200
    auto_data = res_auto.get_json()
    assert auto_data["success"] is True
    assert auto_data["predicted_text"].lower() == "sar"
