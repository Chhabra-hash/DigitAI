"""
Image Preprocessing Utilities for Handwritten Recognition.
Handles canvas exports, uploaded images, format conversion, polarity normalization,
bounding-box cropping with aspect ratio preservation, MNIST 28x28 center-of-mass
alignment, multi-character segmentation, and OCR preparation for TrOCR.
"""
import base64
import io
import numpy as np
from PIL import Image, ImageOps


def decode_base64_image(base64_str: str) -> Image.Image:
    """
    Decodes a base64 string (including data URL formats) into a PIL Image.
    """
    if not isinstance(base64_str, str):
        raise ValueError("Invalid input: expected string for base64 image decoding.")

    if "," in base64_str:
        _, encoded = base64_str.split(",", 1)
    else:
        encoded = base64_str

    try:
        image_bytes = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        return image
    except Exception as e:
        raise ValueError(f"Failed to decode base64 image: {str(e)}")


def _load_pil_image(image_input) -> Image.Image:
    """Load PIL Image from base64, path, bytes, file stream, or PIL Image and composite alpha."""
    if isinstance(image_input, str):
        if image_input.startswith("data:image/") or ";base64," in image_input or len(image_input) > 256:
            img = decode_base64_image(image_input)
        else:
            img = Image.open(image_input)
    elif isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input))
    elif hasattr(image_input, "read"):
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input.copy()
    else:
        raise ValueError("Unsupported image input type.")

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba_img = img.convert("RGBA")
        alpha = np.array(rgba_img)[:, :, 3]
        if np.mean(alpha < 50) > 0.5:
            rgb = np.array(rgba_img)[:, :, :3]
            stroke_brightness = np.mean(rgb[alpha > 50]) if np.any(alpha > 50) else 0
            bg_color = (0, 0, 0) if stroke_brightness > 127 else (255, 255, 255)
            background = Image.new("RGBA", rgba_img.size, bg_color + (255,))
            img = Image.alpha_composite(background, rgba_img).convert("RGB")
        else:
            background = Image.new("RGB", rgba_img.size, (255, 255, 255))
            background.paste(rgba_img, mask=rgba_img.split()[3])
            img = background

    return img


def _normalize_to_mnist_array(img: Image.Image) -> np.ndarray:
    """
    Convert image to grayscale float32 array in MNIST polarity
    (bright foreground strokes on 0-valued dark background).
    """
    gray_img = img.convert("L")
    img_arr = np.array(gray_img, dtype=np.float32)

    if img_arr.size == 0 or img_arr.shape[0] < 5 or img_arr.shape[1] < 5:
        raise ValueError("Image dimensions are too small to contain a digit.")

    border_pixels = np.concatenate([
        img_arr[0, :], img_arr[-1, :], img_arr[:, 0], img_arr[:, -1]
    ])
    if np.mean(border_pixels) > 127:
        gray_img = ImageOps.invert(gray_img)
        img_arr = np.array(gray_img, dtype=np.float32)

    # Adaptive floor for slightly off-white/off-black scans while keeping clean threshold >= 35
    bg_estimate = float(np.percentile(border_pixels if np.mean(border_pixels) <= 127 else 255.0 - border_pixels, 90))
    threshold = max(35.0, min(90.0, bg_estimate + 20.0))
    img_arr = np.where(img_arr > threshold, img_arr, 0.0)

    if np.max(img_arr) < 20 or np.sum(img_arr > threshold) < 8:
        raise ValueError("Empty or blank image. Please draw or upload a clearly visible digit or text.")

    return img_arr


def _encode_png_data_url(pil_img: Image.Image) -> str:
    """Encode a PIL Image as a PNG data URL."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _crop_and_center_digit(fg_arr: np.ndarray, target_size=(28, 28)):
    """
    Crop non-zero foreground array, resize preserving aspect ratio into max 20x20 box,
    center by pixel center-of-mass inside target_size, and return (tensor, preview_b64).
    """
    rows = np.any(fg_arr > 0, axis=1)
    cols = np.any(fg_arr > 0, axis=0)
    if not np.any(rows) or not np.any(cols):
        raise ValueError("No handwritten digit stroke detected.")

    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    box_w = max(1, int(x_max - x_min + 1))
    box_h = max(1, int(y_max - y_min + 1))

    cleaned_img = Image.fromarray(fg_arr.astype(np.uint8))
    cropped = cleaned_img.crop((int(x_min), int(y_min), int(x_max + 1), int(y_max + 1)))

    max_dim = 20
    if box_w >= box_h:
        new_w = max_dim
        new_h = max(1, int(round((box_h * max_dim) / box_w)))
    else:
        new_h = max_dim
        new_w = max(1, int(round((box_w * max_dim) / box_h)))

    resized_digit = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas_28 = Image.new("L", target_size, 0)
    paste_x = (target_size[0] - new_w) // 2
    paste_y = (target_size[1] - new_h) // 2
    canvas_28.paste(resized_digit, (paste_x, paste_y))

    # Align by center-of-mass to match official MNIST centering
    carr = np.array(canvas_28, dtype=np.float32)
    total_mass = float(np.sum(carr))
    if total_mass > 0:
        ys, xs = np.indices(carr.shape)
        cy = float(np.sum(ys * carr) / total_mass)
        cx = float(np.sum(xs * carr) / total_mass)
        shift_x = int(round((target_size[0] - 1) / 2.0 - cx))
        shift_y = int(round((target_size[1] - 1) / 2.0 - cy))
        # Clamp shift so stroke pixels stay inside the frame
        max_shift = 4
        shift_x = max(-max_shift, min(max_shift, shift_x))
        shift_y = max(-max_shift, min(max_shift, shift_y))
        if shift_x != 0 or shift_y != 0:
            shifted_canvas = Image.new("L", target_size, 0)
            shifted_canvas.paste(canvas_28, (shift_x, shift_y))
            canvas_28 = shifted_canvas
            carr = np.array(canvas_28, dtype=np.float32)

    final_arr = np.clip(carr / 255.0, 0.0, 1.0).astype(np.float32)
    processed_tensor = np.expand_dims(final_arr, axis=0)
    return processed_tensor, _encode_png_data_url(canvas_28)


def _find_horizontal_segments(img_arr: np.ndarray, min_gap_px: int = 3):
    """
    Detect horizontally separated foreground regions (left-to-right).
    Returns list of bounding boxes (x_min, y_min, x_max, y_max).
    """
    col_active = np.any(img_arr > 0, axis=0)
    if not np.any(col_active):
        return []

    raw_spans = []
    in_span = False
    start = 0
    for x, active in enumerate(col_active):
        if active and not in_span:
            start = x
            in_span = True
        elif not active and in_span:
            raw_spans.append((start, x - 1))
            in_span = False
    if in_span:
        raw_spans.append((start, len(col_active) - 1))

    # Merge tiny gaps (< min_gap_px) inside broken strokes
    merged_spans = []
    for s, e in raw_spans:
        if merged_spans and (s - merged_spans[-1][1] - 1) < min_gap_px:
            merged_spans[-1] = (merged_spans[-1][0], e)
        else:
            merged_spans.append((s, e))

    boxes = []
    for x0, x1 in merged_spans:
        sub = img_arr[:, x0:x1 + 1]
        if np.sum(sub > 0) < 8:
            continue
        rows = np.any(sub > 0, axis=1)
        y0, y1 = np.where(rows)[0][[0, -1]]
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
    return boxes


def preprocess_image(image_input, target_size=(28, 28)):
    """
    Preprocess an input image for MNIST Deep Neural Network inference.

    Returns:
        tuple: (processed_tensor, preview_base64)
            - processed_tensor: np.ndarray of shape (1, 28, 28), float32, range [0, 1]
            - preview_base64: str, data URL for preprocessed 28x28 image preview
    """
    img = _load_pil_image(image_input)
    img_arr = _normalize_to_mnist_array(img)
    return _crop_and_center_digit(img_arr, target_size=target_size)


def segment_characters(image_input, target_size=(28, 28)):
    """
    Segment multi-character image horizontally into individual 28x28 tensors.

    Returns:
        list of dicts: [{"tensor": ndarray(1,28,28), "preview": b64, "bbox": (x0,y0,x1,y1)}, ...]
    """
    img = _load_pil_image(image_input)
    img_arr = _normalize_to_mnist_array(img)
    boxes = _find_horizontal_segments(img_arr, min_gap_px=4)
    if not boxes:
        raise ValueError("Empty or blank image. Please draw or upload clearly visible digits.")

    segments = []
    for x0, y0, x1, y1 in boxes:
        crop_arr = img_arr[y0:y1 + 1, x0:x1 + 1]
        tensor, preview_b64 = _crop_and_center_digit(crop_arr, target_size=target_size)
        segments.append({
            "tensor": tensor,
            "preview": preview_b64,
            "bbox": [x0, y0, x1, y1],
        })
    return segments


def preprocess_for_ocr(image_input):
    """
    Prepare an image for handwriting OCR (TrOCR):
    - Normalizes polarity to dark ink on crisp white background
    - Tightly crops around ink with proportional padding so narrow chars aren't distorted
    - Returns (rgb_pil_image, preview_b64, layout_info)
    """
    img = _load_pil_image(image_input)
    img_arr = _normalize_to_mnist_array(img)

    rows = np.any(img_arr > 0, axis=1)
    cols = np.any(img_arr > 0, axis=0)
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    box_w = int(x_max - x_min + 1)
    box_h = int(y_max - y_min + 1)

    boxes = _find_horizontal_segments(img_arr, min_gap_px=4)
    layout_info = {
        "num_segments": len(boxes),
        "box_width": box_w,
        "box_height": box_h,
        "aspect_ratio": round(box_w / max(1, box_h), 3),
    }

    # Invert clean foreground back to black ink on white paper for TrOCR
    cropped_fg = img_arr[y_min:y_max + 1, x_min:x_max + 1]
    max_val = float(np.max(cropped_fg))
    if max_val > 0:
        cropped_fg = np.clip((cropped_fg / max_val) * 255.0, 0, 255)
    black_on_white = (255.0 - cropped_fg).astype(np.uint8)
    cropped_pil = Image.fromarray(black_on_white, mode="L")

    pad_y = max(28, int(box_h * 0.35))
    pad_x = max(48, int(max(box_w, box_h) * 0.6)) if box_w < box_h * 1.2 else max(32, int(box_h * 0.35))
    white_bg = Image.new("L", (box_w + 2 * pad_x, box_h + 2 * pad_y), 255)
    white_bg.paste(cropped_pil, (pad_x, pad_y))

    rgb_img = white_bg.convert("RGB")
    return rgb_img, _encode_png_data_url(white_bg), layout_info
