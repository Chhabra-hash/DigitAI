"""
Utilities package for Handwritten Digit Recognition System.
"""
from .image_processing import preprocess_image, decode_base64_image

__all__ = ["preprocess_image", "decode_base64_image"]
