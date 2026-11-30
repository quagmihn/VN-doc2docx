"""Image preprocessing and model tensor preparation."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(source):
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def preprocess(image, deskew=False, corners=None):
    """Return image and source-to-processed homography (after EXIF orientation)."""
    image = load_image(image)
    pixels = np.asarray(image)
    width, height = image.size
    transform = np.eye(3, dtype=np.float64)
    if corners is not None:
        source = np.asarray(corners, dtype=np.float32)
        target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
        if source.shape != (4, 2) or not np.isfinite(source).all() or not cv2.isContourConvex(source):
            raise ValueError("corners must form a finite convex quadrilateral in TL,TR,BR,BL order")
        transform = cv2.getPerspectiveTransform(source, target)
        if abs(np.linalg.det(transform)) < 1e-10:
            raise ValueError("degenerate perspective transform")
        pixels = cv2.warpPerspective(pixels, transform, (width, height), borderValue=(255, 255, 255))
    if deskew:
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        lines = cv2.HoughLinesP(cv2.Canny(gray, 50, 150), 1, np.pi / 180, 35, minLineLength=width // 5, maxLineGap=12)
        if lines is not None:
            dx = lines[:, 0, 2] - lines[:, 0, 0]
            dy = lines[:, 0, 3] - lines[:, 0, 1]
            angles = np.degrees(np.arctan2(dy, dx))
            angles = (angles + 90) % 180 - 90
            close = angles[np.abs(angles) <= 15]
            if len(close):
                rotation = cv2.getRotationMatrix2D((width / 2, height / 2), float(np.median(close)), 1)
                pixels = cv2.warpAffine(pixels, rotation, (width, height), borderValue=(255, 255, 255))
                transform = np.vstack((rotation, [0, 0, 1])) @ transform
    return Image.fromarray(pixels), transform


def page_tensor(image, size=(256, 320)):
    import torch

    height, width = size
    pixels = np.array(image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).div_(255)


def line_tensor(image, max_width=768):
    import torch

    height = 32
    width = max(8, min(max_width, round(image.width * height / max(image.height, 1))))
    pixels = np.array(image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).div_(255)


def find_font(path=None):
    import os

    choices = [path or os.environ.get("VN_DOCX_FONT"), "/usr/share/fonts/noto/NotoSans-Regular.ttf",
               "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
               "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for candidate in choices:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError("Vietnamese-capable TrueType font required. Set VN_DOCX_FONT.")
