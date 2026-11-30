"""Augment input images while transforming bounding boxes with the same homography."""
import cv2
import numpy as np
from PIL import Image


def transform_boxes(boxes, matrix, size):
    width, height = size
    transformed = []
    for x1, y1, x2, y2 in boxes:
        corners = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64)
        points = cv2.perspectiveTransform(corners, np.asarray(matrix, dtype=np.float64))[0]
        lows = np.clip(points.min(axis=0), (0, 0), (width, height))
        highs = np.clip(points.max(axis=0), (0, 0), (width, height))
        transformed.append([*lows.tolist(), *highs.tolist()] if np.all(highs > lows) else None)
    return transformed


def augment(image, boxes, seed=0, effect="mixed"):
    rng = np.random.default_rng(seed)
    pixels = np.asarray(image.convert("RGB"))
    height, width = pixels.shape[:2]
    matrix = np.eye(3)
    if effect in {"mixed", "rotation", "perspective"}:
        if effect == "perspective":
            source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
            target = source + rng.uniform(-.04, .04, size=(4, 2)).astype(np.float32) * np.float32([width, height])
            matrix = cv2.getPerspectiveTransform(source, target)
        else:
            matrix[:2] = cv2.getRotationMatrix2D((width / 2, height / 2), float(rng.uniform(-6, 6)), 1)
        pixels = cv2.warpPerspective(pixels, matrix, (width, height), borderValue=(255, 255, 255))
    if effect in {"mixed", "illumination", "fade"}:
        light = np.linspace(.62, 1.05, width)[None, :, None]
        pixels = np.clip(pixels * light if effect != "fade" else .55 * pixels + 112, 0, 255).astype(np.uint8)
    if effect in {"mixed", "noise"}:
        pixels = np.clip(pixels + rng.normal(0, 6, pixels.shape), 0, 255).astype(np.uint8)
    if effect in {"blur", "mixed"}:
        kernel = np.zeros((5, 5))
        kernel[2, :] = .2
        pixels = cv2.filter2D(pixels, -1, kernel)
    if effect in {"mixed", "jpeg"}:
        _, encoded = cv2.imencode(".jpg", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 55])
        pixels = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    supported = {"mixed", "rotation", "perspective", "illumination", "fade", "noise", "blur", "jpeg"}
    if effect not in supported:
        raise ValueError(f"unsupported augmentation: {effect}")
    return Image.fromarray(pixels), transform_boxes(boxes, matrix, (width, height))
