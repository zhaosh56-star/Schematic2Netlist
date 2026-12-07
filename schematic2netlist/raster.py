from pathlib import Path

import cv2
import numpy as np


def read_png(path: Path):
    data = np.fromfile(path, np.uint8)
    if data[:8].tobytes() != b"\x89PNG\r\n\x1a\n":
        raise ValueError("The input must be a PNG image.")
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode PNG: {path}")
    if img.dtype == np.uint16:
        img = (img / 257).round().astype(np.uint8)
    if img.ndim == 2:
        return img
    gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    if img.shape[2] == 4:
        alpha = img[:, :, 3].astype(np.float32) / 255
        gray = (gray * alpha + 255 * (1 - alpha)).round().astype(np.uint8)
    return gray


def foreground(gray):
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    light_background = np.count_nonzero(binary) >= binary.size / 2
    if gray.min() == gray.max():
        return np.zeros_like(gray), np.zeros_like(gray)
    contrast = 255 - gray if light_background else gray.copy()
    binary = 255 - binary if light_background else binary
    return contrast, binary


def stroke_width(ink):
    """Modal short run across a stroke, using both scan directions."""
    counts = np.zeros(33, dtype=int)
    for rows in (ink, ink.T):
        padded = np.pad(rows > 0, ((0, 0), (1, 1)))
        _, starts = np.where(~padded[:, :-1] & padded[:, 1:])
        _, ends = np.where(padded[:, :-1] & ~padded[:, 1:])
        lengths = ends - starts
        counts += np.bincount(lengths[lengths < len(counts)], minlength=len(counts))
    return float(max(1, counts.argmax()))


def include_faint_wires(contrast, ink, width):
    """Recover long, light-coloured conductors lost at the global foreground threshold."""
    # A light antialiased edge runs close to its dark stroke. A grey conductor
    # has a centreline several stroke widths long away from any dark pixels.
    weak = cv2.inRange(contrast, 54, 255) & cv2.bitwise_not(ink)
    radius = max(1, round(width))
    near = cv2.dilate(
        ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    )
    isolated = weak & cv2.bitwise_not(near)
    if not np.any(isolated):
        return ink
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(isolated, connectivity=8)
    span = np.max(boxes[:, 2:4], axis=1)
    keep = (span >= max(5, 3.8 * width)) & (boxes[:, cv2.CC_STAT_AREA] >= span)
    keep[0] = False
    long_ink = keep[labels]
    if np.count_nonzero(long_ink) >= max(50, 12 * width * width):
        level = float(np.percentile(contrast[long_ink], 85))
        # A faint conductor between two dark crossings can be too short to
        # establish its own colour. Recover fragments carrying the same solid
        # ink value as the long strokes elsewhere on this drawing.
        same_colour = cv2.inRange(contrast, max(1, level - 8), min(255, level + 8))
        supported = np.zeros_like(keep)
        supported[labels[(isolated & same_colour) != 0]] = True
        supported[0] = False
        keep |= (
            supported
            & (span >= max(3, 1.3 * width))
            & (boxes[:, cv2.CC_STAT_AREA] >= span)
        )
    # The interior can follow diagonal wires and elbows. Restore its observed
    # cap up to a dark junction without following dark-stroke antialias halos.
    support = keep[labels].astype(np.uint8) * 255
    for _ in range(radius + 1):
        support = cv2.dilate(support, None) & weak
    return ink | support


def pale_symbol_view(contrast, ink, recovered, width):
    """Bring a second, light drawing colour into the detector's normal contrast range."""
    samples = contrast[(recovered != 0) & (ink == 0)]
    if samples.size < max(50, 12 * width * width):
        return None
    level = float(np.percentile(samples, 85))
    if not 45 <= level <= 165:
        return None
    # The strong grayscale value on those recovered strokes estimates their
    # actual ink colour. Keep the antialias ramp instead of thresholding it.
    lut = np.clip(np.arange(256) * min(4.0, 255 / level), 0, 255).astype(np.uint8)
    return cv2.LUT(contrast, lut)


def save_png(path, img):
    cv2.imencode(".png", img)[1].tofile(path)
