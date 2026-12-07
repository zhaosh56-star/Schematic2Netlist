"""Estimate repeated black Canvas outlines from their antialiased edge intensities."""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _model():
    path = Path(__file__).with_name("assets") / "repeated-strokes-v1.npz"
    with np.load(path, allow_pickle=False) as data:
        return data["coefficients"], data["intercept"]


def repeated_strokes(gray, bbox):
    h, w = gray.shape
    x, y, r, b = np.clip(np.rint(bbox).astype(int), 0, (w, h, w, h))
    crop = gray[y:b, x:r]
    if min(crop.shape, default=0) < 7:
        return 1, 0.0
    coef, bias = _model()
    counts, confidence = [], []
    for view in (crop, crop[1:-1, 1:-1]):
        hist = np.bincount(view.ravel(), minlength=256)
        edges = hist[1:255]
        if (
            not hist[0]
            or not hist[255]
            or edges.sum() < 30
            or np.count_nonzero(edges) < 8
        ):
            return 1, 0.0
        features = np.r_[
            np.sqrt(edges / edges.sum()), edges.sum() / view.size, hist[0] / view.size
        ]
        logits = coef @ features + bias
        probs = np.exp(logits - logits.max())
        index = int(logits.argmax())
        probability = float(probs[index] / probs.sum())
        if index == 0 or probability < 0.98:
            return 1, probability
        counts.append(index + 1)
        confidence.append(probability)
    return (counts[0], min(confidence)) if counts[0] == counts[1] else (1, 0.0)
