"""Stroke-scaled raster views shared by detector training and deployed inference."""

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .classes import ROUTING_CLASSES
from .symbols import catalog, device_from_box, distinct_poses, matching_poses


def page_scale(records, *, body=False):
    estimates = []
    for r in records:
        if (
            r["kind"] in ROUTING_CLASSES
            or r["kind"] in {"port", "port-filled"}
            or r.get("score", 1) < 0.45
        ):
            continue
        x, y, a, b = r["bbox"]
        if body:
            observed = np.log((a - x) / (b - y))
            poses = matching_poses(r["kind"], r, True)
            if not poses:
                continue

            def aspect_error(p, observed=observed):
                _, _, w, h = p.detection_box(True)
                return abs(observed - np.log(w / h))

            p = min(poses, key=aspect_error)
        else:
            p = catalog()[r["kind"]][0]
        estimates.append(max(a - x, b - y) * p.ppu / max(p.detection_box(body)[2:]))
    return float(np.median(estimates)) if estimates else None


@lru_cache(maxsize=48)
def _poses(kind, body):
    return tuple(distinct_poses(matching_poses(kind, {}, body)))


@lru_cache(maxsize=16)
def _bulk_axis(kind, rotation, mirror):
    matches = [
        p for p in catalog()[kind] if p.rotation == rotation and p.mirror_x == mirror
    ]
    small = next(p for p in matches if len(p.pins) == 3)
    large = next(p for p in matches if len(p.pins) == 4)
    gate = next(p for p in small.pins if p.name == "G")
    pins = {p.name: p for p in large.pins}
    delta = np.subtract(gate.xy, pins["G"].xy)
    end = np.asarray(pins["B"].xy) + delta
    length = round(np.linalg.norm(end - gate.xy))
    axis = -np.asarray(gate.direction)
    xy = np.rint(np.asarray(gate.xy) + np.arange(length)[:, None] * axis).astype(int)
    inside = (xy >= 0).all(axis=1) & (xy < small.ink.shape[::-1]).all(axis=1)
    ink = np.zeros(length, bool)
    ink[inside] = small.ink[xy[inside, 1], xy[inside, 0]] > 90
    channel = np.flatnonzero(ink)[-1]
    gap = np.flatnonzero(~ink[:channel])
    return large, delta, length, channel, float(np.mean(gap))


def observe_bulk_lead(dev, pose, contrast, x, y, fx, fy):
    """A three-pin drawing can carry a separate wire at the back of its channel."""
    large, delta, length, channel, gap = _bulk_axis(
        dev.kind, pose.rotation, pose.mirror_x
    )
    gate = next(p for p in dev.pins if p.name == "G")
    axis = -np.asarray(gate.direction)
    factor = np.linalg.norm(axis * (fx, fy))
    origin = np.asarray(gate.xy)
    xy = np.rint(
        origin + np.arange(math.ceil(length * factor) + 1)[:, None] * axis
    ).astype(int)
    if (xy < 0).any() or (xy >= contrast.shape[::-1]).any():
        return
    profile = contrast[xy[:, 1], xy[:, 0]]
    first = math.ceil((channel + 1) * factor)
    end = math.floor(length * factor) - 1
    if (
        end <= first
        or profile[round(gap * factor)] >= 64
        or profile[first:end].min() < 64
    ):
        return
    # The dielectric gap remains visibly open. A continuous route from the
    # gate across that gap instead uses the existing gate-through tracing rule.
    shift = delta * (fx, fy)
    expanded = large.place(dev.id, x + shift[0], y + shift[1], fx, fy, dev.score)
    dev.pins.append(next(p for p in expanded.pins if p.name == "B"))
    dev.bbox = expanded.bbox
    dev.hull = expanded.hull


def source_axis_score(fit, contrast):
    """A source terminal should carry ink between the ring and the tip on both sides."""
    score, pose, x, y, fx, fy, _ = fit
    device = pose.place("", x, y, fx, fy)
    support = []
    fractions = np.array((0.15, 0.35, 0.55, 0.75))[:, None]
    for pin in device.pins:
        direction = np.asarray(pin.direction)
        normal = np.array([-direction[1], direction[0]])
        centre = pin.xy - fractions * pin.lead * direction
        samples = np.rint(
            centre[:, None, :] + np.arange(-1, 2)[None, :, None] * normal
        ).astype(int)
        if (samples < 0).any() or (samples >= contrast.shape[::-1]).any():
            return score
        brightness = contrast[samples[:, :, 1], samples[:, :, 0]].max(axis=1)
        support.append(np.minimum(brightness / 128, 1).mean())
    return score - 0.10 * (1 - min(support))


def supply_stem_pixels(fit, contrast):
    """Sample longitudinal tracks inside the fitted supply stem, away from its bus and cap."""
    _, pose, x, y, fx, fy, _ = fit
    dev = pose.place("", x, y, fx, fy)
    pin = dev.pins[0]
    axis = np.asarray(pin.direction)
    normal = np.array([-axis[1], axis[0]])
    extent = np.dot(np.abs(axis), np.subtract(dev.bbox[2:], dev.bbox[:2]))
    cap_edge = np.asarray(pin.xy) - extent * axis
    unit = pose.ppu * np.linalg.norm(normal * (fx, fy))
    steps = np.arange(math.ceil(0.12 * pin.lead), math.floor(0.90 * pin.lead) + 1)
    if len(steps) < 4:
        return None
    radius = max(1, math.ceil(0.70 * unit))
    tracks = (pin.xy - steps[:, None] * axis)[:, None, :] + np.arange(
        -radius, radius + 1
    )[None, :, None] * normal
    xy = np.rint(tracks).astype(int)
    if (xy < 0).any() or (xy >= contrast.shape[::-1]).any():
        return None
    return cap_edge, contrast[xy[:, :, 1], xy[:, :, 0]], unit


def select_supply_pose(best, fits, contrast):
    # A junction dot and transverse bus at the tip can lower the whole-glyph
    # correlation of the correct T. Reverse only across the same observed bar.
    current = supply_stem_pixels(best, contrast)
    if current is None or current[1].max() >= 64:
        return best
    direction = best[1].pins[0].direction
    opposite = fits.get((-direction[0], -direction[1]))
    if opposite is None or opposite[0] < 0.45:
        return best
    other = supply_stem_pixels(opposite, contrast)
    if other is None or np.linalg.norm(current[0] - other[0]) > 4 * max(
        current[2], other[2]
    ):
        return best
    # A single straight track must carry ink along the shaft. A nearby label
    # or a short stroke hitting one sample cannot establish the connection.
    return opposite if other[1].min(axis=0).max() >= 96 else best


def _fit_device(record, contrast, scale, *, body=False):
    """Refine a learned box and its pin pose against the surrounding original PNG pixels."""
    if not scale or "pins" in record:
        return device_from_box(record, contrast, body=body), 0.0
    x, y, r, b = record["bbox"]
    cx, cy = (x + r) / 2, (y + b) / 2
    margin = max(4, round(0.14 * max(r - x, b - y)))
    h, w = contrast.shape
    best = None
    constrained = any(key in record for key in ("rotation", "mirror_x", "pin_count"))
    verify_axis = (
        body
        and not constrained
        and record["kind"] in {"current-source", "voltage-source"}
    )
    verify_supply = body and not constrained and record["kind"] == "vdd-port"
    axis_fits = {}
    poses = (
        tuple(distinct_poses(matching_poses(record["kind"], record, body)))
        if constrained
        else _poses(record["kind"], body)
    )
    for pose in poses:
        ph, pw = pose.ink.shape
        l, t, iw, ih = pose.detection_box(body)
        measured = max(r - x, b - y) * pose.ppu / max(iw, ih)
        scales = {scale * 0.96, scale, scale * 1.04}
        if 0.80 * scale < measured < 1.22 * scale or (
            body and 0.57 * scale < measured < 1.75 * scale
        ):
            scales.add(measured)
        sizes = {
            (max(3, round(pw * s / pose.ppu)), max(3, round(ph * s / pose.ppu)))
            for s in scales
        }
        for tw, th in sorted(sizes):
            fx, fy = tw / pw, th / ph
            tx, ty = round(cx - (l + iw / 2) * fx), round(cy - (t + ih / 2) * fy)
            left, top = tx - margin, ty - margin
            right, bottom = tx + tw + margin, ty + th + margin
            roi = contrast[max(0, top) : min(h, bottom), max(0, left) : min(w, right)]
            if not roi.size:
                continue
            if left < 0 or top < 0 or right > w or bottom > h:
                roi = cv2.copyMakeBorder(
                    roi,
                    max(0, -top),
                    max(0, bottom - h),
                    max(0, -left),
                    max(0, right - w),
                    cv2.BORDER_CONSTANT,
                    value=0,
                )
            if roi.shape[0] < th or roi.shape[1] < tw:
                continue
            glyph = cv2.resize(pose.ink, (tw, th), interpolation=cv2.INTER_AREA)
            corr = cv2.matchTemplate(roi, glyph, cv2.TM_CCOEFF_NORMED)
            _, score, _, (ox, oy) = cv2.minMaxLoc(corr)
            pixel_correlation = score
            score -= 0.018 * (abs(ox - margin) + abs(oy - margin)) / margin
            fit = (score, pose, left + ox, top + oy, fx, fy, pixel_correlation)
            if best is None or score > best[0]:
                best = fit
            if verify_axis or verify_supply:
                axis = pose.pins[0].direction if verify_supply else pose.rotation % 180
                if axis not in axis_fits or score > axis_fits[axis][0]:
                    axis_fits[axis] = fit
    if verify_axis and len(axis_fits) == 2 and best[0] < 0.90:
        best = max(axis_fits.values(), key=lambda fit: source_axis_score(fit, contrast))
    elif verify_supply and best is not None:
        best = select_supply_pose(best, axis_fits, contrast)
    if best is None or best[0] < 0.45:
        return device_from_box(record, contrast, body=body), 0.0
    _, pose, x, y, fx, fy, pixel_correlation = best
    dev = pose.place(record.get("id", ""), x, y, fx, fy, record.get("score"))
    dev.kind = record["kind"]
    if body and not constrained and dev.kind in {"nmos", "pmos"} and len(dev.pins) == 3:
        observe_bulk_lead(dev, pose, contrast, x, y, fx, fy)
    if constrained and dev.ambiguous_ds:
        dev.ambiguous_ds = any(
            (p.rotation, p.mirror_x) == pose.reversed_ds_pose for p in poses
        )
    return dev, pixel_correlation


def align_device(record, contrast, scale, *, body=False):
    return _fit_device(record, contrast, scale, body=body)[0]


def fitted_mos_bitmap(device):
    """Reconstruct the raster used for a fitted three-terminal MOS at image coordinates."""
    pose = next(
        p
        for p in catalog()[device.kind]
        if len(p.pins) == 3
        and (p.rotation, p.mirror_x) == (device.rotation, device.mirror_x)
    )
    l, t, r, b = device.bbox
    x, y, w, h = pose.ink_box
    fx, fy = (r - l) / w, (b - t) / h
    size = (round(pose.ink.shape[1] * fx), round(pose.ink.shape[0] * fy))
    return (
        round(l - x * fx),
        round(t - y * fy),
        cv2.resize(pose.ink, size, interpolation=cv2.INTER_AREA),
    )


def opposite_arrow_visible(current, alternative, contrast, width):
    """Compare only the pixels that distinguish two arrows at the same fitted leads."""
    if len(current.pins) != 3 or len(alternative.pins) != 3:
        return False
    a, b = ({p.name: p for p in d.pins} for d in (current, alternative))
    if a.keys() != b.keys() or any(
        a[n].direction != b[n].direction or math.dist(a[n].xy, b[n].xy) > 0.50 * width
        for n in a
    ):
        return False
    bitmaps = [fitted_mos_bitmap(d) for d in (current, alternative)]
    x0 = min(x for x, _, _ in bitmaps)
    y0 = min(y for _, y, _ in bitmaps)
    x1 = max(x + im.shape[1] for x, _, im in bitmaps)
    y1 = max(y + im.shape[0] for _, y, im in bitmaps)
    if x0 < 0 or y0 < 0 or x1 > contrast.shape[1] or y1 > contrast.shape[0]:
        return False
    observed = contrast[y0:y1, x0:x1]
    glyphs = []
    for x, y, im in bitmaps:
        glyph = np.zeros_like(observed)
        glyph[y - y0 : y - y0 + im.shape[0], x - x0 : x - x0 + im.shape[1]] = im
        glyphs.append(glyph)
    first, second = glyphs
    current_only = (first >= 150) & (second <= 70)
    alternative_only = (second >= 150) & (first <= 70)
    if min(current_only.sum(), alternative_only.sum()) < max(3, 0.30 * width**2):
        return False
    _, _, w, h = cv2.boundingRect((current_only | alternative_only).astype(np.uint8))
    if max(w, h) > 0.40 * max(observed.shape):
        return False
    peak = observed.max()
    return bool(
        peak >= 64
        and observed[current_only].mean() < 0.35 * peak
        and observed[alternative_only].mean() > 0.75 * peak
    )


def capacitor_explained_by_gate(capacitor, mos, contrast, width):
    """Test whether a fitted MOS already draws both proposed plates on a solid gate wire."""
    if len(mos.pins) != 3:
        return False
    endpoints = np.array([pin.xy for pin in capacitor.pins])
    span = np.linalg.norm(endpoints[1] - endpoints[0])
    if span < 9 * width:
        return False
    axis = (endpoints[1] - endpoints[0]) / span
    normal = np.array([-axis[1], axis[0]])
    center = endpoints.mean(axis=0)
    gate = next(pin for pin in mos.pins if pin.name == "G")
    if (
        abs(np.dot(axis, gate.direction)) < 0.99
        or abs(np.dot(center - gate.xy, normal)) > width
    ):
        return False
    left, top, right, bottom = mos.bbox
    if not (left <= center[0] <= right and top <= center[1] <= bottom):
        return False
    # A true dielectric gap interrupts this centreline. Check continuous rows
    # separately so that diagonal antialiasing cannot synthesize a connection.
    along = np.arange(-math.ceil(0.17 * span), math.ceil(0.17 * span) + 1)
    band = np.arange(-math.floor(width / 2), math.floor(width / 2) + 1)
    xy = np.rint(
        center + along[:, None, None] * axis + band[None, :, None] * normal
    ).astype(int)
    if (
        (xy < 0).any()
        or (xy >= contrast.shape[::-1]).any()
        or not (contrast[xy[:, :, 1], xy[:, :, 0]] >= 72).all(axis=0).any()
    ):
        return False
    x, y, glyph = fitted_mos_bitmap(mos)
    across = span * np.array([-0.12, -0.075, 0.075, 0.12])
    for side in (-1, 1):
        plate = side * 0.08 * span + np.arange(
            -math.ceil(width / 2), math.ceil(width / 2) + 1
        )
        xy = np.rint(
            center
            - [x, y]
            + plate[:, None, None] * axis
            + across[None, :, None] * normal
        ).astype(int)
        if (
            (xy < 0).any()
            or (xy >= glyph.shape[::-1]).any()
            or not (glyph[xy[:, :, 1], xy[:, :, 0]] >= 128).all(axis=1).any()
        ):
            return False
    return True


def source_has_lead(contrast, box):
    """A source's circular outline extends into an intrinsic terminal lead."""
    x, y, right, bottom = np.rint(box).astype(int)
    side = min(right - x, bottom - y)
    margin = max(3, round(0.16 * side))
    pad = margin + 2
    h, w = contrast.shape
    if side < 8 or x < pad or y < pad or right + pad >= w or bottom + pad >= h:
        return True
    patch = contrast[y - pad : bottom + pad + 1, x - pad : right + pad + 1]
    foreground = (patch >= max(32, int(patch.max() * 0.25))).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    core = labels[pad : pad + bottom - y + 1, pad : pad + right - x + 1]
    for label in np.unique(core[core != 0]):
        yy, xx = np.nonzero(core == label)
        if np.ptp(xx) < 0.55 * (right - x) or np.ptp(yy) < 0.55 * (bottom - y):
            continue
        left, top, rw, rh, _ = stats[label]
        if (
            left < pad - margin
            or top < pad - margin
            or left + rw > pad + right - x + margin
            or top + rh > pad + bottom - y + margin
        ):
            return True
    return False


def suppress_symbol_conflicts(records, iou):
    """Keep the strongest symbol at a shared position, retaining crossing/junction evidence."""
    if not 0 < iou <= 1:
        raise ValueError("symbol_conflict_iou must be in (0, 1]")
    symbols = [i for i, rec in enumerate(records) if rec["kind"] not in ROUTING_CLASSES]
    boxes = []
    for i in symbols:
        x, y, right, bottom = records[i]["bbox"]
        boxes.append([x, y, right - x, bottom - y])
    selected = cv2.dnn.NMSBoxes(boxes, [records[i]["score"] for i in symbols], 0.0, iou)
    keep = {symbols[i] for i in np.asarray(selected, dtype=int).ravel()}
    return [
        r for i, r in enumerate(records) if i in keep or r["kind"] in ROUTING_CLASSES
    ]


def confirm_ports(raw, threshold, contrast, scale, min_correlation):
    if not scale:
        return []

    def center(rec):
        return np.asarray(rec["bbox"]).reshape(2, 2).mean(axis=0)

    dots = [
        center(rec)
        for rec in raw
        if rec["kind"] == "junction_dot" and rec["score"] >= threshold
    ]
    ports = []
    for rec in raw:
        if rec["score"] >= threshold or rec["kind"] not in {"port", "port-filled"}:
            continue
        if rec["kind"] == "port-filled" and any(
            np.linalg.norm(center(rec) - q) < 2.5 * scale for q in dots
        ):
            continue
        device, similarity = _fit_device(rec, contrast, scale)
        if similarity >= min_correlation:
            ports.append(device)
    return ports


def windows(shape, stroke):
    h, w = shape[:2]
    side = int(np.clip(round(300 * stroke), 320, 3200))

    def starts(length):
        if length <= side:
            return [0]
        return (
            np.linspace(
                0, length - side, int(np.ceil((length - side) / (side * 0.74))) + 1
            )
            .round()
            .astype(int)
            .tolist()
        )

    return [
        (x, y, min(x + side, w), min(y + side, h)) for y in starts(h) for x in starts(w)
    ]


@lru_cache(maxsize=2)
def _load(path, modified):
    from ultralytics import YOLO

    return YOLO(path)


def predict(gray, stroke, weights, conf=0.25, imgsz=512, *, with_tile_candidates=False):
    weights = Path(weights).resolve()
    model = _load(str(weights), weights.stat().st_mtime_ns)
    views = windows(gray.shape, stroke)
    candidates = []
    h, w = gray.shape
    for start in range(0, len(views), 6):
        batch = views[start : start + 6]
        crops = [
            cv2.cvtColor(gray[y:b, x:r], cv2.COLOR_GRAY2BGR) for x, y, r, b in batch
        ]
        result = model.predict(
            crops,
            imgsz=imgsz,
            conf=conf,
            iou=0.48,
            max_det=400,
            verbose=False,
            augment=False,
        )
        for (x, y, r, b), res in zip(batch, result):
            if res.boxes is None:
                raise ValueError("Expected YOLO detection weights with bounding boxes")
            for left, top, right, bottom, score, kind in res.boxes.data.cpu().numpy():
                if (
                    (x and left <= 2)
                    or (y and top <= 2)
                    or (r < w and right >= r - x - 2)
                    or (b < h and bottom >= b - y - 2)
                ):
                    continue
                candidates.append(
                    (
                        res.names[int(kind)],
                        float(score),
                        [
                            float(x + left),
                            float(y + top),
                            float(x + right),
                            float(y + bottom),
                        ],
                    )
                )
    output = []
    for kind in dict.fromkeys(c[0] for c in candidates):
        same = [c for c in candidates if c[0] == kind]
        xywh = [[a, b, c - a, d - b] for _, _, (a, b, c, d) in same]
        keep = cv2.dnn.NMSBoxes(xywh, [c[1] for c in same], 0.0, 0.42)
        for i in np.asarray(keep, dtype=int).ravel():
            name, score, box = same[i]
            output.append({"kind": name, "bbox": box, "score": score})
    merged = sorted(output, key=lambda r: -r["score"])
    if with_tile_candidates:
        return merged, [
            {"kind": name, "score": score, "bbox": box}
            for name, score, box in candidates
        ]
    return merged
