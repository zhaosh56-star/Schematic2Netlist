import json
import math
from pathlib import Path

import cv2
import numpy as np

from .classes import ROUTING_CLASSES
from .symbols import assign_ids, box_values, catalog, device_from_box, distinct_poses

PORT_MARKERS = {"port", "port-filled", "vdd-port"}
OPPOSITE_TRANSISTOR = {"nmos": "pmos", "pmos": "nmos", "npn": "pnp", "pnp": "npn"}


def _match(img, pose, scale):
    h, w = pose.ink.shape
    size = (round(w * scale / pose.ppu), round(h * scale / pose.ppu))
    if min(size) < 5 or size[0] > img.shape[1] or size[1] > img.shape[0]:
        return None
    template = cv2.resize(pose.ink, size, interpolation=cv2.INTER_AREA)
    scores = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    return scores, size[0] / w, size[1] / h


def estimate_scale(contrast, width, poses):
    shrink = min(1.0, 900 / max(contrast.shape))
    small = (
        cv2.resize(contrast, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        if shrink < 1
        else contrast
    )
    preferred = [
        p for p in poses if p.kind in ("nmos", "pmos", "resistor", "capacitor")
    ]
    anchors = preferred or poses
    estimate = width / 1.6
    scales = {round(estimate * r, 2) for r in (0.65, 0.76, 0.87, 1.0, 1.13, 1.28, 1.45)}
    scales.update(
        s
        for s in (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8)
        if estimate * 0.59 <= s <= estimate * 1.55
    )
    best = (-1.0, estimate)
    for scale in sorted(scales):
        for pose in anchors:
            m = _match(small, pose, scale * shrink)
            if m is not None:
                best = max(best, (float(m[0].max()), scale))
    return best[1]


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    area = max(0.0, right - left) * max(0.0, bottom - top)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return area / max(smaller, 1e-9)


def ground_on_control_pin(ground, transistors, width):
    """Check for a ground glyph made out of an existing gate or base and its lead."""
    contact = ground.pins[0]
    for transistor in transistors:
        if overlap(ground.bbox, transistor.bbox) < 0.85:
            continue
        role = "G" if transistor.kind in {"nmos", "pmos"} else "B"
        for pin in transistor.pins:
            if (
                pin.name == role
                and pin.direction == contact.direction
                and math.dist(pin.xy, contact.xy) <= 1.5 * width
            ):
                return True
    return False


def ground_on_straight_wire(device, contrast, width):
    """A normal ground glyph has gaps between its bars along the terminal axis."""
    pin = device.pins[0]
    axis = np.asarray(pin.direction)
    normal = np.array([-axis[1], axis[0]])
    span = np.dot(np.abs(axis), np.subtract(device.bbox[2:], device.bbox[:2]))
    reach = math.ceil(3 * width)
    offsets = np.arange(-reach, math.ceil(span) + reach + 1)
    band = np.arange(-math.floor(width / 2), math.floor(width / 2) + 1)
    xy = np.rint(
        pin.xy - offsets[:, None, None] * axis + band[None, :, None] * normal
    ).astype(int)
    if (xy < 0).any() or (xy >= contrast.shape[::-1]).any():
        return False
    return bool((contrast[xy[:, :, 1], xy[:, :, 0]] >= 96).all(axis=0).any())


def terminal_stem_ink(pin, contrast, width):
    """Read the inner part of a terminal stem, allowing sub-stroke fitting error."""
    if pin.lead < 3 * width:
        return None
    axis = np.asarray(pin.direction)
    normal = np.array([-axis[1], axis[0]])
    stations = np.arange(0.2, 0.51, 0.1)[:, None] * pin.lead
    centre = np.asarray(pin.xy) - stations * axis
    band = max(1, round(width / 2))
    xy = np.rint(
        centre[:, None, :] + np.arange(-band, band + 1)[None, :, None] * normal
    ).astype(int)
    if (xy < 0).any() or (xy >= contrast.shape[::-1]).any():
        return None
    return contrast[xy[:, :, 1], xy[:, :, 0]].max(axis=1)


def capacitor_plates_and_stems(device, contrast, width):
    """Verify two parallel plates, their dielectric gap and both terminal stems."""
    first, second = device.pins
    endpoints = np.asarray([first.xy, second.xy])
    span = np.linalg.norm(endpoints[1] - endpoints[0])
    if span < 9 * width:
        return False
    center = endpoints.mean(axis=0)
    axis = (endpoints[1] - endpoints[0]) / span
    normal = np.array([-axis[1], axis[0]])
    extent = 0.43 * span * np.abs(axis) + 0.16 * span * np.abs(normal) + 1
    if (center - extent < 0).any() or (center + extent >= contrast.shape[::-1]).any():
        return False

    def sample(along, across):
        points = (
            center
            + np.asarray(along)[:, None, None] * axis
            + np.asarray(across)[None, :, None] * normal
        )
        xy = np.rint(points).astype(int)
        return contrast[xy[:, :, 1], xy[:, :, 0]]

    # Four slices above and below the terminal axis must see the same two plates.
    positions = np.arange(-round(0.21 * span), round(0.21 * span) + 1)
    plate = (
        sample(positions, span * np.array([-0.12, -0.075, 0.075, 0.12])) >= 72
    ).all(axis=1)
    black = positions[plate]
    bars = np.split(black, np.flatnonzero(np.diff(black) > 1) + 1)
    if len(bars) != 2 or min(map(len, bars)) < 1:
        return False
    left, right = bars
    if (
        left[-1] >= 0
        or right[0] <= 0
        or max(map(len, bars)) > 0.12 * span
        or abs(left.mean() + right.mean()) > 0.05 * span
        or min(-left.mean(), right.mean()) < 0.035 * span
    ):
        return False
    if sample([0], [-0.05 * span, 0, 0.05 * span]).max() >= 48:
        return False
    stems = sample(
        span * np.array([-0.40, -0.31, -0.22, 0.22, 0.31, 0.40]),
        [-0.5 * width, 0, 0.5 * width],
    )
    return bool((stems.max(axis=1) >= 72).all())


def coil_has_continuous_stroke(device, contrast, width):
    """Both inductor styles carry one continuous ink path between the two lead interiors."""
    left, top, right, bottom = device.bbox
    pad = math.ceil(2 * width)
    x, y = math.floor(left) - pad, math.floor(top) - pad
    r, b = math.ceil(right) + pad + 1, math.ceil(bottom) + pad + 1
    if (
        x < 0
        or y < 0
        or r > contrast.shape[1]
        or b > contrast.shape[0]
        or max(r - x, b - y) < 9 * width
    ):
        return True
    region = contrast[y:b, x:r]
    foreground = (region >= max(32, 0.25 * region.max())).astype(np.uint8)
    _, labels = cv2.connectedComponents(foreground, connectivity=8)
    radius = math.ceil(1.25 * width)
    regions = []
    for pin in device.pins:
        tip = np.asarray(pin.xy) - 0.30 * pin.lead * np.asarray(pin.direction) - [x, y]
        px, py = np.rint(tip).astype(int)
        window = labels[
            max(0, py - radius) : py + radius + 1, max(0, px - radius) : px + radius + 1
        ]
        regions.append(set(np.unique(window)) - {0})
    return len(regions) == 2 and bool(regions[0] & regions[1])


def fitted_collision(candidate, stronger, width, contrast=None):
    """Refined terminal positions distinguish duplicate fits from touching parts."""
    same_kind = candidate.kind == stronger.kind
    plates_on_ground = candidate.kind == "capacitor" and stronger.kind == "ground"
    if (
        not (same_kind or plates_on_ground)
        or overlap(candidate.bbox, stronger.bbox) < 0.85
    ):
        return False
    if plates_on_ground:
        pin = stronger.pins[0]
        for near, far in (candidate.pins, candidate.pins[::-1]):
            if (
                near.direction == pin.direction
                and math.dist(near.xy, pin.xy) <= 2 * width
            ):
                if stronger.score >= candidate.score + 0.07:
                    return True
                samples = (
                    terminal_stem_ink(far, contrast, width)
                    if contrast is not None
                    else None
                )
                return samples is not None and samples.max() < 48
        return False
    if contrast is not None and candidate.kind in OPPOSITE_TRANSISTOR:
        roles = {"D", "S"} if candidate.kind in {"nmos", "pmos"} else {"C", "E"}
        weak = [
            terminal_stem_ink(p, contrast, width)
            for p in candidate.pins
            if p.name in roles
        ]
        if len(weak) == 2 and all(s is not None and s.max() < 48 for s in weak):
            # Two mirrored boxes can describe the same body. At both proposed
            # terminal locations one pose contains strokes and the other is blank.
            strong = [
                terminal_stem_ink(p, contrast, width)
                for p in stronger.pins
                if p.name in roles
            ]
            if len(strong) == 2 and all(
                s is not None and s.min() >= 72 for s in strong
            ):
                return True
    if len(candidate.pins) != len(stronger.pins):
        return False
    terminals = {p.name: p for p in stronger.pins}
    return all(
        p.name in terminals
        and terminals[p.name].direction == p.direction
        and math.dist(p.xy, terminals[p.name].xy) <= 1.25 * width
        for p in candidate.pins
    )


def template_detect(contrast, width, scale=None, threshold=0.80, kinds=None):
    bank = catalog()
    if kinds and set(kinds) - bank.keys():
        raise ValueError(
            f"Unknown template classes: {sorted(set(kinds) - bank.keys())}"
        )
    poses = [p for k in (kinds or bank) for p in distinct_poses(bank[k])]
    scale = scale or estimate_scale(contrast, width, poses)
    # The canvas uses a common zoom. A few neighbouring sizes absorb rounding.
    # Padding also permits symbols whose ink reaches the PNG boundary.
    pad = max(4, round(scale * 5))
    padded = cv2.copyMakeBorder(
        contrast, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
    )
    hits = []
    for p in poses:
        small_marker = p.kind in PORT_MARKERS
        cutoff = max(threshold, 0.90) if small_marker else threshold
        for factor in (0.96, 1.0, 1.04):
            match = _match(padded, p, scale * factor)
            if match is None:
                continue
            scores, fx, fy = match
            maxima = cv2.dilate(scores, np.ones((5, 5), np.uint8))
            rows, cols = np.where((scores >= cutoff) & (scores == maxima))
            for y, x in zip(rows, cols):
                dev = p.place("", x - pad, y - pad, fx, fy, float(scores[y, x]))
                hits.append(dev)
    result = []
    # The T shape of a supply marker can also match a transistor plus its
    # gate wire. Give the complete multi-pin symbol first use of its pixels.
    for d in sorted(hits, key=lambda d: (d.kind in PORT_MARKERS, -d.score)):
        if not any(overlap(d.bbox, accepted.bbox) > 0.48 for accepted in result):
            result.append(d)
    return result, scale


def detect(
    gray,
    contrast,
    width,
    detections=None,
    weights=None,
    scale=None,
    threshold=0.80,
    kinds=None,
    yolo_conf=None,
    allow_multiplicity=True,
):
    h, w = gray.shape
    ignores = []
    records = None
    trained_profile = None
    body = False
    extra_ports = []
    capacitor_review = None
    review_candidates = []
    supply_review = None
    supply_candidates = []
    if detections:
        doc = json.loads(Path(detections).read_text("utf-8-sig"))
        if doc.get("image_size") != [w, h]:
            raise ValueError(f"Detection image_size must match the PNG: {[w, h]}")
        records = doc["detections"]
        ignores = [box_values(b) for b in doc.get("ignore_boxes", [])]
        info = {"backend": "detections-json"}
        body = doc.get("box_style") == "canvas-body-v1"
        capacitor_review = doc.get("capacitor_review")
        review_candidates = doc.get("review_candidates", [])
        supply_review = doc.get("supply_review")
        supply_candidates = doc.get("supply_candidates", [])
        if body and scale is None:
            from .yolo import page_scale

            scale = page_scale(records, body=True)
    elif weights:
        if not Path(weights).is_file():
            raise ValueError(f"Missing local weights file: {weights}")
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ValueError(
                "The optional weights backend requires ultralytics and PyTorch."
            ) from e
        info = {"backend": "yolo", "weights": Path(weights).name}
        profile_path = Path(weights).with_suffix(".inference.json")
        if profile_path.is_file():
            trained_profile = json.loads(profile_path.read_text("utf8"))
            body = trained_profile.get("box_style") == "canvas-body-v1"
        port_review = (
            (trained_profile or {}).get("port_review") if yolo_conf is None else None
        )
        if yolo_conf is None:
            capacitor_review = (trained_profile or {}).get("capacitor_review")
            supply_review = (trained_profile or {}).get("supply_review")
            yolo_conf = (trained_profile or {}).get("confidence", 0.25)
        info["confidence"] = yolo_conf
        if trained_profile and trained_profile.get("tiled"):
            from .yolo import (
                confirm_ports,
                page_scale,
                predict,
                suppress_symbol_conflicts,
            )

            floor = (
                min(yolo_conf, port_review["proposal_floor"])
                if port_review
                else yolo_conf
            )
            if capacitor_review:
                floor = min(floor, capacitor_review["proposal_floor"])
            if supply_review:
                floor = min(floor, supply_review["proposal_floor"])
            raw = predict(gray, width, weights, floor, trained_profile["imgsz"])
            conflict_iou = trained_profile.get("symbol_conflict_iou")
            if conflict_iou is not None:
                raw = suppress_symbol_conflicts(raw, conflict_iou)
                info["symbol_conflict_iou"] = conflict_iou
            records = [rec for rec in raw if rec["score"] >= yolo_conf]
            if capacitor_review:
                review_candidates = [
                    rec
                    for rec in raw
                    if rec["kind"] == "capacitor"
                    and capacitor_review["proposal_floor"] <= rec["score"] < yolo_conf
                ]
            scale = page_scale(records, body=body)
            if supply_review:
                supply_candidates = [
                    rec
                    for rec in raw
                    if rec["kind"] == "vdd-port"
                    and supply_review["proposal_floor"] <= rec["score"] < yolo_conf
                ]
            if port_review:
                extra_ports = confirm_ports(
                    raw, yolo_conf, contrast, scale, port_review["min_correlation"]
                )
                info["pixel_confirmed_ports"] = len(extra_ports)
            info.update(
                tiled=True,
                imgsz=trained_profile["imgsz"],
                pixels_per_drawing_unit=scale,
            )
        else:
            result = YOLO(str(weights)).predict(
                cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), conf=yolo_conf, verbose=False
            )[0]
            if result.boxes is None:
                raise ValueError(
                    "Provide YOLO detection weights with axis-aligned boxes."
                )
            records = [
                {
                    "kind": result.names[int(box.cls.item())],
                    "bbox": box.xyxy[0].tolist(),
                    "score": float(box.conf.item()),
                }
                for box in result.boxes
            ]
    else:
        devices, scale = template_detect(contrast, width, scale, threshold, kinds)
        info = {"backend": "templates", "pixels_per_drawing_unit": scale}
    if records is not None:
        if body:
            info.update(box_style="canvas-body-v1", pixels_per_drawing_unit=scale)
        proposals = [(record, False) for record in records]
        if body and scale and capacitor_review:
            proposals.extend(
                (record, True)
                for record in review_candidates
                if record["kind"] == "capacitor"
                and record["score"] >= capacitor_review["proposal_floor"]
            )
        devices, marks = list(extra_ports), []
        learned = []
        for record, needs_pixel_confirmation in proposals:
            kind = str(record["kind"]).strip().lower().replace("-", "_")
            if kind in ROUTING_CLASSES:
                mark = {
                    "kind": kind,
                    "bbox": list(box_values(record["bbox"])),
                    "used": False,
                }
                if "score" in record:
                    score = float(record["score"])
                    if not np.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError(f"Invalid routing detection score: {score}")
                    mark["score"] = score
                marks.append(mark)
            elif body or (trained_profile and trained_profile.get("tiled")):
                from .yolo import _fit_device, opposite_arrow_visible, source_has_lead

                device, similarity = _fit_device(record, contrast, scale, body=body)
                if needs_pixel_confirmation:
                    correlation_pass = similarity >= capacitor_review["min_correlation"]
                    geometry_floor = capacitor_review.get("geometry_correlation")
                    if not correlation_pass and not (
                        geometry_floor is not None
                        and similarity >= geometry_floor
                        and capacitor_plates_and_stems(device, contrast, width)
                    ):
                        continue
                    info.setdefault("pixel_confirmed_capacitors", []).append(
                        {
                            "bbox": record["bbox"],
                            "score": record["score"],
                            "template_correlation": similarity,
                            "confirmed_by": "template"
                            if correlation_pass
                            else "two plates and stems",
                        }
                    )
                learned_box = (
                    body
                    and scale
                    and record.get("score") is not None
                    and "pins" not in record
                    and "rotation" not in record
                )
                if (
                    learned_box
                    and record["kind"] in OPPOSITE_TRANSISTOR
                    and similarity < 0.91
                ):
                    opposite = OPPOSITE_TRANSISTOR[record["kind"]]
                    alternative, match = _fit_device(
                        {**record, "kind": opposite}, contrast, scale, body=True
                    )
                    bipolar = record["kind"] in {"npn", "pnp"}
                    minimum, margin = (0.80, 0.04) if bipolar else (0.75, 0.012)
                    arrow_support = (
                        not bipolar
                        and similarity > 0
                        and 0.60 <= match < minimum
                        and match > similarity + margin
                        and opposite_arrow_visible(device, alternative, contrast, width)
                    )
                    if match > similarity + margin and (
                        match >= minimum or arrow_support
                    ):
                        info.setdefault("reclassified_symbols", []).append(
                            {
                                "from": record["kind"],
                                "to": opposite,
                                "bbox": list(box_values(record["bbox"])),
                                "template_correlation": [similarity, match],
                                "basis": "arrow pixels"
                                if arrow_support
                                else "full template",
                            }
                        )
                        device, similarity = alternative, match
                passive_mismatch = (
                    record["kind"] in {"capacitor", "resistor"}
                    and similarity < 0.58
                    and (record.get("score") or 0) < 0.95
                )
                ring_only = (
                    learned_box
                    and record["kind"] in {"current-source", "voltage-source"}
                    and similarity < 0.82
                    and not source_has_lead(contrast, record["bbox"])
                )
                missing_ground_bars = record["kind"] == "ground" and (
                    similarity < 0.53
                    or (
                        similarity < 0.68
                        and ground_on_straight_wire(device, contrast, width)
                    )
                )
                broken_coil = (
                    learned_box
                    and record["kind"] == "inductor"
                    and similarity < 0.80
                    and not coil_has_continuous_stroke(device, contrast, width)
                )
                if learned_box and (
                    passive_mismatch or ring_only or missing_ground_bars or broken_coil
                ):
                    # Parallel bars on a MOS or a nearby label can trigger a
                    # passive box. Check both plates/leads or the resistor body.
                    info.setdefault("rejected_symbols", []).append(
                        {
                            "kind": record["kind"],
                            "bbox": list(box_values(record["bbox"])),
                            "score": record["score"],
                            "template_correlation": similarity,
                            "reason": (
                                "isolated circular annotation"
                                if ring_only
                                else "no continuous inductor stroke"
                                if broken_coil
                                else "ground bars absent"
                                if missing_ground_bars
                                else "passive template mismatch"
                            ),
                        }
                    )
                    continue
                if learned_box:
                    learned.append((device, record["bbox"], similarity))
                devices.append(device)
            else:
                devices.append(device_from_box(record, contrast))
        if learned:
            from .yolo import capacitor_explained_by_gate

            transistors = [
                d for d in devices if d.kind in {"nmos", "pmos", "npn", "pnp"}
            ]
            rejected = set()
            accepted = []
            transistor_boxes = []
            fitted_mos = []
            for symbol, box, similarity in sorted(
                learned, key=lambda item: -item[0].score
            ):
                left, top, right, bottom = box
                if symbol.kind == "ground" and ground_on_control_pin(
                    symbol, transistors, width
                ):
                    reason = "ground duplicates a transistor control lead"
                elif symbol.kind == "capacitor" and any(
                    capacitor_explained_by_gate(symbol, mos, contrast, width)
                    for mos in fitted_mos
                ):
                    reason = "both plates belong to a fitted MOS on a solid gate wire"
                elif (
                    symbol.kind in OPPOSITE_TRANSISTOR
                    and similarity == 0
                    and any(
                        x - width <= left
                        and y - width <= top
                        and r + width >= right
                        and b + width >= bottom
                        for x, y, r, b in transistor_boxes
                    )
                ):
                    # A MOS arrow or a single half of a BJT can trigger a second
                    # transistor proposal. Its entire box must be accounted for
                    # by a stronger, successfully fitted transistor body.
                    reason = "unmatched part of a stronger transistor body"
                elif any(
                    fitted_collision(symbol, other, width, contrast)
                    for other in accepted
                ):
                    reason = "overlapping fits share the same terminal positions"
                else:
                    accepted.append(symbol)
                    if symbol.kind in OPPOSITE_TRANSISTOR and similarity >= 0.60:
                        transistor_boxes.append(box)
                        if symbol.kind in {"nmos", "pmos"}:
                            fitted_mos.append(symbol)
                    continue
                rejected.add(id(symbol))
                info.setdefault("rejected_symbols", []).append(
                    {
                        "kind": symbol.kind,
                        "bbox": symbol.bbox,
                        "score": symbol.score,
                        "reason": reason,
                    }
                )
            devices = [d for d in devices if id(d) not in rejected]
            if allow_multiplicity:
                from .multiplicity import repeated_strokes

                for symbol, box, similarity in learned:
                    if (
                        id(symbol) in rejected
                        or symbol.kind not in {"nmos", "pmos", "resistor"}
                        or similarity < 0.65
                    ):
                        continue
                    symbol.multiplicity, confidence = repeated_strokes(gray, box)
                    if symbol.multiplicity > 1:
                        info.setdefault("coincident_symbols", []).append(
                            {
                                "kind": symbol.kind,
                                "bbox": box,
                                "count": symbol.multiplicity,
                                "probability": confidence,
                            }
                        )
        if body and scale and supply_review and supply_candidates:
            from .wires import visible_shadowed_supply
            from .yolo import _fit_device

            _, ink = cv2.threshold(
                contrast, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
            )
            pins = [d.pins[0].xy for d in devices if d.kind == "vdd-port"]
            for record in sorted(supply_candidates, key=lambda r: -r["score"]):
                supply, similarity = _fit_device(record, contrast, scale, body=True)
                xy = supply.pins[0].xy
                if (
                    similarity >= supply_review["min_correlation"]
                    and all(math.dist(xy, p) > 1.5 * width for p in pins)
                    and visible_shadowed_supply(ink, supply, width)
                ):
                    pins.append(xy)
                    devices.append(supply)
                    info.setdefault("pixel_confirmed_supplies", []).append(
                        {
                            "bbox": record["bbox"],
                            "score": record["score"],
                            "template_correlation": similarity,
                            "confirmed_by": "thick bar across two through-wires and one-sided stem",
                        }
                    )
        info["routing_detections"] = marks
    assign_ids(devices)
    return devices, ignores, info
