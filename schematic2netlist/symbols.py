"""Detector boundary and the eight orthogonal poses of each symbol."""

import json
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Pin:
    name: str
    xy: tuple[float, float]
    direction: tuple[float, float]
    lead: float = 0.0


@dataclass
class Device:
    id: str
    kind: str
    bbox: tuple[float, float, float, float]
    pins: list[Pin]
    hull: np.ndarray
    rotation: int | None = None
    mirror_x: bool | None = None
    score: float | None = None
    ambiguous_ds: bool = False
    multiplicity: int = 1


@dataclass
class Pose:
    kind: str
    rotation: int
    mirror_x: bool
    ppu: float
    ink: np.ndarray
    pins: list[Pin]
    hull: np.ndarray
    ink_box: tuple[int, int, int, int]
    reversed_ds_pose: tuple[int, bool] | None = None
    body_box: tuple[int, int, int, int] | None = None

    def detection_box(self, body):
        return self.body_box if body and self.body_box else self.ink_box

    def place(self, ident, x, y, fx, fy, score=None):
        def point(p):
            return ((p[0] + 0.5) * fx + x - 0.5, (p[1] + 0.5) * fy + y - 0.5)

        left, top, width, height = self.ink_box
        box = (
            x + left * fx,
            y + top * fy,
            x + (left + width) * fx,
            y + (top + height) * fy,
        )
        hull = (self.hull + 0.5) * [fx, fy] + [x - 0.5, y - 0.5]
        pins = [
            Pin(
                p.name,
                point(p.xy),
                p.direction,
                p.lead * np.hypot(p.direction[0] * fx, p.direction[1] * fy),
            )
            for p in self.pins
        ]
        return Device(
            ident,
            self.kind,
            box,
            pins,
            hull,
            self.rotation,
            self.mirror_x,
            score,
            self.reversed_ds_pose is not None,
        )


def mark_mos_symmetry(variants):
    """Find equally drawn poses that exchange only the drain and source."""
    for first, second in combinations(variants, 2):
        if first.ink.shape != second.ink.shape:
            continue
        # Reflection can change antialias rounding by one gray level.
        if cv2.norm(first.ink, second.ink, cv2.NORM_INF) > 1:
            continue
        points = {pin.name: pin.xy for pin in first.pins}
        points["D"], points["S"] = points["S"], points["D"]
        if points == {pin.name: pin.xy for pin in second.pins}:
            first.reversed_ds_pose = (second.rotation, second.mirror_x)
            second.reversed_ds_pose = (first.rotation, first.mirror_x)


def turned_opamp_minus(ink):
    """Rotate the isolated minus independently of the amplifier outline and leads."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((ink != 0).astype(np.uint8))
    for x, y, w, h, _ in stats[1:]:
        if max(h, w) <= 2 * min(h, w):
            continue
        # The plus is square, and the triangle and terminals form a single component.
        alternate = ink.copy()
        glyph = ink[y : y + h, x : x + w]
        alternate[y : y + h, x : x + w] = 0
        left = x + (w - h) // 2
        top = y + (h - w) // 2
        target = alternate[top : top + w, left : left + h]
        np.maximum(target, np.rot90(glyph), out=target)
        return alternate
    return None


@lru_cache(maxsize=1)
def catalog():
    root = Path(__file__).with_name("assets")
    poses = {}
    for entry in json.loads((root / "catalog.json").read_text("utf-8")):
        image = cv2.imdecode(np.fromfile(root / entry["asset"], np.uint8), 0)
        h, w = image.shape
        variants = []
        for turns in range(4):
            for mirrored in (False, True):
                ink = np.rot90(image, -turns)
                if mirrored:
                    ink = np.fliplr(ink)
                ink = np.ascontiguousarray(ink)
                pins = []
                for name, (x, y, dx, dy) in entry["pins"].items():
                    x = x * entry["ppu"] + entry["origin"][0]
                    y = y * entry["ppu"] + entry["origin"][1]
                    hh, ww = h, w
                    for _ in range(turns):
                        x, y, dx, dy = hh - 1 - y, x, -dy, dx
                        hh, ww = ww, hh
                    if mirrored:
                        x, dx = ww - 1 - x, -dx
                    # Keep the straight part of a terminal when excising the
                    # device. Some Canvas drawings overlap two terminal leads.
                    normal = np.array([-dy, dx])
                    half = max(2, round(entry["ppu"] * 0.8))
                    offsets = np.arange(-3 * half, 3 * half + 1)[:, None] * normal
                    length = 0
                    for step in range(1, round(22 * entry["ppu"])):
                        center = np.array([x - step * dx, y - step * dy])
                        sample = np.rint(center + offsets).astype(int)
                        sample[:, 0] = sample[:, 0].clip(0, ink.shape[1] - 1)
                        sample[:, 1] = sample[:, 1].clip(0, ink.shape[0] - 1)
                        line = ink[sample[:, 1], sample[:, 0]] > 85
                        if not line[3 * half] or np.count_nonzero(line) > 2 * half + 3:
                            break
                        length = step
                    pins.append(Pin(name, (x, y), (dx, dy), max(0, length - 2 * half)))
                fg = (ink >= 90).astype(np.uint8)
                hull = cv2.convexHull(cv2.findNonZero(fg)).reshape(-1, 2)
                pose = Pose(
                    entry["kind"],
                    turns * 90,
                    mirrored,
                    entry["ppu"],
                    ink,
                    pins,
                    hull,
                    cv2.boundingRect(fg),
                )
                if "body_box" in entry:
                    left, top, width, height = entry["body_box"]
                    hh, ww = h, w
                    for _ in range(turns):
                        left, top, width, height = (
                            hh - top - height,
                            left,
                            height,
                            width,
                        )
                        hh, ww = ww, hh
                    if mirrored:
                        left = ww - left - width
                    pose.body_box = (left, top, width, height)
                variants.append(pose)
        if entry["kind"] in ("nmos", "pmos"):
            mark_mos_symmetry(variants)
        if entry["kind"] == "opamp":
            alternatives = []
            for pose in variants:
                glyph = turned_opamp_minus(pose.ink)
                if glyph is not None:
                    alternatives.append(replace(pose, ink=glyph))
            variants.extend(alternatives)
        poses.setdefault(entry["kind"], []).extend(variants)
    return poses


def distinct_poses(poses):
    seen = set()
    for p in poses:
        key = (p.ink.shape, p.ink.tobytes())
        if key not in seen:
            seen.add(key)
            yield p


def box_values(raw):
    b = np.asarray(raw, dtype=float)
    if b.shape != (4,) or not np.isfinite(b).all() or b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError(f"Invalid bbox, expected [left, top, right, bottom]: {raw}")
    return tuple(b.tolist())


def matching_poses(kind, record, body=False):
    poses = catalog().get(kind, [])
    if body and kind == "inductor":
        poses = poses + catalog().get("inductor-compact", [])
    if "rotation" in record:
        poses = [p for p in poses if p.rotation == record["rotation"]]
    if "mirror_x" in record:
        poses = [p for p in poses if p.mirror_x == record["mirror_x"]]
    if "pin_count" in record:
        poses = [p for p in poses if len(p.pins) == record["pin_count"]]
    return poses


def device_from_box(record, contrast, *, body=False):
    raw_kind = record["kind"]
    if not isinstance(raw_kind, str) or not raw_kind.strip():
        raise ValueError("A detection needs a component class name")
    kind = raw_kind.strip().lower().replace("_", "-")
    box = box_values(record["bbox"])
    x0, y0, x1, y1 = box
    ident = record.get("id", "")
    score = record.get("score")
    if "pins" in record:
        pins = []
        for name, p in record["pins"].items():
            xy = np.asarray(p["xy"], dtype=float)
            direction = np.asarray(p["direction"], dtype=float)
            if (
                xy.shape != (2,)
                or direction.shape != (2,)
                or not np.isfinite([*xy, *direction]).all()
                or np.linalg.norm(direction) == 0
            ):
                raise ValueError(
                    f"{ident}.{name}: expected finite xy and nonzero direction"
                )
            lead = float(p.get("lead", 0))
            if not np.isfinite(lead) or lead < 0:
                raise ValueError(f"{ident}.{name}: invalid lead length")
            pins.append(
                Pin(name, tuple(xy), tuple(direction / np.linalg.norm(direction)), lead)
            )
        if not pins:
            raise ValueError(f"{ident}: empty pin list")
        hull = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        dev = Device(
            ident,
            kind,
            box,
            pins,
            hull,
            record.get("rotation"),
            record.get("mirror_x"),
            score,
        )
    else:
        poses = matching_poses(kind, record, body)
        if not poses:
            raise ValueError(
                f"{kind}: no matching template, supply named pin coordinates"
            )
        candidates = []
        for p in distinct_poses(poses):
            left, top, w, h = p.detection_box(body)
            fx, fy = (x1 - x0) / w, (y1 - y0) / h
            # Compare in canonical coordinates; box noise cannot cause huge allocations.
            matrix = np.float32(
                [
                    [fx, 0, x0 - left * fx + (fx - 1) / 2],
                    [0, fy, y0 - top * fy + (fy - 1) / 2],
                ]
            )
            patch = cv2.warpAffine(
                contrast,
                matrix,
                p.ink.shape[::-1],
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            similarity = float(
                cv2.matchTemplate(patch, p.ink, cv2.TM_CCOEFF_NORMED)[0, 0]
            )
            similarity -= 0.15 * abs(np.log(fx / fy))
            candidates.append((similarity, p, fx, fy, left, top))
        _, p, fx, fy, left, top = max(candidates, key=lambda row: row[0])
        dev = p.place(ident, x0 - left * fx, y0 - top * fy, fx, fy, score)
        dev.kind = kind
        if dev.ambiguous_ds:
            dev.ambiguous_ds = any(
                (q.rotation, q.mirror_x) == p.reversed_ds_pose for q in poses
            )
    return dev


def assign_ids(devices):
    used = set()
    for d in devices:
        if not isinstance(d.id, str) or (
            d.id and not re.fullmatch(r"[a-zA-Z0-9_.-]+", d.id)
        ):
            raise ValueError(f"Invalid component id: {d.id!r}")
        if d.id and d.id.upper() in used:
            raise ValueError(f"Duplicate component id: {d.id}")
        if d.id:
            used.add(d.id.upper())
    prefixes = {
        "nmos": "M",
        "pmos": "M",
        "npn": "Q",
        "pnp": "Q",
        "resistor": "R",
        "capacitor": "C",
        "diode": "D",
        "inductor": "L",
        "ground": "GND",
        "port": "P",
        "opamp": "U",
        "voltage-source": "V",
        "current-source": "I",
        "vdd-port": "PWR",
        "port-filled": "P",
        "inductor-compact": "L",
    }
    counts = {}
    for d in sorted(devices, key=lambda d: (d.bbox[1], d.bbox[0], d.kind)):
        if d.id:
            continue
        prefix = prefixes.get(d.kind, "U")
        n = counts.get(prefix, 0) + 1
        while f"{prefix}{n}" in used:
            n += 1
        counts[prefix] = n
        d.id = f"{prefix}{n}"
        used.add(d.id.upper())
