"""Read printed power names from PNG strokes and attach them to physical conductors."""

import re
from collections import defaultdict
from functools import cache, lru_cache
from pathlib import Path

import cv2
import numpy as np

SUPPLY_MARKERS = {"ground", "vdd-port"}
POWER_NAMES = ("VSS", "GND", "VDD", "VCC", "VEE")
BIAS_NAMES = ("VBB", "VBIAS", "VREF", "VT")
WORD_CLASSES = POWER_NAMES + ("VOC", "VOD")
SUFFIX_CLASSES = tuple("0123456789OIlBSZA")
NETLIST_PROFILES = ("sky130", "abstract")
DEFAULT_NETLIST_PROFILE = "sky130"
MOS_BULK_SUPPLY = {"nmos": "VSS", "pmos": "VDD"}


def features(mask):
    scaled = cv2.resize(mask, (48, 28), interpolation=cv2.INTER_AREA).astype(np.float32)
    blurred = cv2.GaussianBlur(scaled, (5, 5), 0.85).ravel()
    return blurred / max(1.0, float(np.linalg.norm(blurred)))


@lru_cache(maxsize=3)
def word_templates(classes):
    with np.load(Path(__file__).with_name("assets") / "supply-text.npz") as data:
        keep = np.isin(data["names"], classes)
        names = data["names"][keep]
        matrix = np.stack([features(mask) for mask in data["masks"][keep]])
        return matrix, data["aspects"][keep], [names == name for name in classes]


def class_scores(vectors, ratios, classes):
    bank, aspects, groups = word_templates(classes)
    scores = cv2.gemm(np.stack(vectors), bank, 1, None, 0, flags=cv2.GEMM_2_T)
    scores -= 0.20 * np.abs(np.log(np.asarray(ratios)[:, None] / aspects))
    return np.stack([scores[:, g].max(axis=1) for g in groups], axis=1)


def power_words(contrast, ink, width, *, bias=False):
    """Closed vocabulary OCR for upright plain and subscripted supply labels."""
    names = BIAS_NAMES if bias else POWER_NAMES
    classes = BIAS_NAMES + WORD_CLASSES if bias else WORD_CLASSES
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes = []
    for i, (x, y, w, h, area) in enumerate(stats.tolist()[1:], 1):
        if (
            5 <= h <= max(96, 30 * width)
            and 2 <= w <= 3.4 * h
            and 0.11 * w * h <= area <= 0.94 * w * h
        ):
            boxes.append((x, y, x + w, y + h, i))
    boxes.sort()
    next_to = [[] for _ in boxes]
    preceding = [False for _ in boxes]
    for i, (x, y, r, b, _) in enumerate(boxes):
        h = b - y
        for j in range(i + 1, len(boxes)):
            l, t, _, bb, _ = boxes[j]
            if l - r > max(3, 0.44 * h):
                break
            if (
                l > x
                and -0.22 * h <= l - r
                and 0.40 * h <= bb - t <= 1.35 * h
                and -0.36 * h <= t - y <= 0.94 * h
                and bb >= y + 0.45 * h
            ):
                next_to[i].append(j)
                if l - r <= max(2, 0.18 * h) and abs(t - y) <= 0.32 * h:
                    preceding[j] = True
    candidates, vectors = [], []
    max_letters = max(map(len, names))
    for i in range(len(boxes)):
        if preceding[i]:
            continue
        frontier = [(i,)]
        paths = list(frontier)
        for _ in range(1, max_letters):
            frontier = [(*path, j) for path in frontier for j in next_to[path[-1]]]
            paths.extend(frontier)
        for path in paths:
            group = [boxes[j] for j in path]
            x, y = min(b[0] for b in group), min(b[1] for b in group)
            r, b = max(k[2] for k in group), max(k[3] for k in group)
            if not (0.8 if bias else 1.05) <= (r - x) / (b - y) <= 3.7:
                continue
            ids = [box[4] for box in group]
            crop = np.where(
                np.isin(labels[y:b, x:r], ids), contrast[y:b, x:r], 0
            ).astype(np.uint8)
            vectors.append(features(crop))
            candidates.append((x, y, r, b, path[-1]))
    if not vectors:
        return []
    ratios = [(r - x) / (b - y) for x, y, r, b, _ in candidates]
    by_word = class_scores(vectors, ratios, classes)

    @cache
    def digit(index):
        x, y, r, b, ident = boxes[index]
        crop = np.where(labels[y:b, x:r] == ident, contrast[y:b, x:r], 0)
        scores = class_scores([features(crop)], [(r - x) / (b - y)], SUFFIX_CLASSES)[0]
        top, other = np.argsort(scores)[-2:][::-1]
        char = SUFFIX_CLASSES[top]
        if (
            char.isdigit()
            and scores[top] >= 0.87
            and scores[top] - scores[other] >= 0.04
        ):
            return char
        return None

    found = []
    for (x, y, r, b, last), row in zip(candidates, by_word):
        first, second = np.argsort(row[: len(names)])[-2:][::-1]
        name = names[first]
        if (
            row[first] < 0.95
            or row[first] - row[second] < 0.025
            or row[len(names) :].max() > row[first] + (0.0 if bias else 0.01)
        ):
            continue
        height = b - y
        # Consume the entire suffix. VCC1 and VCC2 must never become bare VCC.
        while following := [
            j for j in next_to[last] if boxes[j][0] - r <= max(2, 0.18 * height)
        ]:
            if len(following) != 1 or name == "GND":
                break
            last = following[0]
            _, t, right, bottom, _ = boxes[last]
            char = digit(last)
            if char is None or abs(bottom - b) > max(2, 0.24 * height):
                break
            name += char
            y, r, b = min(y, t), right, max(b, bottom)
        else:
            found.append((float(row[first]), name, (x, y, r, b)))
    selected = []
    for score, name, (x, y, r, b) in sorted(found, reverse=True):
        if any(
            min(r, rr) > max(x, l) and min(b, bb) > max(y, t)
            for _, _, (l, t, rr, bb) in selected
        ):
            continue
        selected.append((score, name, (x, y, r, b)))
    return selected


def bind_power_words(contrast, ink, width, devices, fragments, roots, terminals):
    words = power_words(contrast, ink, width)
    # A bias label can also name an ordinary signal. Only read it next to a bar.
    bias_words = {}
    bar_ids = {d.id for d in devices if d.kind == "vdd-port" and d.pins}
    for d in devices:
        if d.id not in bar_ids:
            continue
        x, y, r, b = d.bbox
        span = max(r - x, b - y)
        l, t = max(0, int(x - 3 * span)), max(0, int(y - 2 * span))
        region = np.s_[t : int(b + 2 * span), l : int(r + 3 * span)]
        local_ink = ink[region]
        if not local_ink.size:
            continue
        for score, name, (x0, y0, x1, y1) in power_words(
            contrast[region], local_ink, width, bias=True
        ):
            if (
                x0 == 0
                or y0 == 0
                or x1 == local_ink.shape[1]
                or y1 == local_ink.shape[0]
            ):
                continue
            box = (l + x0, t + y0, l + x1, t + y1)
            bias_words[name, box] = max(score, bias_words.get((name, box), 0.0))
    words.extend((score, name, box) for (name, box), score in bias_words.items())
    if not words:
        return []
    reachable = {roots[t] for t in terminals.values()}
    markers = [
        (d, roots[terminals[d.id, d.pins[0].name]])
        for d in devices
        if d.kind in {*SUPPLY_MARKERS, "port", "port-filled"} and d.pins
    ]
    bound = []
    for score, name, box in words:
        x, y, r, b = box
        h = b - y
        margin = int(np.ceil(1.45 * h + width))
        l, t = max(0, x - margin), max(0, y - margin)
        patch = fragments[t : b + margin, l : r + margin]
        ys, xs = np.nonzero(patch)
        distances = {}
        if len(xs):
            xx, yy = xs + l, ys + t
            dx = np.maximum(0, np.maximum(x - xx, xx - r))
            dy = np.maximum(0, np.maximum(y - yy, yy - b))
            ds = np.hypot(dx, dy)
            ids = patch[ys, xs]
            for f in np.unique(ids):
                root = roots.get(int(f))
                if root in reachable:
                    dist = float(ds[ids == f].min())
                    distances[root] = min(dist, distances.get(root, float("inf")))
        attached = {}
        for marker, root in markers:
            ml, mt, mr, mb = marker.bbox
            dist = np.hypot(max(x - mr, ml - r, 0), max(y - mb, mt - b, 0))
            if dist <= 1.15 * h + width:
                # A port's bounding box includes the bar/dot the text annotates.
                dist = max(0.0, dist - 0.14 * h)
                if root not in attached or dist < attached[root][0]:
                    attached[root] = (dist, marker.id)
                distances[root] = min(dist, distances.get(root, float("inf")))
        by_distance = sorted(distances, key=distances.get)
        if not by_distance or distances[by_distance[0]] > margin:
            continue
        root = by_distance[0]
        if len(by_distance) > 1 and distances[by_distance[1]] - distances[root] < max(
            1.0, 0.14 * h
        ):
            continue
        marker = (
            attached[root][1]
            if root in attached and attached[root][0] <= distances[root] + 0.3 * h
            else None
        )
        if name.rstrip("0123456789") in BIAS_NAMES and marker not in bar_ids:
            continue
        bound.append(
            (
                root,
                {
                    "name": name,
                    "bbox": list(box),
                    "score": round(score, 3),
                    "marker": marker,
                },
            )
        )
    # Crops can overlap or contain a word already read in the full image.
    unique = []
    for root, label in sorted(bound, key=lambda item: -item[1]["score"]):
        x, y, r, b = label["bbox"]
        if any(
            max(x, prev["bbox"][0]) < min(r, prev["bbox"][2])
            and max(y, prev["bbox"][1]) < min(b, prev["bbox"][3])
            for _, prev in unique
        ):
            continue
        unique.append((root, label))
    return unique


def bar_over_gate(marker, transistors):
    """A gate plate and its outward lead can resemble a one-terminal power bar."""
    left, top, right, bottom = marker.bbox
    span = max(right - left, bottom - top)
    if not marker.pins or span <= 0:
        return False
    tip = marker.pins[0]
    for device in transistors:
        x, y, r, b = device.bbox
        overlap = max(0, min(r, right) - max(x, left)) * max(
            0, min(b, bottom) - max(y, top)
        )
        if overlap < 0.55 * (right - left) * (bottom - top):
            continue
        gate = next((p for p in device.pins if p.name == "G"), None)
        if gate is None or np.dot(gate.direction, tip.direction) < 0.9:
            continue
        displacement = np.subtract(tip.xy, gate.xy)
        forward = displacement @ gate.direction
        lateral = abs(displacement @ (-gate.direction[1], gate.direction[0]))
        if 0.08 * span < forward < 0.65 * span and lateral < 0.15 * span:
            return True
    return False


def resolve_supplies(
    devices, roots, terminals, labels, *, netlist_profile=DEFAULT_NETLIST_PROFILE
):
    """Apply same-name links, preserving physical shorts and separately named power domains."""
    if netlist_profile not in NETLIST_PROFILES:
        raise ValueError(
            f"Unknown netlist profile {netlist_profile!r}. Choose from {NETLIST_PROFILES}."
        )
    names_by_root = defaultdict(set)
    printed = {label["name"] for _, label in labels}
    tagged = set()
    marker_kind = {d.id: d.kind for d in devices if d.kind in SUPPLY_MARKERS}
    ground_roots = {
        roots[terminals[d.id, p.name]]
        for d in devices
        if d.kind == "ground"
        for p in d.pins
    }
    marked_vss = {root for root, label in labels if label["name"] == "VSS"}
    separate_negative = bool(
        ground_roots and marked_vss and ground_roots.isdisjoint(marked_vss)
    )
    ground_name = "GND" if "GND" in printed or separate_negative else "VSS"
    transistors = [d for d in devices if d.kind in ("nmos", "pmos")]
    warnings = []
    named_conductors = set()
    positives = {n for n in printed if n.rstrip("0123456789") in ("VDD", "VCC")}
    negatives = {n for n in printed if n.rstrip("0123456789") in ("VSS", "VEE")}

    def unlabelled_name(domains, fallback):
        if not domains:
            return fallback
        if len(domains) == 1:
            name = next(iter(domains))
            if name in POWER_NAMES:
                return name
        return None

    top_name = unlabelled_name(positives, "VDD")
    bottom_name = unlabelled_name(negatives, "VEE")
    lower_rails = set(negatives)
    device_roots = {
        roots[terminals[d.id, p.name]]
        for d in devices
        if d.kind not in {*SUPPLY_MARKERS, "port", "port-filled"}
        for p in d.pins
    }
    for root, label in labels:
        names_by_root[root].add(label["name"])
        if label["marker"]:
            tagged.add(label["marker"])
        if marker_kind.get(label["marker"]) != "ground":
            named_conductors.add(root)
    for d in devices:
        if d.kind not in SUPPLY_MARKERS or d.id in tagged:
            continue
        for pin in d.pins:
            root = roots[terminals[d.id, pin.name]]
            if d.kind == "ground":
                names_by_root[root].add(ground_name)
                continue
            if root in named_conductors:
                continue
            if bar_over_gate(d, transistors):
                warnings.append({"code": "power_marker_over_gate", "component": d.id})
                continue
            # Pin direction points out along the stem, away from the cap of the T.
            dx, dy = pin.direction
            if abs(dy) > abs(dx):
                name = top_name if dy > 0 else bottom_name
                if name is not None:
                    names_by_root[root].add(name)
                    # Geometry identifies this visible rail. A separate drawn ground
                    # remains the default for hidden pins without a printed low rail.
                    if dy < 0 and root in device_roots and not ground_roots:
                        lower_rails.add(name)
    # Merge names only when their observed pins/labels share a physical conductor.
    priority = (*POWER_NAMES, *sorted(printed.difference(POWER_NAMES)))
    aliases = {name: name for name in priority}
    for group in names_by_root.values():
        combined = {aliases[name] for name in group}
        chosen = next(n for n in priority if n in combined)
        aliases = {
            n: chosen if value in combined else value for n, value in aliases.items()
        }
    names = {root: aliases[next(iter(group))] for root, group in names_by_root.items()}
    positive = next(iter(positives)) if len(positives) == 1 else "VDD"
    grounded = {names[root] for root in ground_roots}
    ground = next(iter(grounded)) if len(grounded) == 1 else aliases[ground_name]
    # A distinct negative supply can power a block or substrate. The requested
    # hidden NMOS body convention still refers to the drawing's ground.
    rails = {"VDD": aliases[positive], "VSS": ground}
    single_low = aliases[next(iter(lower_rails))] if len(lower_rails) == 1 else ground
    block_low = next(
        (aliases[s] for s in ("VSS", "VEE") if s in lower_rails), single_low
    )
    model_pins = {"opamp": {"VDD": rails["VDD"], "VSS": block_low}}
    if netlist_profile == "sky130":
        model_pins["npn"] = {
            "SUB": aliases["VEE"] if "VEE" in lower_rails else block_low
        }
    if any(len(group) > 1 for group in names_by_root.values()):
        warnings.append({"code": "shorted_supply_markers"})
    return names, rails, model_pins, warnings


def hidden_mos_supplies(profile, rails, names, labels, hidden_kinds, overrides):
    """Resolve model defaults separately from physically observed nets and pins."""
    result = rails.copy()
    warnings = []
    if overrides.keys() - MOS_BULK_SUPPLY.keys():
        raise ValueError("A bulk net override must identify nmos or pmos")
    # Labels on physically shorted conductors must resolve to the same actual net.
    net_by_label = {net.upper(): net for net in names.values()}
    net_by_label.update((label["name"].upper(), names[root]) for root, label in labels)
    override_names = {net.upper(): net for net in rails.values()} | net_by_label
    for kind, conventional in MOS_BULK_SUPPLY.items():
        if kind in overrides:
            label = overrides[kind]
            if not isinstance(label, str) or not re.fullmatch(
                r"[A-Za-z0-9_][A-Za-z0-9_.!+:/-]*", label
            ):
                raise ValueError(
                    f"Invalid SPICE net name for the hidden {kind} bulk: {label!r}"
                )
            result[conventional] = override_names.setdefault(label.upper(), label)
            continue
        if profile != "abstract" or kind not in hidden_kinds:
            continue
        if kind == "nmos":
            pattern = r"(?:[AD]?VSS|[AD]?GND)(?:[AD]|[0-9]+)?!?|0"
        else:
            pattern = r"[AD]?V(?:DD|CC)(?:[AD]|[0-9]+)?!?|V\+"
        defaults = {
            net for label, net in net_by_label.items() if re.fullmatch(pattern, label)
        }
        candidates = defaults.copy()
        if kind == "nmos":
            # A negative supply can be below the substrate reference. A printed
            # VEE alone does not establish an electrical connection to ground.
            candidates.update(
                net
                for label, net in net_by_label.items()
                if re.fullmatch(r"[AD]?VEE(?:[AD]|[0-9]+)?!?|V-", label)
            )
        if conventional in net_by_label:
            result[conventional] = net_by_label[conventional]
        elif len(defaults) == 1:
            result[conventional] = next(iter(defaults))
        if candidates and (
            len(candidates) > 1 or result[conventional] not in candidates
        ):
            warnings.append(
                {
                    "code": "ambiguous_hidden_bulk_supply",
                    "kind": kind,
                    "selected": result[conventional],
                    "candidate_nets": sorted(candidates),
                }
            )
        elif not candidates and result[conventional] not in names.values():
            warnings.append(
                {
                    "code": "unobserved_hidden_bulk_supply",
                    "kind": kind,
                    "selected": result[conventional],
                }
            )
    return result, warnings
