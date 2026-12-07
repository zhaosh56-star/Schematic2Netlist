"""Trace skeleton fragments, then decide conductance separately at each crossing."""

import math
from collections import defaultdict
from itertools import combinations

import cv2
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

ARM_PAIRS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def solid_line(ink, start, end):
    """Check the observed centreline, including both endpoints."""
    length = math.ceil(np.linalg.norm(end - start))
    xy = np.rint(np.linspace(start, end, length + 1)).astype(int)
    height, width = ink.shape
    if (xy.min(axis=0) < 0).any() or (xy.max(axis=0) >= [width, height]).any():
        return False
    return bool(ink[xy[:, 1], xy[:, 0]].all())


def wire_candidates(clean, devices, width, marks):
    """Find observed strokes touching device boxes or within tracing distance of a pin.

    The expanded mask selects a search area only. A detached segment between
    two white-gap crossings can be needed later as evidence or as a conductor.
    Only original foreground pixels are returned; whitespace never creates an edge.
    """
    clearance = max(4, 4 * width) + 1  # Half the maximum unmarked crossing gap.
    distance = cv2.distanceTransform(255 - clean, cv2.DIST_L2, 5)
    nearby = (distance <= clearance).astype(np.uint8)
    for mark in marks:
        if mark["kind"] == "crossover":
            x, y, r, b = mark["bbox"]
            cv2.rectangle(
                nearby,
                (math.floor(x), math.floor(y)),
                (math.ceil(r), math.ceil(b)),
                1,
                -1,
            )
    count, regions = cv2.connectedComponents(nearby, connectivity=8)
    selected = np.zeros(count, np.uint8)
    h, w = clean.shape
    for device in devices:
        x, y, r, b = device.bbox
        x0, x1 = np.clip([math.floor(x), math.ceil(r)], 0, w)
        y0, y1 = np.clip([math.floor(y), math.ceil(b)], 0, h)
        area = np.s_[y0:y1, x0:x1]
        selected[regions[area][clean[area] != 0]] = 255
        for pin in device.pins:
            x, y = np.rint(pin.xy).astype(int)
            px, py = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
            if math.dist((px, py), pin.xy) <= max(2, 0.85 * width):
                selected[regions[py, px]] = 255
    selected[0] = 0
    return clean & selected[regions]


def preserve_tangent_routes(mask, ink, left, top, width):
    """Retain a visible route that clips only a corner of the amplifier hull."""
    support = max(5, math.ceil(2.5 * width))
    for region, raster, x0, y0 in ((mask, ink, left, top), (mask.T, ink.T, top, left)):
        for row in range(region.shape[0]):
            pixels = np.flatnonzero(region[row])
            if not len(pixels) or pixels[-1] - pixels[0] + 1 > 5 * width:
                continue
            first, last = x0 + pixels[0], x0 + pixels[-1]
            if first < support or last + support >= raster.shape[1]:
                continue
            if raster[y0 + row, first - support : last + support + 1].all():
                region[row, pixels] = 0


def preserve_terminal_bend(mask, ink, origin, pin, width):
    """Preserve a transverse wire that reaches the tip or exposed straight lead."""
    axis = np.rint(pin.direction).astype(int)
    if np.abs(axis).sum() != 1 or not np.allclose(axis, pin.direction):
        return
    tangent = np.array([-axis[1], axis[0]])
    length = math.ceil(7 * width)
    steps = np.arange(length + 1)[:, None]
    band = math.ceil(width)
    inward = max(band, math.floor(pin.lead)) if pin.name in {"D", "S"} else band
    offsets = np.arange(-inward, band + 1)
    for sign in (-1, 1):
        far = np.rint(pin.xy + sign * length * tangent).astype(int)
        edge = far + offsets[:, None] * axis
        inside = ((edge >= 0) & (edge < ink.shape[::-1])).all(axis=1)
        edge = edge[inside]
        for offset in offsets[inside][ink[edge[:, 1], edge[:, 0]] != 0]:
            start = np.rint(pin.xy + offset * axis).astype(int)
            # A tee along the shaft must have observed metal all the way to
            # the terminal tip. This excludes branches belonging to the glyph.
            endpoint = (
                np.asarray(pin.xy) - width * axis
                if offset < -band
                else start - 2 * width * axis
            )
            if not solid_line(ink, start, endpoint):
                continue
            xy = start + sign * steps * tangent
            if (
                (xy < 0).any()
                or (xy >= ink.shape[::-1]).any()
                or not ink[xy[:, 1], xy[:, 0]].all()
            ):
                continue
            local = xy - origin
            inside = ((local >= 0) & (local < mask.shape[::-1])).all(axis=1)
            u, v = local[inside].T
            masked = np.zeros(len(xy), bool)
            masked[inside] = mask[v, u] != 0
            if masked.any() and not masked[-math.ceil(width) :].any():
                mask[v, u] = 0


def shadowed_supply_stem(ink, device, width):
    """Find a supply bar crossed at both ends by two independent through-wires."""
    pin = device.pins[0]
    axis = np.asarray(pin.direction)
    tangent = np.array([-axis[1], axis[0]])
    l, t, r, b = device.bbox
    span = abs(tangent[0]) * (r - l) + abs(tangent[1]) * (b - t)
    length = abs(axis[0]) * (r - l) + abs(axis[1]) * (b - t)
    if min(length, span) < 6 * width:
        return None
    cap_edge = np.asarray(pin.xy) - length * axis
    for offset in range(math.ceil(2 * width) + 2):
        cap = cap_edge + offset * axis
        if not solid_line(
            ink, cap - 0.36 * span * tangent, cap + 0.36 * span * tangent
        ):
            continue
        reach = max(3.5 * width, 0.25 * span) * axis
        for sign in (-1, 1):
            end = cap + sign * span * 0.48 * tangent
            if not any(
                solid_line(ink, end + k * tangent - reach, end + k * tangent + reach)
                for k in range(-math.ceil(width), math.ceil(width) + 1)
            ):
                break
        else:
            # Keep both through-wires. Isolate the internal bar of the one-pin
            # marker at its stem; the electrical terminal remains at the free tip.
            return cap + 3.5 * width * axis
    return None


def visible_shadowed_supply(ink, device, width):
    """A thick bar across two through-wires with a one-sided central terminal."""
    stem = shadowed_supply_stem(ink, device, width)
    if stem is None:
        return False
    pin = device.pins[0]
    axis = np.asarray(pin.direction)
    tangent = np.array([-axis[1], axis[0]])
    cap = stem - 3.5 * width * axis
    span = np.dot(np.abs(tangent), np.subtract(device.bbox[2:], device.bbox[:2]))
    if not solid_line(ink, stem, np.asarray(pin.xy) + width * axis):
        return False
    if solid_line(ink, cap - 3 * width * axis, cap - width * axis):
        return False
    # Both open halves of the bar must be measurably thicker than a regular
    # conductor. A ladder made from ordinary wires also has three stems.
    for side in (-1, 1):
        tip = cap + side * 0.24 * span * tangent
        if not solid_line(ink, tip, tip + (math.ceil(1.6 * width) - 1) * axis):
            return False
        if solid_line(ink, tip - 2 * width * axis, tip - width * axis) or solid_line(
            ink, tip + 2.8 * width * axis, tip + 3.8 * width * axis
        ):
            return False
    return True


def mask_devices(ink, devices, ignore, width):
    body = np.zeros_like(ink)
    removal = np.zeros_like(ink)
    height, cols = ink.shape
    depths = cv2.distanceTransform(ink, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    radius = max(1, round(0.45 * width))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for d in devices:
        poly = np.rint(d.hull).astype(np.int32)
        x, y, w, h = cv2.boundingRect(poly)
        x0, y0 = max(0, x - radius - 1), max(0, y - radius - 1)
        x1, y1 = min(cols, x + w + radius + 1), min(height, y + h + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        area = np.s_[y0:y1, x0:x1]
        offset = np.array([x0, y0], dtype=np.int32)
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(mask, poly - offset, 255)
        mask = cv2.dilate(mask, kernel)
        body[area] |= mask
        if d.kind == "opamp":
            preserve_tangent_routes(mask, ink, x0, y0, width)
        if d.kind == "vdd-port":
            middle = shadowed_supply_stem(ink, d, width)
            if middle is not None and visible_shadowed_supply(ink, d, width):
                axis = np.asarray(d.pins[0].direction)
                tangent = np.array([-axis[1], axis[0]])
                span = np.dot(np.abs(tangent), np.subtract(d.bbox[2:], d.bbox[:2]))
                cap = middle - 3.5 * width * axis
                for side in (-1, 1):
                    bare = cap + side * 0.24 * span * tangent
                    cv2.line(
                        removal,
                        tuple(np.rint(bare - width * axis).astype(int)),
                        tuple(np.rint(bare + 2.7 * width * axis).astype(int)),
                        255,
                        max(1, math.ceil(0.8 * width)),
                    )
            elif middle is not None:
                cv2.circle(
                    removal,
                    tuple(np.rint(middle).astype(int)),
                    math.ceil(2 * width),
                    255,
                    -1,
                )
            # Else a continuous bus can enter the T from the side.
            continue
        # The escape window of one device may not reopen its neighbour's body.
        for p in d.pins:
            v = np.asarray(p.direction)
            start = np.asarray(p.xy) - offset
            reach = np.hypot(w, h) + 2 * radius
            cv2.line(
                mask,
                tuple(np.rint(start - v * p.lead).astype(int)),
                tuple(np.rint(start + v * reach).astype(int)),
                0,
                max(1, round(width)),
            )
            gx, gy = np.rint(p.xy).astype(int)
            if 0 <= gx < cols and 0 <= gy < height:
                depth = depths[gy, gx]
                # A junction dot can be centred exactly on a terminal.
                # Excising half of it would leave a false loop or separated tees.
                keep = depth + 0.8 * width if depth >= 0.82 * width else width
                # A wire can turn sideways right at a lead tip. Allow for
                # antialiasing and sub-stroke template placement error there.
                # Limit the opening to the straight part of the lead.
                keep = max(keep, min(2.15 * width, 0.46 * p.lead))
                neighbours = [math.dist(p.xy, q.xy) for q in d.pins if q is not p]
                keep = min(keep, 3 * width, min(neighbours, default=1000) * 0.38)
                cv2.circle(
                    mask, tuple(np.rint(start).astype(int)), max(1, round(keep)), 0, -1
                )
                if (
                    d.kind in {"nmos", "pmos", "npn", "pnp"}
                    and p.name in {"D", "S", "C", "E"}
                    and p.lead >= 4 * width
                ):
                    preserve_terminal_bend(mask, ink, offset, p, width)
            control_pin = (d.kind in ("nmos", "pmos") and p.name == "G") or (
                d.kind in ("npn", "pnp") and p.name == "B"
            )
            if control_pin and np.max(np.abs(v)) > 0.99:
                # A continuous route can pass through a transistor on its
                # gate or base axis. Preserve only a solid observed line
                # extending beyond the opposite side of the complete symbol.
                inward = -v
                bounds = np.array(d.bbox).reshape(2, 2)
                farthest = max(
                    (corner - np.asarray(p.xy)) @ inward for corner in bounds
                )
                length = math.ceil(farthest + max(4, 2.5 * width))
                if length > 0:
                    pos = np.asarray(p.xy)
                    end = pos + length * inward
                    # The nominal pin is at a butt-cap boundary. Its rounded
                    # coordinate may be one pixel outside the last ink pixel.
                    if solid_line(ink, pos + max(1, 0.45 * width) * inward, end):
                        cv2.line(
                            mask,
                            tuple(np.rint(start).astype(int)),
                            tuple(np.rint(end - offset).astype(int)),
                            0,
                            max(1, round(width)),
                        )
        removal[area] |= mask
    clean = ink.copy()
    clean[removal != 0] = 0
    for x0, y0, x1, y1 in ignore:
        cv2.rectangle(
            clean,
            (math.floor(x0), math.floor(y0)),
            (math.ceil(x1) - 1, math.ceil(y1) - 1),
            0,
            -1,
        )
    return clean, body


def same_side_block_leads(ink, box, glyphs, width):
    """Look for two text rows inside a closed box and two separate leads on one side."""
    x, y, w, h = box
    rows = np.zeros(h, bool)
    substantial = [(gy - y, gh) for _, gy, _, gh in glyphs if gh >= 2 * width]
    for gy, gh in substantial:
        rows[gy : gy + gh] = True
    levels = np.flatnonzero(rows)
    bands = np.split(levels, np.flatnonzero(np.diff(levels) > max(2, width)) + 1)
    if len(bands) != 2 or any(len(band) < 3 * width for band in bands):
        return False
    if any(
        sum(band[0] <= gy <= band[-1] for gy, _ in substantial) < 3 for band in bands
    ):
        return False
    depth = math.ceil(4 * width)
    for raster, left, top, across, along in ((ink, x, y, w, h), (ink.T, y, x, h, w)):
        for a, b in ((left - depth, left), (left + across, left + across + depth)):
            if a < 0 or b > raster.shape[1]:
                continue
            strip = raster[top + depth : top + along - depth, a:b]
            leads = np.flatnonzero(np.all(strip != 0, axis=1))
            if len(leads) and np.any(np.diff(leads) >= max(4 * width, along * 0.09)):
                return True
    return False


def multi_terminal_text_block(ink, box, glyphs, width):
    """Recognize a centred label and separate wires entering an opaque rectangle."""
    x, y, w, h = box
    letters = [(a, b, c, d) for a, b, c, d in glyphs if min(c, d) >= 1.5 * width]
    if len(letters) < 3:
        return False
    left, top = np.min(np.asarray(letters)[:, :2], axis=0)
    right, bottom = np.max(
        np.asarray(letters)[:, :2] + np.asarray(letters)[:, 2:], axis=0
    )
    if (
        abs((left + right) / 2 - x - w / 2) > 0.16 * w
        or abs((top + bottom) / 2 - y - h / 2) > 0.16 * h
        or min((right - left) / w, (bottom - top) / h) > 0.27
    ):
        return False
    depth = math.ceil(4 * width)
    counts = []
    for raster, l, t, across, along in ((ink, x, y, w, h), (ink.T, y, x, h, w)):
        for a, b in ((l - depth, l), (l + across, l + across + depth)):
            if a < 0 or b > raster.shape[1]:
                counts.append(0)
                continue
            rows = np.flatnonzero(
                raster[t + depth : t + along - depth, a:b].all(axis=1)
            )
            counts.append(
                1 + int(np.sum(np.diff(rows) >= 3 * width)) if rows.size else 0
            )
    sides = np.count_nonzero(counts)
    return (sides >= 3 and max(counts) >= 2) or (sides >= 2 and max(counts) >= 3)


def mask_labelled_blocks(clean, body, width):
    """Isolate the terminals of a labelled rectangular functional block."""
    contours, tree = cv2.findContours(clean, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return []
    blocks = []
    for i, (_, _, child, parent) in enumerate(tree[0]):
        if parent < 0 or child < 0:
            continue
        x, y, w, h = cv2.boundingRect(contours[i])
        if min(w, h) < 10 * width or cv2.contourArea(contours[i]) < 0.96 * (w - 1) * (
            h - 1
        ):
            continue
        # A closed drawing with central text may represent an opaque circuit block.
        glyphs = []
        while child >= 0:
            glyphs.append(cv2.boundingRect(contours[child]))
            child = tree[0, child, 0]
        if len(glyphs) < 2:
            continue
        left = min(g[0] for g in glyphs)
        top = min(g[1] for g in glyphs)
        right = max(g[0] + g[2] for g in glyphs)
        bottom = max(g[1] + g[3] for g in glyphs)
        horizontal_label = (
            x + width < left < right < x + w - width
            and y + 0.17 * h < top < bottom < y + 0.83 * h
            and abs((left + right) / 2 - (x + w / 2)) < 0.15 * w
        )
        pad = max(1, math.ceil(width))
        empty_body = not body[y + pad : y + h - pad, x + pad : x + w - pad].any()
        multi_side = empty_body and multi_terminal_text_block(
            clean, (x, y, w, h), glyphs, width
        )
        if not (horizontal_label or multi_side):
            continue
        mid = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
        has_four_leads = True
        for axis, length in ((0, w), (1, h)):
            for sign in (-1, 1):
                v = np.eye(2, dtype=int)[axis] * sign
                tip = mid + v * ((length - 1) / 2)
                offsets = (np.roll(v, 1) * k for k in (-1, 0, 1))
                if not any(
                    solid_line(clean, tip + off, tip + off + v * (4 * width))
                    for off in offsets
                ):
                    break
            else:
                continue
            has_four_leads = False
            break
        single_line = min(g[3] for g in glyphs) >= 1.6 * width
        if (
            multi_side
            or (has_four_leads and single_line)
            or (
                empty_body and same_side_block_leads(clean, (x, y, w, h), glyphs, width)
            )
        ):
            box = [
                max(0, x - pad),
                max(0, y - pad),
                min(clean.shape[1], x + w + pad),
                min(clean.shape[0], y + h + pad),
            ]
            region = np.s_[box[1] : box[3], box[0] : box[2]]
            clean[region] = 0
            body[region] = 255
            blocks.append(box)
    return blocks


def restore_dashes(clean, body, devices, width):
    """Recover regular dashed paths with visible electrical connections."""
    _, labels, stats, centres = cv2.connectedComponentsWithStats(clean, connectivity=8)
    blocked = body.copy()
    for d in devices:
        for p in d.pins:
            cv2.circle(
                blocked,
                tuple(np.rint(p.xy).astype(int)),
                max(2, round(1.5 * width)),
                0,
                -1,
            )
    candidates = {}
    for i, (_, _, w, h, area) in enumerate(stats[1:], 1):
        major, minor = max(w, h), min(w, h)
        if not (
            0.5 * width <= minor <= 1.4 * width
            and 1.2 * width <= major <= 3.2 * width
            and major >= 1.25 * minor
            and area >= 0.6 * w * h
        ):
            continue
        horizontal = w > h
        cx, cy = np.rint(centres[i]).astype(int)
        row = labels[cy] if horizontal else labels[:, cx]
        coord = cx if horizontal else cy
        sides = []
        for sign in (-1, 1):
            pos = coord
            while 0 <= pos < len(row) and row[pos] == i:
                pos += sign
            previous = pos - sign
            while (
                0 <= pos < len(row)
                and row[pos] == 0
                and abs(pos - previous) <= max(3, math.ceil(2.6 * width))
            ):
                pos += sign
            if not (0 <= pos < len(row) and row[pos] and row[pos] != i):
                break
            gap = abs(pos - previous) - 1
            if not 1 <= gap <= 2.6 * width:
                break
            line = (
                ((previous, cy), (pos, cy))
                if horizontal
                else ((cx, previous), (cx, pos))
            )
            (px, py), (qx, qy) = line
            if blocked[
                min(py, qy) : max(py, qy) + 1, min(px, qx) : max(px, qx) + 1
            ].any():
                break
            sides.append((int(row[pos]), gap, line))
        if len(sides) != 2:
            continue
        near, far = sorted(sides, key=lambda side: side[1])
        if near[1] >= max(2, 0.45 * width) and far[1] - near[1] <= max(2, 0.65 * width):
            candidates[i] = (horizontal, sides)
        elif far[1] - near[1] <= max(2, 1.1 * width):
            # A solid junction dot occupies part of the final inter-dash gap.
            tx, ty = near[2][1]
            radius = math.ceil(2.5 * width)
            region = labels[
                max(0, ty - radius) : ty + radius + 1,
                max(0, tx - radius) : tx + radius + 1,
            ]
            target = (region == near[0]).astype(np.uint8)
            if cv2.distanceTransform(target, cv2.DIST_L2, 5).max() > width:
                candidates[i] = (horizontal, sides)
    confirmed = supported_dashes(clean, labels, stats, candidates, devices, width)
    gaps = {}
    for i in confirmed:
        for target, _, line in candidates[i][1]:
            gaps[tuple(sorted((i, target)))] = line
    for first, second in gaps.values():
        cv2.line(clean, first, second, 255, max(1, round(width) - 1))
    return [[[int(x), int(y)] for x, y in line] for line in gaps.values()]


def ends_on_branch(clean, tip, forward, width):
    """A dashed T ends on a transverse conductor, with no further dash beyond it."""
    steps = np.arange(math.ceil(7 * width) + 1)[:, None]
    xy = tip + steps * forward
    h, w = clean.shape
    xy = xy[(xy >= 0).all(axis=1) & (xy < [w, h]).all(axis=1)]
    ink = clean[xy[:, 1], xy[:, 0]]
    white = np.flatnonzero(ink == 0)
    if not len(white) or ink[white[0] :].any():
        return False
    across = np.array([-forward[1], forward[0]]) * math.ceil(2.2 * width)
    return any(solid_line(clean, p - across, p + across) for p in xy[: white[0]])


def supported_dashes(clean, labels, stats, candidates, devices, width):
    if not candidates:
        return []
    neighbours = nx.utils.UnionFind()
    anchors = set()
    for i, (horizontal, sides) in candidates.items():
        for target, _, _ in sides:
            # Short pieces at bends can belong to either row. Do not propagate
            # evidence across a long conductor into another part of the page.
            if max(stats[target, 2:4]) <= 3.2 * width:
                neighbours.union(i, target)
            if target in candidates and candidates[target][0] == horizontal:
                anchors.add(i)
    pin_tips = np.zeros_like(clean)
    for d in devices:
        for p in d.pins:
            cv2.circle(
                pin_tips,
                tuple(np.rint(p.xy).astype(int)),
                max(2, round(1.25 * width)),
                1,
                -1,
            )
    depths = cv2.distanceTransform(clean, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    mouths = defaultdict(list)
    loose_tips = defaultdict(list)
    for i, (_, sides) in candidates.items():
        for target, _, (first, last) in sides:
            x, y = last
            if pin_tips[y, x] or neighbours[target] != neighbours[i]:
                mouths[target].append((i, last, np.sign(np.subtract(last, first))))
            elif target not in candidates:
                loose_tips[target].append(i)

    contacts = []
    solid_feeds = set()
    pinned_strokes = set(np.unique(labels[pin_tips != 0]))
    for target, mouths_on_stroke in mouths.items():
        through = set()
        for a, b in combinations(range(len(mouths_on_stroke)), 2):
            i, p, f = mouths_on_stroke[a]
            j, q, g = mouths_on_stroke[b]
            delta = np.subtract(q, p)
            if (
                np.array_equal(f, -g)
                and 0 <= delta @ f <= 5 * width
                and abs(delta @ [-f[1], f[0]]) <= max(1, 0.65 * width)
                and solid_line(clean, np.array(p), np.array(q))
            ):
                # Trace a dashed wire through this crossing. The junction rules
                # later decide whether the transverse stroke is on the same net.
                neighbours.union(i, j)
                through.update((a, b))
        for k, (i, last, forward) in enumerate(mouths_on_stroke):
            if k in through:
                continue
            x, y = last
            tip = np.array(last)
            end = tip + forward * math.ceil(4 * width)
            reach = math.ceil(2.5 * width)
            area = np.s_[
                max(0, y - reach) : y + reach + 1, max(0, x - reach) : x + reach + 1
            ]
            at_dot = np.any((labels[area] == target) & (depths[area] > width))
            continuation = solid_line(clean, tip, end)
            if continuation and target in pinned_strokes:
                solid_feeds.add(i)
            if (
                pin_tips[y, x]
                or at_dot
                or continuation
                or ends_on_branch(clean, tip, forward, width)
            ):
                contacts.append((i, last))
    ends = defaultdict(set)
    for i, tip in contacts:
        ends[neighbours[i]].add(tip)
    regular = {neighbours[i] for i in anchors}
    # An open stub can terminate on a lone last dash when it visibly continues
    # a pin-connected solid lead. A short piece shared at a bend is not an end.
    open_ends = set()
    for target, adjacent in loose_tips.items():
        tw, th = stats[target, 2:4]
        if len(adjacent) == 1 and max(tw, th) >= 1.4 * min(tw, th):
            i = adjacent[0]
            if (tw > th) == candidates[i][0]:
                open_ends.add(neighbours[i])
    fed_stubs = open_ends & {neighbours[i] for i in solid_feeds}
    supported = regular & (
        fed_stubs | {g for g, tips in ends.items() if len(tips) >= 2}
    )
    return [i for i in candidates if neighbours[i] in supported]


def degree_map(skeleton):
    """8-neighbour graph without diagonal shortcuts around an occupied corner."""
    inside = skeleton != 0
    h, w = inside.shape
    padded = np.pad(inside, 1)

    def neighbour(dx, dy):
        return padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]

    degree = np.zeros_like(skeleton)
    for dx, dy in (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ):
        valid = neighbour(dx, dy)
        if dx and dy:
            valid = valid & ~neighbour(dx, 0) & ~neighbour(0, dy)
        degree += valid
    return degree * inside


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def match_wire_marks(marks, centers, width):
    """Assign nearby detections one-to-one by distance, then by confidence."""
    candidates = []
    for i, mark in enumerate(marks):
        if mark["used"]:
            continue
        x, y, r, b = mark["bbox"]
        middle = ((x + r) / 2, (y + b) / 2)
        for j, center in centers.items():
            distance = math.dist(middle, center)
            if (
                x <= center[0] <= r
                and y <= center[1] <= b
                and distance <= max(3, 2.5 * width)
            ):
                candidates.append((distance, -mark.get("score", 1.0), i, j))
    assigned = {}
    taken = set()
    for _, _, i, j in sorted(candidates):
        if i not in taken and j not in assigned:
            assigned[j] = i
            taken.add(i)
    return assigned


def shallow_crossing_at(skeleton, ink, first, second, width, *, short=False):
    """Fit the two straight conductors outside both forks of a shallow raster X."""
    axis = int(np.argmax(np.abs(second - first)))
    if axis == 1:
        skeleton, ink = skeleton.T, ink.T
        first, second = first[::-1], second[::-1]
    west, east = sorted((first, second), key=lambda p: p[0])
    if abs(west[1] - east[1]) > max(1, 0.20 * (east[0] - west[0])):
        return None
    centre = (west + east) / 2
    y0 = round(centre[1])
    height, columns = skeleton.shape
    span = math.ceil(9 * width)
    ylo, yhi = y0 - span, y0 + span + 1
    if ylo < 0 or yhi > height:
        return None
    # At each station the two observed strokes must be separated by white space.
    arms = []
    for fork, sign in ((west, -1), (east, 1)):
        rays = []
        # A steeper X has shorter fork separation; follow it over a shorter
        # footprint before an unrelated neighbouring branch can enter the window.
        stations = (2.5, 3.5, 4.5, 5.5, 6.5) if short else (3, 5, 7, 9, 11)
        for step in stations:
            x = round(fork[0] + sign * step * width)
            if not 0 <= x < columns:
                return None
            ys = np.flatnonzero(skeleton[ylo:yhi, x])
            runs = np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1)
            if len(runs) != 2:
                return None
            rays.append(
                (x - centre[0], *(part.mean() + ylo - centre[1] for part in runs))
            )
        arms.append(np.asarray(rays))
    left, right = arms
    if min(left[-1, 2] - left[-1, 1], right[-1, 2] - right[-1, 1]) < 2.5 * width:
        return None
    # A true X has two lines that extrapolate through the same intersection.
    # Two successive tees, or two rays bending away, fail this test.
    samples = np.r_[left[:, 0], right[:, 0]]
    fits = []
    for i, j in ((1, 2), (2, 1)):
        values = np.r_[left[:, i], right[:, j]]
        slope, offset = np.polyfit(samples, values, 1)
        if np.max(np.abs(values - (slope * samples + offset))) > max(
            0.75, 0.55 * width
        ):
            return None
        fits.append((slope, offset))
    (a, b), (c, d) = fits
    if abs(a - c) < 0.12:
        return None
    offset = (d - b) / (a - c)
    if abs(offset) > (east[0] - west[0]) * 0.35 + 1:
        return None
    cx, cy = np.rint(centre + [offset, a * offset + b]).astype(int)
    # A genuine solid junction dot widens the common middle of the two lines.
    column = ink[ylo:yhi, cx]
    white = np.flatnonzero(column == 0) + ylo
    before, after = white[white < cy], white[white > cy]
    if not len(before) or not len(after) or after[0] - before[-1] - 1 > 1.8 * width + 1:
        return None
    return (cx, cy) if axis == 0 else (cy, cx)


def raster_crossing_marks(skeleton, degree, clean, width, marks):
    seeds = (degree >= 3).astype(np.uint8)
    count, _, boxes, centres = cv2.connectedComponentsWithStats(seeds, connectivity=8)
    if count < 3:
        return []
    forks = []
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if area <= 5 and degree[y : y + h, x : x + w].max() == 3:
            forks.append(centres[i])
    if len(forks) < 2:
        return []
    added = []
    for i, j in sorted(cKDTree(forks).query_pairs(10 * width)):
        first, second = forks[i], forks[j]
        gap = math.dist(first, second)
        if gap < max(4, 1.5 * width):
            continue
        short = gap < max(4, 2.5 * width)
        mid = (first + second) / 2
        covering = [
            m
            for m in marks
            if m["bbox"][0] <= mid[0] <= m["bbox"][2]
            and m["bbox"][1] <= mid[1] <= m["bbox"][3]
        ]
        if covering and (not short or any(m["kind"] != "crossover" for m in covering)):
            continue
        point = shallow_crossing_at(skeleton, clean, first, second, width, short=short)
        if point is not None:
            location = list(map(int, point))
            if covering:
                for m in covering:
                    l, t, r, b = m["bbox"]
                    if l <= point[0] <= r and t <= point[1] <= b:
                        m["short_fitted_xy"] = location
                continue
            low = np.minimum(first, second) - width
            high = np.maximum(first, second) + width
            added.append(
                {
                    "kind": "crossover",
                    "bbox": [*low, *high],
                    "used": False,
                    "pixel_crossing": True,
                    "short_fitted_xy": location if short else None,
                }
            )
    return added


def merge_crossing_forks(skeleton, degree, cut, marks, width):
    """A shallow X can thin into two three-way forks linked by a short stroke."""
    height, cols = cut.shape
    kernel = np.ones((3, 3), np.uint8)
    dots = [m for m in marks if m["kind"] == "junction_dot"]
    for mark in marks:
        if mark["kind"] != "crossover":
            continue
        x, y, r, b = mark["bbox"]
        margin = math.ceil(2 * width) + 2
        left, top = max(0, math.floor(x) - margin), max(0, math.floor(y) - margin)
        area = np.s_[
            top : min(height, math.ceil(b) + margin + 1),
            left : min(cols, math.ceil(r) + margin + 1),
        ]
        branches = degree[area]
        yy, xx = np.nonzero(branches >= 3)
        inside = (
            (x - width <= xx + left)
            & (xx + left <= r + width)
            & (y - width <= yy + top)
            & (yy + top <= b + width)
        )
        yy, xx = yy[inside], xx[inside]
        if len(xx) < 2 or np.any(branches[yy, xx] != 3):
            continue
        _, regions = cv2.connectedComponents(cut[area], connectivity=8)
        ids = regions[yy, xx]
        forks = np.unique(ids)
        if len(forks) != 2:
            continue
        centres = [
            np.rint([xx[ids == k].mean(), yy[ids == k].mean()]).astype(int)
            for k in forks
        ]
        reach = 10 if mark.get("pixel_crossing") else 4
        if math.dist(*centres) > max(4, reach * width):
            continue
        absolute = {i: p + [left, top] for i, p in enumerate(centres)}
        cx, cy = np.mean(list(absolute.values()), axis=0)
        if not (x <= cx <= r and y <= cy <= b):
            continue
        if match_wire_marks(dots, absolute, width):
            continue  # An independently marked electrical branch must remain a junction.
        corridor = np.zeros_like(branches)
        cv2.line(
            corridor, tuple(centres[0]), tuple(centres[1]), 1, max(2, round(width))
        )
        observed = skeleton[area] != 0
        zone = (np.isin(regions, forks) | (observed & (corridor != 0))).astype(np.uint8)
        if cv2.connectedComponents(zone, connectivity=8)[0] != 2:
            continue
        rim = cv2.dilate(zone, kernel) & observed & (zone == 0)
        count, _, _, tips = cv2.connectedComponentsWithStats(rim, connectivity=8)
        if count != 5:
            continue
        # Both branches at each end of a shallow X fan out along its short
        # centre stroke. Two staggered tees have a side arm perpendicular to it.
        outward = unit(centres[1] - centres[0])
        directions = (-outward, outward)
        offsets = tips[1:, None, :] - np.asarray(centres)[None, :, :]
        closest = np.linalg.norm(offsets, axis=2).argmin(axis=1)
        if np.count_nonzero(closest == 0) != 2:
            continue
        # For a short digital X, a tip can take one vertical pixel step before
        # recovering its diagonal slope. Its farther measured rays already
        # establish two straight lines through the same intersection.
        short_fit = mark.get("short_fitted_xy")
        if (short_fit is None or math.dist((cx, cy), short_fit) > width) and any(
            offsets[i, fork] @ directions[fork] + 0.5
            < 0.5 * np.linalg.norm(offsets[i, fork])
            for i, fork in enumerate(closest)
        ):
            continue
        centre = np.mean(centres, axis=0)
        rays = [unit(p - centre) for p in tips[1:]]
        if any(all(rays[a] @ rays[b] < -0.55 for a, b in pairs) for pairs in ARM_PAIRS):
            cut[area] |= zone


def straight_rim_pairs(clean, fragments, points, arms, width):
    """Find continuous horizontal/vertical strokes entering and leaving a cut zone."""
    evidence = {}
    for a, b in combinations(range(len(points)), 2):
        if arms[a] == arms[b]:
            continue
        p, q = points[[a, b]]
        axis = int(np.argmax(np.abs(q - p)))
        normal = 1 - axis
        if abs(q[normal] - p[normal]) > max(1.2, width * 0.8):
            continue
        if q[axis] < p[axis]:
            p, q = q, p
            left_arm, right_arm = arms[b], arms[a]
        else:
            left_arm, right_arm = arms[a], arms[b]
        first, last = round(p[axis]), round(q[axis])
        if last - first < max(3, 1.3 * width):
            continue
        level = round((p[normal] + q[normal]) / 2)
        # Search the centreline through the actual antialiased stroke; the
        # skeleton can be displaced by an adjoining label or the end of a bend.
        raster = clean if axis == 0 else clean.T
        ids = fragments if axis == 0 else fragments.T
        depth = max(3, math.ceil(2 * width))
        if first < 1 or last + 1 >= raster.shape[1]:
            continue
        for row in range(max(0, level - 1), min(raster.shape[0], level + 2)):
            if not raster[row, first - 1 : last + 2].all():
                continue
            strip = ids[max(0, row - 1) : row + 2]
            before = np.any(
                strip[:, max(0, first - depth) : first + 1] == left_arm, axis=0
            ).sum()
            after = np.any(strip[:, last : last + depth + 1] == right_arm, axis=0).sum()
            established = (
                min(before, after) >= max(2, math.ceil(0.65 * width))
                and max(before, after) >= depth - 1
            )
            if not established and min(before, after) >= max(
                2, math.ceil(0.85 * width)
            ):
                # A second glyph contact may cut the skeleton again just outside
                # this junction. Require uninterrupted source ink and a third
                # sustained fragment past that cut on the same centreline.
                span = max(10, math.ceil(6 * width))
                for start, stop in ((first - span, first + 1), (last, last + span + 1)):
                    if (
                        start < 0
                        or stop > raster.shape[1]
                        or not raster[row, start:stop].all()
                    ):
                        continue
                    labels = ids[row, start:stop]
                    third = labels[
                        (labels != 0) & (labels != left_arm) & (labels != right_arm)
                    ]
                    if (
                        len(third)
                        and np.unique(third, return_counts=True)[1].max() >= depth
                    ):
                        established = True
                        break
            if established:
                evidence[a, b] = max(evidence.get((a, b), 0), int(before + after))
    return evidence


def visible_elbow(clean, fragments, points, arms, width):
    """Two long perpendicular runs can meet at an elbow touched by a short glyph."""
    reach = max(8, math.ceil(4.5 * width))
    short = max(4, round(2.1 * width))
    height, cols = clean.shape
    low = np.maximum(np.floor(points.min(axis=0)).astype(int) - 1, [reach, reach])
    high = np.minimum(
        np.ceil(points.max(axis=0)).astype(int) + 2, [cols - reach, height - reach]
    )
    if (high <= low).any():
        return None
    x, y = low
    right, bottom = high
    raster = clean[y - reach : bottom + reach, x - reach : right + reach]
    center = np.s_[reach : reach + bottom - y, reach : reach + right - x]
    # Erosion with the anchor at the line's endpoint tests an uninterrupted
    # run starting at each possible corner pixel, in each cardinal direction.
    vectors = ((1, 0), (-1, 0), (0, 1), (0, -1))
    runs = []
    stops = []
    for dx, dy in vectors:
        masks = []
        for length in (reach, short):
            kernel = np.ones((1, length + 1) if dx else (length + 1, 1), np.uint8)
            anchor = (length if dx < 0 else 0, length if dy < 0 else 0)
            masks.append(cv2.erode(raster, kernel, anchor=anchor)[center] != 0)
        runs.append(masks[0])
        stops.append(~masks[1])
    counts = {}
    incidence = set(arms)
    steps = np.arange(max(2, round(width)), reach + 1)
    for horizontal in (0, 1):
        for vertical in (2, 3):
            valid = (
                runs[horizontal]
                & runs[vertical]
                & stops[horizontal ^ 1]
                & stops[vertical ^ 1]
            )
            for cy, cx in zip(*np.nonzero(valid)):
                labels = []
                strengths = []
                for index in (horizontal, vertical):
                    dx, dy = vectors[index]
                    near = np.arange(-1, 2)[:, None]
                    xx = cx + x + steps * dx + near * dy
                    yy = cy + y + steps * dy + near * dx
                    band = fragments[yy, xx]
                    hits = [
                        (int(np.any(band == a, axis=0).sum()), a) for a in incidence
                    ]
                    strength, label = max(hits)
                    if strength < max(2, round(0.9 * width)):
                        break
                    labels.append(label)
                    strengths.append(strength)
                if len(labels) == 2 and labels[0] != labels[1]:
                    pair = tuple(sorted(labels))
                    counts[pair] = max(counts.get(pair, 0), sum(strengths))
    if not counts:
        return None
    ordered = sorted(counts, key=counts.get, reverse=True)
    if len(ordered) > 1 and counts[ordered[0]] <= counts[ordered[1]] + 1:
        return None
    return ordered[0]


def adjacent_lettering(ink, center, width):
    """Two detached character-sized marks on the same text line support a label."""
    x, y = np.rint(center).astype(int)
    reach = math.ceil(13 * width)
    patch = ink[max(0, y - reach) : y + reach + 1, max(0, x - reach) : x + reach + 1]
    _, _, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=8)
    glyphs = []
    for l, t, w, h, area in stats[1:]:
        if l == 0 or t == 0 or l + w >= patch.shape[1] or t + h >= patch.shape[0]:
            continue
        if (
            min(w, h) >= width
            and max(w, h) <= 6 * width
            and 0.18 < area / (w * h) < 0.8
        ):
            glyphs.append((l, t, w, h))
    for first, second in combinations(glyphs, 2):
        for along, across in ((0, 1), (1, 0)):
            gap = max(
                second[along] - first[along] - first[along + 2],
                first[along] - second[along] - second[along + 2],
            )
            baseline_offset = (
                first[across] + first[across + 2] - second[across] - second[across + 2]
            )
            if (
                0 <= gap <= 2 * width
                and abs(baseline_offset) <= width
                and min(first[across + 2], second[across + 2]) >= 2 * width
            ):
                return True
    return False


def separate_label_bypasses(graph, events, fragments, distances, source, width):
    """A short ink stroke from a label may bridge both arms of an undotted crossing."""
    incidence = defaultdict(list)
    for index, e in enumerate(events):
        for f in set(e["fragments"]):
            incidence[f].append(index)
    for crossing in events:
        if crossing["kind"] != "cross" or "routing_detection" not in crossing:
            continue
        center = np.asarray(crossing["xy"])
        arms = set(crossing["fragments"])
        contacts = []
        for idx in {i for f in arms for i in incidence[f]}:
            e = events[idx]
            if e["kind"] != "join" or len(set(e["fragments"])) != 3:
                continue
            delta = np.asarray(e["xy"]) - center
            axis = int(np.argmax(np.abs(delta)))
            if (
                abs(delta[1 - axis]) <= width
                and 2.4 * width <= abs(delta[axis]) <= 7 * width
                and len(arms.intersection(e["fragments"])) == 1
            ):
                contacts.append((idx, axis))
        for (i, a), (j, b) in combinations(contacts, 2):
            if a == b:
                continue
            first, second = events[i], events[j]
            shared = set(first["fragments"]).intersection(second["fragments"]) - arms
            if len(shared) != 1:
                continue
            bridge = shared.pop()
            if set(incidence[bridge]) != {i, j}:
                continue
            points = np.rint([first["xy"], second["xy"]]).astype(int)
            if any(distances[y, x] > 1.2 * width for x, y in points):
                continue
            reach = math.ceil(8 * width)
            cx, cy = np.rint(center).astype(int)
            local = fragments[
                max(0, cy - reach) : cy + reach + 1, max(0, cx - reach) : cx + reach + 1
            ]
            length = np.count_nonzero(local == bridge)
            if (
                not length
                or length != np.count_nonzero(fragments == bridge)
                or not adjacent_lettering(source, center, width)
            ):
                continue
            for contact in (first, second):
                main = [f for f in contact["fragments"] if f != bridge]
                graph.remove_edges_from((bridge, f) for f in main)
                graph.add_edge(*main)
                contact.update(
                    kind="label_contact",
                    fragments=main,
                    evidence="letter beside a marked crossing",
                )


def plain_orthogonal_cross(ink, center, width):
    """Test whether two observed constant-width straight strokes account for all central ink."""
    cx, cy = np.rint(center).astype(int)
    radius = math.ceil(2.1 * width)
    stations = np.rint(width * np.array([-5, -4, -3, 3, 4, 5])).astype(int)
    reach = max(radius, int(stations.max()))
    h, w = ink.shape
    if cx - reach < 0 or cy - reach < 0 or cx + reach >= w or cy + reach >= h:
        return False
    ys = np.arange(cy - radius, cy + radius + 1)
    xs = np.arange(cx - radius, cx + radius + 1)
    horizontal = np.all(ink[np.ix_(ys, cx + stations)] != 0, axis=1)
    vertical = np.all(ink[np.ix_(cy + stations, xs)] != 0, axis=0)
    for stripe in (horizontal, vertical):
        ids = np.flatnonzero(stripe)
        if not len(ids) or len(ids) > 1.8 * width + 1 or np.any(np.diff(ids) != 1):
            return False
        if not stripe[max(0, radius - 1) : radius + 2].any():
            return False
    patch = ink[np.ix_(ys, xs)] != 0
    ey, ex = np.nonzero(patch & ~(horizontal[:, None] | vertical[None, :]))
    if not len(ex):
        return True
    if len(ex) > 2 or min(horizontal.sum(), vertical.sum()) < 2:
        return False
    # Resampling two antialiased edges can darken one extra corner pixel
    # on a single side. A filled junction expands radially around the centre.
    hy, vx = np.flatnonzero(horizontal), np.flatnonzero(vertical)
    close = (np.abs(ey[:, None] - hy).min(axis=1) == 1) & (
        np.abs(ex[:, None] - vx).min(axis=1) == 1
    )
    one_side = (
        (ex < vx[0]).all()
        or (ex > vx[-1]).all()
        or (ey < hy[0]).all()
        or (ey > hy[-1]).all()
    )
    return bool(close.all() and one_side)


def disk_wider_than_outgoing_arms(
    distances, fragments, arms, tips, center, width, peak
):
    """Measure lead radii beyond a multiway disk, where the disk cannot inflate them."""
    if peak < 1.65 * width or len(set(arms)) != len(arms):
        return False
    center = np.asarray(center)
    x, y = np.rint(center).astype(int)
    radius = math.ceil(5 * width) + 2
    top, left = max(0, y - radius), max(0, x - radius)
    crop = np.s_[top : y + radius + 1, left : x + radius + 1]
    outer = []
    for fragment, tip in zip(arms, tips):
        yy, xx = np.nonzero(fragments[crop] == fragment)
        offsets = np.column_stack((xx + left, yy + top)) - center
        norms = np.linalg.norm(offsets, axis=1)
        along = offsets @ unit(tip - center)
        samples = (norms >= 3 * width) & (norms <= 5 * width) & (along > 0.65 * norms)
        if not samples.any():
            return False
        outer.append(float(np.median(distances[yy[samples] + top, xx[samples] + left])))
    return peak >= 2 * float(np.median(outer))


def supply_over_rail(ink, xy, directions, widths, width, half_span):
    """Return conducting arms when a supply bar overlaps other physical conductors."""
    if half_span < 4 * width:
        return None
    a, b = min(
        combinations(range(3), 2), key=lambda ij: directions[ij[0]] @ directions[ij[1]]
    )
    if (
        directions[a] @ directions[b] > -0.80
        or min(widths[a], widths[b]) < 0.78 * width
    ):
        return None
    branch = directions[3 - a - b]
    axis = np.zeros(2, dtype=int)
    dominant = np.argmax(np.abs(branch))
    axis[dominant] = int(np.sign(branch[dominant]))
    tangent = np.array([-axis[1], axis[0]])
    if branch @ axis < 0.90 or min(abs(directions[i] @ tangent) for i in (a, b)) < 0.86:
        return None
    r, n = math.ceil(2.1 * half_span), math.ceil(3.2 * width)
    along = np.arange(-r, r + 1)
    across = np.arange(-n, math.ceil(5.5 * width) + 1)
    sample = (
        np.rint(xy).astype(int)
        + along[None, :, None] * tangent
        + across[:, None, None] * axis
    )
    if (sample.min(axis=(0, 1)) < 0).any() or (
        sample.max(axis=(0, 1)) >= ink.shape[::-1]
    ).any():
        return None
    strip = ink[sample[:, :, 1], sample[:, :, 0]] != 0
    outer = along >= 1.32 * half_span
    plate = (np.abs(along) >= 0.38 * half_span) & (np.abs(along) <= 0.78 * half_span)
    top = 1 - np.logical_and.accumulate(strip[n::-1], axis=0).sum(axis=0)
    bottom = np.logical_and.accumulate(strip[n:], axis=0).sum(axis=0) - 1
    if not strip[n, outer | outer[::-1]].any():
        # A bounded bar can touch both through-wires at its ends. All three
        # arms are electrically separate here, even if YOLO missed the marker.
        flanks = np.abs(along - half_span) <= width
        through = strip[np.abs(across) <= 3 * width].all(axis=0)
        center_lead = strip[across >= 2.5 * width][:, np.abs(along) < 0.35 * half_span]
        extent = np.nonzero(strip[n])[0]
        if (
            len(extent)
            and np.all(np.abs(along[extent[[0, -1]]]) >= 0.83 * half_span)
            and through[flanks].any()
            and through[flanks[::-1]].any()
            and strip[n, np.abs(along) <= 0.85 * half_span].all()
            and strip[n:, r].all()
            and not strip[0, r]
            and (bottom[plate] - top[plate] + 1).min()
            >= max(1.6 * width, 1.45 * center_lead.sum(axis=1).max())
        ):
            return ()
        return None
    if not (
        (strip[n, outer].all() and not strip[n, outer[::-1]].any())
        or (strip[n, outer[::-1]].all() and not strip[n, outer].any())
    ):
        return None
    rail = outer if strip[n, outer].all() else outer[::-1]
    # Compare both edges of the material. An ordinary tee keeps its wire
    # width outside the intersection; a supply adds a centred plateau.
    edge = int(np.median(bottom[rail]))
    thick = edge - np.median(top[rail]) + 1
    if (
        thick < 1.3 * width
        or np.ptp(bottom[rail]) > 1
        or np.ptp(top[plate | rail]) > 1
        or bottom[plate].min() <= edge
        or not strip[n:, r].all()
        or strip[0, r]
        or np.max(
            strip[across >= 3 * width][:, np.abs(along) < 0.4 * half_span].sum(axis=1)
        )
        > 0.82 * thick
    ):
        return None
    shoulder = strip[n + edge + 1]
    right = np.flatnonzero(~shoulder[r:])
    left = np.flatnonzero(~shoulder[r::-1])
    if not left.size or not right.size:
        return None
    lengths = (left[0] - 1, right[0] - 1)
    if (
        0.83 * half_span <= min(lengths)
        and max(lengths) <= 1.20 * half_span
        and abs(lengths[0] - lengths[1]) <= max(1.5, 0.13 * half_span)
    ):
        return a, b
    return None


def split_junctions(clean, width, marks=(), *, source_ink=None, drawing_scale=None):
    skeleton = cv2.ximgproc.thinning(clean)
    degree = degree_map(skeleton)
    seeds = (degree >= 3).astype(np.uint8)
    cut = seeds.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(max(2, round(width * 0.82))):
        cut = cv2.dilate(cut, kernel) & (skeleton != 0)
    marks = [*marks, *raster_crossing_marks(skeleton, degree, clean, width, marks)]
    merge_crossing_forks(skeleton, degree, cut, marks, width)
    _, regions, boxes, _ = cv2.connectedComponentsWithStats(cut, connectivity=8)
    outside = skeleton.copy()
    outside[cut != 0] = 0
    n, fragments = cv2.connectedComponents(outside, connectivity=8)
    graph = nx.empty_graph(range(1, n))
    distances = cv2.distanceTransform(clean, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    events = []
    half_span = None
    if drawing_scale:
        from .symbols import catalog

        supply = catalog()["vdd-port"][0]
        half_span = (
            max(supply.detection_box(True)[2:]) * drawing_scale / (2 * supply.ppu)
        )
    assigned = {}
    if marks:
        yy, xx = np.nonzero(seeds)
        ids = regions[yy, xx]
        size = np.bincount(ids, minlength=len(boxes)).clip(1)
        xs = np.bincount(ids, weights=xx, minlength=len(boxes)) / size
        ys = np.bincount(ids, weights=yy, minlength=len(boxes)) / size
        assigned = match_wire_marks(
            marks, {i: (xs[i], ys[i]) for i in range(1, len(boxes))}, width
        )
    for index, (x, y, w, h, _) in enumerate(boxes[1:], 1):
        x0, y0 = max(0, x - 2), max(0, y - 2)
        sl = np.s_[y0 : y + h + 2, x0 : x + w + 2]
        zone = (regions[sl] == index).astype(np.uint8)
        rim = cv2.dilate(zone, kernel) & (outside[sl] != 0)
        count, patches, _, centroids = cv2.connectedComponentsWithStats(
            rim, connectivity=8
        )
        sy, sx = np.nonzero(zone & seeds[sl])
        center = np.array([sx.mean(), sy.mean()])
        xy = [round(float(center[0] + x0), 2), round(float(center[1] + y0), 2)]
        arms, directions, widths = [], [], []
        for j in range(1, count):
            pixels = patches == j
            arms.append(int(fragments[sl][pixels][0]))
            directions.append(unit(centroids[j] - center))
            widths.append(float(np.median(distances[sl][pixels])))
        kind = "join"
        mark = marks[assigned[index]] if index in assigned else None
        model_dot = mark is not None and mark["kind"] == "junction_dot"
        rim_points = centroids[1:] + np.array([x0, y0])
        straight = (
            straight_rim_pairs(clean, fragments, rim_points, arms, width)
            if len(arms) >= 4 and mark is None
            else {}
        )
        if len(arms) == 3 and model_dot:
            kind = "dot"
            mark["used"] = True
        elif len(arms) == 3 and half_span and mark is None:
            rail = supply_over_rail(
                clean if source_ink is None else source_ink,
                xy,
                directions,
                widths,
                width,
                half_span,
            )
            if rail is not None:
                kind = "overlaid-supply" if rail else "supply-between-wires"
                if rail:
                    graph.add_edge(arms[rail[0]], arms[rail[1]])
        if len(arms) == 4:
            cx, cy = xy
            span = math.ceil(4 * width) + 3
            ax, ay = max(0, int(cx) - span), max(0, int(cy) - span)
            window = np.s_[ay : int(cy) + span + 1, ax : int(cx) + span + 1]
            for k, fragment in enumerate(arms):
                yy, xx = np.nonzero(fragments[window] == fragment)
                vec = np.column_stack((xx + ax - cx, yy + ay - cy))
                radius = np.linalg.norm(vec, axis=1)
                along = vec @ directions[k]
                useful = (
                    (radius >= 1.9 * width)
                    & (radius <= 3.8 * width)
                    & (along > 0.78 * radius)
                )
                if useful.any():
                    directions[k] = unit(vec[useful].mean(axis=0))
                    widths[k] = float(
                        np.median(distances[yy[useful] + ay, xx[useful] + ax])
                    )
            alignments = [
                sum(float(directions[a] @ directions[b]) for a, b in option)
                for option in ARM_PAIRS
            ]
            pairs = min(
                zip(ARM_PAIRS, alignments),
                key=lambda candidate: (
                    -sum(straight.get(pair, 0) for pair in candidate[0]),
                    candidate[1],
                ),
            )[0]
            legs = [min(widths[a], widths[b]) for a, b in pairs]
            peak = float(np.max(distances[sl][zone != 0]))
            dot = peak > max(1.18 * math.hypot(*legs), max(legs) + 0.45, width * 0.99)
            if dot and mark is None and plain_orthogonal_cross(clean, xy, width):
                dot = False
            if mark is not None:
                dot = model_dot
                mark["used"] = True
            if dot:
                kind = "dot"
            elif all(directions[a] @ directions[b] < -0.55 for a, b in pairs):
                kind = "cross"
            else:
                kind = "ambiguous"
        elif len(arms) > 4:
            # Extra wires or touching lettering may give a filled junction
            # more than four skeleton arms. Look for the actual central disk.
            peak = float(np.max(distances[sl][zone != 0]))
            dot = peak >= max(1.45 * width, 1.75 * float(np.median(widths)))
            if not dot and mark is None:
                dot = disk_wider_than_outgoing_arms(
                    distances, fragments, arms, rim_points, xy, width, peak
                )
            if model_dot or (dot and (mark is None or peak >= 1.75 * width)):
                kind = "dot"
                if model_dot:
                    mark["used"] = True
            else:
                kind = "ambiguous"
        if kind in {"ambiguous", "cross"} and mark is None:
            elbow = visible_elbow(clean, fragments, rim_points, arms, width)
            if elbow is not None:
                kind = "bend"
                graph.add_edge(*elbow)
        if kind == "cross":
            for a, b in pairs:
                graph.add_edge(arms[a], arms[b])
        if kind == "ambiguous":
            # A letter can touch an otherwise continuous wire. Test straight
            # ink through each pair of rim contacts and beyond both contacts.
            # Pairwise continuation cannot short the transverse arms together.
            candidates = [
                (-2.0 - strength, a, b) for (a, b), strength in straight.items()
            ]
            for a, b in combinations(range(len(arms)), 2):
                if directions[a] @ directions[b] >= -0.4:
                    continue
                first, second = rim_points[[a, b]]
                axis = unit(second - first)
                span = max(5, 3 * width) * axis
                if solid_line(clean, first - span, second + span):
                    candidates.append((float(directions[a] @ directions[b]), a, b))
            paired = set()
            for _, a, b in sorted(candidates):
                if a not in paired and b not in paired:
                    graph.add_edge(arms[a], arms[b])
                    paired.update((a, b))
        if kind in ("join", "dot") and arms:
            for other in arms[1:]:
                graph.add_edge(arms[0], other)
        if len(arms) >= 3:
            event = {"kind": kind, "xy": xy, "fragments": arms}
            if kind == "overlaid-supply":
                event["evidence"] = "centred supply-width shoulder on a continuing rail"
            elif kind == "supply-between-wires":
                event["evidence"] = (
                    "bounded thick bar across both through-wires with one central stem"
                )
            if mark is not None and mark["used"]:
                if mark.get("pixel_crossing"):
                    event["evidence"] = "two straight crossing strokes"
                else:
                    event["routing_detection"] = assigned[index]
            events.append(event)
    if source_ink is not None:
        separate_label_bypasses(graph, events, fragments, distances, source_ink, width)
    return skeleton, degree, fragments, graph, events


def bridge_gaps(skeleton, degree, fragments, graph, body, width, events, marks=()):
    """Close two facing endpoints only across a continuous transverse trace."""
    ty, tx = np.nonzero((degree == 1) & (fragments > 0))
    tips = np.column_stack((tx, ty))
    if len(tips) < 2:
        return
    h, w = skeleton.shape
    reach = max(3, round(2.6 * width))
    geometric_limit = max(8.0, 8 * width)
    cross_boxes = [
        m["bbox"] for m in marks if not m["used"] and m["kind"] == "crossover"
    ]
    limit = max(geometric_limit, 14 * width) if cross_boxes else geometric_limit
    directions = []
    for x, y in tips:
        x0, y0 = max(0, x - reach), max(0, y - reach)
        sl = np.s_[y0 : y + reach + 1, x0 : x + reach + 1]
        yy, xx = np.nonzero(fragments[sl] == fragments[y, x])
        vectors = np.column_stack((x - (xx + x0), y - (yy + y0)))
        lengths = np.linalg.norm(vectors, axis=1)
        far = vectors[lengths >= max(1.0, lengths.max() * 0.7)]
        directions.append(unit(far.mean(axis=0)) if len(far) else np.zeros(2))
    proposals = []
    for i, p in enumerate(tips):
        delta = tips - p
        nearby = np.flatnonzero(
            (np.abs(delta[:, 0]) <= limit) & (np.abs(delta[:, 1]) <= limit)
        )
        for j in nearby:
            if j <= i:
                continue
            length = float(np.linalg.norm(delta[j]))
            if length < max(3.0, 1.8 * width) or length > limit:
                continue
            if length > geometric_limit:
                mx, my = p + delta[j] / 2
                if not any(
                    x <= mx <= r and y <= my <= b and length <= math.hypot(r - x, b - y)
                    for x, y, r, b in cross_boxes
                ):
                    continue
            axis = delta[j] / length
            if directions[i] @ axis < 0.92 or directions[j] @ axis > -0.92:
                continue
            perp = np.array([-axis[1], axis[0]])
            ends = {int(fragments[p[1], p[0]]), int(fragments[tips[j, 1], tips[j, 0]])}
            # The undisturbed other wire must pass both sides of the white gap.
            between = np.rint(
                p + np.linspace(0, 1, math.ceil(length) + 1)[:, None] * delta[j]
            ).astype(int)
            if body[between[:, 1], between[:, 0]].any():
                continue
            for mid in between[1:-1]:
                cross_id = fragments[mid[1], mid[0]]
                if not cross_id or cross_id in ends:
                    continue
                verified = True
                for sign in (-1, 1):
                    qx, qy = np.rint(mid + sign * perp * max(3, 2.2 * width)).astype(
                        int
                    )
                    margin = max(1, round(0.65 * width))
                    nearby_labels = fragments[
                        max(0, qy - margin) : min(h, qy + margin + 1),
                        max(0, qx - margin) : min(w, qx + margin + 1),
                    ]
                    if not (nearby_labels == cross_id).any():
                        verified = False
                if verified:
                    proposals.append(
                        (length, i, int(j), mid.tolist(), list(ends), int(cross_id))
                    )
                    break
    used = set()
    for _, i, j, mid, ends, cross_id in sorted(proposals, key=lambda row: row[0]):
        if i in used or j in used:
            continue
        graph.add_edge(ends[0], ends[-1])
        used.update((i, j))
        events.append({"kind": "gap-cross", "xy": mid, "fragments": [*ends, cross_id]})
    if cross_boxes:
        gaps = {i: e["xy"] for i, e in enumerate(events) if e["kind"] == "gap-cross"}
        # A dot prediction cannot certify a connection across white paper.
        cross_marks = [m for m in marks if m["kind"] == "crossover"]
        original = [i for i, m in enumerate(marks) if m["kind"] == "crossover"]
        for i, j in match_wire_marks(cross_marks, gaps, width).items():
            cross_marks[j]["used"] = True
            events[i]["routing_detection"] = original[j]


def attach_pins(devices, fragments, graph, width, ink, events):
    terminals = {}
    notes = []
    landed = []
    bulk_extensions = {}
    search = max(5, math.ceil(3.2 * width))
    h, w = fragments.shape
    first_terminal = int(fragments.max()) + 1
    for d in devices:
        for p in d.pins:
            terminal = first_terminal + len(terminals)
            graph.add_node(terminal)
            terminals[d.id, p.name] = terminal
            px, py = p.xy
            left, top = max(0, math.floor(px - search)), max(0, math.floor(py - search))
            right, bottom = (
                min(w, math.ceil(px + search + 1)),
                min(h, math.ceil(py + search + 1)),
            )
            if left >= right or top >= bottom:
                landed.append((d.id, p, terminal, False))
                continue
            patch = fragments[top:bottom, left:right]
            yy, xx = np.nonzero(patch)
            delta = np.column_stack((xx + left - px, yy + top - py))
            forward = delta @ np.asarray(p.direction)
            lateral = np.abs(delta @ np.array([-p.direction[1], p.direction[0]]))
            distance = np.linalg.norm(delta, axis=1)
            _, local = cv2.connectedComponents(
                ink[top:bottom, left:right], connectivity=8
            )
            iy, ix = np.nonzero(local)
            same_ink = np.zeros(len(xx), dtype=bool)
            if len(ix):
                d2 = (ix + left - px) ** 2 + (iy + top - py) ** 2
                nearest = int(d2.argmin())
                if d2[nearest] <= max(2, 0.85 * width) ** 2:
                    same_ink = local[yy, xx] == local[iy[nearest], ix[nearest]]
            valid = (
                same_ink
                & (distance <= search)
                & (forward >= -max(1.3, 0.8 * width))
                & (
                    (lateral <= max(1.5, 0.9 * width))
                    | (distance <= max(2.0, 1.1 * width))
                )
            )
            choices = np.flatnonzero(valid)
            touched = False
            # At an undotted intersection under a terminal tip, a transverse
            # fragment can start one pixel closer than the outgoing conductor.
            # Follow a unique observed arm pointing along the named pin instead.
            for event in events:
                if event["kind"] != "cross" or math.dist(event["xy"], p.xy) > max(
                    1.25, 0.75 * width
                ):
                    continue
                along = (
                    valid
                    & np.isin(patch[yy, xx], event["fragments"])
                    & (forward >= max(2.5, 1.7 * width))
                    & (forward > 0.9 * distance)
                    & (lateral <= max(1.25, 0.65 * width))
                )
                if along.any() and np.unique(patch[yy[along], xx[along]]).size == 1:
                    choices = np.flatnonzero(along)
                break
            cross_near = any(
                e["kind"] in ("cross", "gap-cross", "ambiguous")
                and math.dist(e["xy"], p.xy) <= search
                for e in events
            )
            contact = same_ink & (distance <= max(3.0, 1.85 * width))
            if contact.any() and not cross_near:
                for value in np.unique(patch[yy[contact], xx[contact]]):
                    graph.add_edge(terminal, int(value))
                touched = True
            if len(choices):
                cost = distance + 0.55 * lateral + np.maximum(-forward, 0)
                i = choices[cost[choices].argmin()]
                graph.add_edge(terminal, int(patch[yy[i], xx[i]]))
                touched = True
            if touched and d.kind in ("nmos", "pmos") and p.name == "B":
                # An exposed MOS body lead survives masking even when it ends
                # at the glyph. Look past its cap, including a bend at the tip.
                cap = max(1.5, width)
                outside = (forward > cap) | ((forward >= -cap) & (lateral > cap))
                bulk_extensions[terminal] = np.unique(patch[yy[outside], xx[outside]])
            landed.append((d.id, p, terminal, touched))
    # Canvas permits directly mated pins with no intervening wire pixels.
    for (id1, p, a, _), (id2, q, b, _) in combinations(landed, 2):
        if id1 == id2:
            continue
        dist = math.dist(p.xy, q.xy)
        if dist <= 0.8 or (
            dist <= max(1.5, 0.8 * width) and np.dot(p.direction, q.direction) < -0.7
        ):
            graph.add_edge(a, b)
        elif dist <= max(p.lead, q.lead) and min(p.lead, q.lead) > 0:
            # Overlapping collinear terminal leads can put the two nominal
            # pin tips in reverse order, inside each other's symbol masks.
            start, end = np.asarray(p.xy), np.asarray(q.xy)
            delta = end - start
            along = delta @ p.direction
            lateral = abs(delta @ np.array([-p.direction[1], p.direction[0]]))
            if (
                along < 0
                and lateral <= max(1, 0.55 * width)
                and np.dot(p.direction, q.direction) < -0.97
                and solid_line(ink, start, end)
            ):
                graph.add_edge(a, b)
    # Only a walk starting at a real terminal can assign a fragment to a net.
    # At undotted crossings the graph has two independent straight continuations.
    roots = {}
    for terminal in terminals.values():
        if terminal not in roots:
            reachable = nx.node_connected_component(graph, terminal)
            roots.update(dict.fromkeys(reachable, terminal))
    grouped = {}
    for ident, p, n, touched in landed:
        grouped.setdefault(roots[n], []).append((ident, p.name, touched))
    for root, members in grouped.items():
        if len(members) != 1:
            continue
        ident, name, touched = members[0]
        extensions = bulk_extensions.get(terminals[ident, name])
        if extensions is not None:
            touched = any(roots.get(int(fragment)) == root for fragment in extensions)
        if not touched:
            notes.append({"code": "open_pin", "component": ident, "pin": name})
    return terminals, roots, notes
