import colorsys
import json
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .detect import detect
from .raster import (
    foreground,
    include_faint_wires,
    pale_symbol_view,
    read_png,
    save_png,
    stroke_width,
)
from .symbols import assign_ids
from .wires import (
    attach_pins,
    bridge_gaps,
    mask_devices,
    mask_labelled_blocks,
    restore_dashes,
    split_junctions,
    wire_candidates,
)

MARKERS = {"port", "port-filled", "vdd-port", "ground"}
PIN_ORDER = {
    "nmos": ["D", "G", "S", "B"],
    "pmos": ["D", "G", "S", "B"],
    "npn": ["C", "B", "E"],
    "pnp": ["C", "B", "E"],
    "opamp": ["IN+", "IN-", "OUT", "VDD", "VSS"],
    "diode": ["A", "K"],
    "current-source": ["+", "-"],
    "voltage-source": ["+", "-"],
    **{
        k: ["1", "2"] for k in ("resistor", "capacitor", "inductor", "inductor-compact")
    },
}


def mos_bulk_connection(component, open_bulk):
    if component["kind"] not in ("nmos", "pmos"):
        return None
    nets = {p["name"]: p["net"] for p in component["pins"]}
    if not {"D", "G", "S"} <= nets.keys():
        return None
    if "B" not in nets:
        return {"net": nets["S"], "basis": "implicit_to_source"}
    if open_bulk:
        return {"net": nets["S"], "basis": "open_to_source"}
    return {"net": nets["B"], "basis": "wired"}


def netlist_pins(component, open_bulk=False):
    """Resolve the electrical MOS interface while retaining the observed pin geometry."""
    pins = component["pins"]
    bulk = component.get("bulk_connection") or mos_bulk_connection(component, open_bulk)
    if bulk is None:
        return pins
    by_name = {p["name"]: p for p in pins}
    return [by_name["D"], by_name["G"], by_name["S"], {"name": "B", "net": bulk["net"]}]


def open_bulk_ids(notes):
    return {
        n["component"] for n in notes if n["code"] == "open_pin" and n["pin"] == "B"
    }


def share_coincident_terminals(devices, terminals, notes):
    """Copies of one raster glyph access the same observed terminal locations."""
    copies = [
        (d, replace(d, id="", multiplicity=1))
        for d in devices
        for _ in range(d.multiplicity - 1)
    ]
    if copies:
        devices.extend(clone for _, clone in copies)
        assign_ids(devices)
        observed_notes = list(notes)
        for original, clone in copies:
            for pin in original.pins:
                terminals[clone.id, pin.name] = terminals[original.id, pin.name]
            notes.extend(
                {**n, "component": clone.id}
                for n in observed_notes
                if n.get("component") == original.id
            )


def assemble(devices, roots, terminals, events, notes):
    names = {}
    nets = defaultdict(list)
    components = []
    ports = []
    serial = 1
    open_bulks = open_bulk_ids(notes)
    for d in sorted(devices, key=lambda item: (item.bbox[1], item.bbox[0], item.id)):
        pins = []
        order = PIN_ORDER.get(d.kind, [p.name for p in d.pins])
        extra = {p.name for p in d.pins} - set(order)
        if extra:
            raise ValueError(
                f"{d.id}: unrecognized pin names {sorted(extra)} for {d.kind}"
            )
        for p in sorted(d.pins, key=lambda p: order.index(p.name)):
            root = roots[terminals[d.id, p.name]]
            if root not in names:
                names[root] = f"N{serial}"
                serial += 1
            net = names[root]
            nets[net].append({"component": d.id, "pin": p.name})
            pins.append(
                {
                    "name": p.name,
                    "xy": [round(float(v), 2) for v in p.xy],
                    "direction": [round(float(v), 4) for v in p.direction],
                    "net": net,
                }
            )
            if d.kind in MARKERS and net not in ports:
                ports.append(net)
        if d.ambiguous_ds:
            pin_nets = {p["name"]: p["net"] for p in pins}
            if pin_nets["D"] != pin_nets["S"]:
                notes.append(
                    {
                        "code": "ambiguous_mos_ds",
                        "component": d.id,
                        "alternative_nets": {"D": pin_nets["S"], "S": pin_nets["D"]},
                    }
                )
        component = {
            "id": d.id,
            "kind": d.kind,
            "bbox": [round(float(i), 2) for i in d.bbox],
            "rotation": d.rotation,
            "mirror_x": d.mirror_x,
            "score": d.score,
            "pins": pins,
        }
        bulk = mos_bulk_connection(component, d.id in open_bulks)
        if bulk is not None:
            component["bulk_connection"] = bulk
        components.append(component)
    active_events = []
    for event in events:
        involved = list(
            dict.fromkeys(names.get(roots.get(f)) for f in event["fragments"])
        )
        if any(net is not None for net in involved):
            entry = {"kind": event["kind"], "xy": event["xy"], "nets": involved}
            if "routing_detection" in event:
                entry["routing_detection"] = event["routing_detection"]
            if "evidence" in event:
                entry["evidence"] = event["evidence"]
            active_events.append(entry)
            if event["kind"] == "ambiguous":
                notes.append({"code": "ambiguous_junction", "xy": event["xy"]})
    if not devices:
        notes.append({"code": "no_components"})
    return {
        "components": components,
        "nets": dict(nets),
        "ports": ports,
        "junctions": active_events,
        "warnings": notes,
    }, names


def spice(report):
    lines = [
        "* PNG schematic extraction - structural SPICE subcircuit calls",
        "* Models describe the exported pin interfaces. Numeric values are not recovered.",
        ".subckt extracted" + "".join(" " + p for p in report["ports"]),
    ]
    signatures = {}
    open_bulks = open_bulk_ids(report.get("warnings", []))
    alternatives = {
        note["component"]: note["alternative_nets"]
        for note in report.get("warnings", [])
        if note["code"] == "ambiguous_mos_ds"
    }
    for d in report["components"]:
        if d["kind"] in MARKERS:
            continue
        pins = netlist_pins(d, d["id"] in open_bulks)
        model = re.sub(r"[^a-zA-Z0-9_]", "_", d["kind"]).upper()
        if d["kind"] in ("nmos", "pmos", "opamp"):
            model += str(len(pins))
        order = tuple(p["name"] for p in pins)
        if model in signatures and signatures[model] != order:
            raise ValueError(f"Inconsistent terminal order for {model}")
        signatures[model] = order
        if d["id"] in alternatives:
            other = alternatives[d["id"]]
            bulk = d.get("bulk_connection")
            alternative_bulk = (
                f" B={other['S']}" if bulk and bulk["basis"] != "wired" else ""
            )
            lines.append(
                f"* {d['id']} D/S unresolved from symmetric glyph. "
                f"Alternative D={other['D']} S={other['S']}{alternative_bulk}."
            )
        lines.append(" ".join(["X" + d["id"], *(p["net"] for p in pins), model]))
    lines += [".ends extracted", ""]
    lines.extend(
        "* " + model + " (" + " ".join(pins) + ")" for model, pins in signatures.items()
    )
    return "\n".join(lines) + "\n"


def overlay(gray, report, fragments, roots, names, clean, width):
    image = cv2.cvtColor((gray * 0.64 + 88).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    colors = {}
    for i, net in enumerate(report["nets"]):
        colors[net] = tuple(
            int(240 * c)
            for c in reversed(colorsys.hsv_to_rgb((i * 0.618) % 1, 0.92, 0.9))
        )
    palette = np.zeros((int(fragments.max()) + 1, 3), np.uint8)
    for i in range(1, len(palette)):
        net = names.get(roots.get(i))
        if net:
            palette[i] = colors[net]
    paint = palette[fragments]
    active = np.any(paint, axis=2)
    image[active] = paint[active]
    wires = np.full_like(image, 255)
    strokes = fragments != 0
    if active.any():
        # Restore the observed stroke width and junction centres from the nearest
        # fragment. An unvisited crossing arm keeps its own (empty) palette entry.
        distance, nearest = cv2.distanceTransformWithLabels(
            (~strokes).astype(np.uint8),
            cv2.DIST_L2,
            5,
            labelType=cv2.DIST_LABEL_CCOMP,
        )
        indices = np.zeros(int(nearest.max()) + 1, np.int32)
        indices[nearest[strokes]] = fragments[strokes]
        net_colors = palette[indices[nearest]]
        visible = (
            (clean != 0) & (distance <= max(4, 4 * width)) & net_colors.any(axis=2)
        )
        wires[visible] = net_colors[visible]
    for d in report["components"]:
        x, y, x1, y1 = (round(v) for v in d["bbox"])
        cv2.rectangle(image, (x, y), (x1, y1), (155, 100, 20), 1)
        cv2.putText(
            image,
            d["id"],
            (max(0, x), max(10, y - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 60, 10),
            1,
            cv2.LINE_AA,
        )
        for p in d["pins"]:
            cv2.circle(image, tuple(round(v) for v in p["xy"]), 3, colors[p["net"]], -1)
    event_colors = {
        "cross": (130, 0, 175),
        "gap-cross": (130, 0, 175),
        "overlaid-supply": (130, 0, 175),
        "supply-between-wires": (130, 0, 175),
        "dot": (30, 140, 40),
        "ambiguous": (0, 145, 255),
    }
    for e in report["junctions"]:
        xy = tuple(round(v) for v in e["xy"])
        if e["kind"] in event_colors:
            cv2.circle(image, xy, 5, event_colors[e["kind"]], 1)
    return image, wires


def extract(
    path,
    out,
    *,
    detections=None,
    weights=None,
    scale=None,
    threshold=0.80,
    width=None,
    kinds=None,
    yolo_conf=None,
    dashed_wires=True,
):
    path, out = Path(path), Path(out)
    gray = read_png(path)
    contrast, ink = foreground(gray)
    width = width or stroke_width(ink)
    wire_ink = include_faint_wires(contrast, ink, width)
    boosted = pale_symbol_view(contrast, ink, wire_ink, width)
    view = gray if boosted is None else 255 - boosted
    devices, ignore, backend = detect(
        view,
        contrast if boosted is None else boosted,
        width,
        detections,
        weights,
        scale,
        threshold,
        kinds,
        yolo_conf,
        allow_multiplicity=boosted is None,
    )
    if boosted is not None:
        backend["pale_ink_contrast_normalized"] = True
    ink = wire_ink
    clean, body = mask_devices(ink, devices, ignore, width)
    blocks = mask_labelled_blocks(clean, body, width)
    marks = backend.get("routing_detections", [])
    clean = wire_candidates(clean, devices, width, marks)
    dash_bridges = restore_dashes(clean, body, devices, width) if dashed_wires else []
    skeleton, degree, fragments, graph, events = split_junctions(
        clean,
        width,
        marks,
        source_ink=ink,
        drawing_scale=backend.get("pixels_per_drawing_unit"),
    )
    bridge_gaps(skeleton, degree, fragments, graph, body, width, events, marks)
    terminals, roots, notes = attach_pins(devices, fragments, graph, width, ink, events)
    share_coincident_terminals(devices, terminals, notes)
    report, names = assemble(devices, roots, terminals, events, notes)
    for box in blocks:
        report["warnings"].append({"code": "opaque_function_block", "bbox": box})
    report.update(
        {
            "image": path.name,
            "image_size": list(gray.shape[::-1]),
            "stroke_width": width,
            "detector": backend,
            "dashed_wires": dashed_wires,
            "dash_bridges": dash_bridges,
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp)
        (tmp / "connectivity.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (tmp / "circuit.cir").write_text(spice(report), encoding="utf-8")
        annotated, wires = overlay(gray, report, fragments, roots, names, clean, width)
        save_png(tmp / "overlay.png", annotated)
        save_png(tmp / "wires.png", wires)
        for f in tmp.iterdir():
            f.replace(out / f.name)
    return report
