"""Compare the partition of device pins into nets, independent of node numbering."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import networkx as nx

from .circuit import MARKERS, PIN_ORDER, netlist_pins


def _model(token):
    t = token.lower()
    for kind, names in {
        "nmos": ("nmos", "nfet", "nch"),
        "pmos": ("pmos", "pfet", "pch"),
        "npn": ("npn",),
        "pnp": ("pnp",),
    }.items():
        if any(word in t for word in names):
            return kind
    return re.sub(r"\d+$", "", t).replace("_", "-")


def reference_devices(path, subckt=None):
    return reference_devices_text(Path(path).read_text("utf-8-sig"), subckt)


def reference_devices_text(raw, subckt=None):
    raw = re.sub(r"\r?\n\s*\+\s*", " ", raw)
    lines = [line.split("$")[0].strip() for line in raw.splitlines()]
    blocks = [line.split()[1] for line in lines if line.lower().startswith(".subckt ")]
    if len(blocks) > 1 and subckt is None:
        raise ValueError("Select a single reference subcircuit with --subckt.")
    selected = (subckt or (blocks[0] if blocks else "")).lower()
    if selected and selected not in [b.lower() for b in blocks]:
        raise ValueError(f"Reference subcircuit not found: {selected}")
    active = not selected
    result = []
    basic = {
        "r": "resistor",
        "c": "capacitor",
        "l": "inductor",
        "v": "voltage-source",
        "i": "current-source",
        "d": "diode",
    }
    for line in lines:
        if not line or line[0] in "*;":
            continue
        tokens = line.split()
        lower = tokens[0].lower()
        if lower == ".subckt":
            active = tokens[1].lower() == selected
        if lower == ".ends":
            active = False
        if not active or lower.startswith("."):
            continue
        prefix = lower[0]
        if prefix in basic:
            kind = basic[prefix]
            nodes = tokens[1:3]
        elif prefix == "m":
            kind, nodes = _model(tokens[5]), tokens[1:5]
            if kind not in ("nmos", "pmos"):
                raise ValueError(f"Unknown MOS polarity in reference: {line}")
        elif prefix == "q":
            kind, nodes = _model(tokens[4]), tokens[1:4]
            if kind not in ("npn", "pnp") and len(tokens) > 5:
                kind, nodes = _model(tokens[5]), tokens[1:5]
        elif prefix == "x":
            head = []
            for t in tokens[1:]:
                if "=" in t or t.lower() == "params:":
                    break
                head.append(t)
            kind, nodes = _model(head[-1]), head[:-1]
        else:
            raise ValueError(f"Unsupported reference statement: {line}")
        order = PIN_ORDER.get(kind)
        if order is None or not (
            len(nodes) == len(order)
            or (kind in ("nmos", "pmos", "npn", "pnp", "opamp") and len(nodes) == 3)
        ):
            raise ValueError(f"Unknown pin interface in reference: {line}")
        result.append(
            {
                "id": tokens[0],
                "kind": kind,
                "pins": [{"name": p, "net": n.lower()} for p, n in zip(order, nodes)],
            }
        )
    return result


def _graph(devices, project_bulk):
    graph = nx.Graph()
    for d in devices:
        k = d["kind"]
        if k in MARKERS:
            continue
        ident = ("device", d["id"])
        graph.add_node(ident, color=("device", k))
        for p in d["pins"]:
            name = p["name"]
            if name == "B" and k in project_bulk:
                continue
            # The two ideal passive terminals are electrically interchangeable.
            role = (
                "terminal"
                if k in ("resistor", "capacitor", "inductor", "inductor-compact")
                else name
            )
            pin, net = ("pin", d["id"], name), ("net", p["net"])
            graph.add_node(pin, color=("pin", role))
            graph.add_node(net, color=("net",))
            graph.add_edges_from([(ident, pin), (pin, net)])
    return graph


def compare(actual, reference, visible_mos3=False):
    actual = [d for d in actual if d["kind"] not in MARKERS]
    omit = set()
    if visible_mos3:
        for k in ("nmos", "pmos"):
            pin_sets = [
                {p["name"] for p in d["pins"]} for d in actual if d["kind"] == k
            ]
            if pin_sets and all(s == {"D", "G", "S"} for s in pin_sets):
                omit.add(k)
    else:
        # Extraction reports carry the electrical bulk choice alongside the
        # physical pins. A parsed SPICE file already lists its actual interface.
        actual = [
            {**d, "pins": netlist_pins(d)}
            if "bulk_connection" in d or "implicit_pins" in d
            else d
            for d in actual
        ]
    a, b = _graph(actual, set()), _graph(reference, omit)
    counts = lambda ds: dict(sorted(Counter(d["kind"] for d in ds).items()))
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        a, b, node_match=lambda left, right: left["color"] == right["color"]
    )
    ok = bool(a) and matcher.is_isomorphic()
    return {
        "same_visible_connectivity": ok,
        "actual_devices": counts(actual),
        "reference_devices": counts(reference),
        "reference_bulk_projection": sorted(omit),
        "checked_pins": sum(1 for n in a if n[0] == "pin"),
        "device_mapping": (
            {n[1]: m[1] for n, m in matcher.mapping.items() if n[0] == "device"}
            if ok
            else {}
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actual", type=Path, help="extracted connectivity.json")
    p.add_argument("reference", type=Path, help="reference .cir or .spi")
    p.add_argument("--subckt")
    p.add_argument(
        "--visible-mos3",
        action="store_true",
        help="project reference bulk only for a wholly three-pin MOS class",
    )
    args = p.parse_args()
    try:
        report = json.loads(args.actual.read_text("utf-8"))
        result = compare(
            report["components"],
            reference_devices(args.reference, args.subckt),
            args.visible_mos3,
        )
    except (OSError, ValueError, KeyError, IndexError) as ex:
        p.exit(2, f"Comparison error: {ex}\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["same_visible_connectivity"] else 1)


if __name__ == "__main__":
    main()
