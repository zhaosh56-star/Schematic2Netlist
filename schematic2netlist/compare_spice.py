"""Compare two structural SPICE netlists with the release's BLISS graph scorer."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import igraph

from .compare import PIN_ORDER, _graph, _model, reference_devices_text


def _arguments(words):
    """Positional fields before a SPICE call's parameters."""
    args = []
    for token in words:
        if "=" in token or token == "params:":
            break
        args.append(token)
    return args


def _wrapper_card(call, definition):
    """Map a one-transistor PDK wrapper's formal ports to the actual call nets."""
    formals, cards = definition
    if len(cards) != 1 or cards[0][0][0] not in "xmq":
        raise ValueError(f"Unsupported hierarchical model in {call[0]}")
    device = _arguments(cards[0][1:])
    kind = _model(device[-1])
    if kind not in ("nmos", "pmos", "npn", "pnp"):
        raise ValueError(f"Unknown model inside wrapper: {device[-1]}")
    terminals = device[:-1]
    args = _arguments(call[1:])[:-1]
    if len(args) != len(formals) or len(set(formals)) != len(formals):
        raise ValueError(f"Invalid wrapper call interface: {call[0]}")
    # The three-pin BJT wrapper binds its optional substrate inside the model.
    visible = terminals[: len(formals)]
    complete = len(formals) == len(terminals) == len(PIN_ORDER[kind])
    bjt3 = kind in ("npn", "pnp") and len(formals) == 3 and len(terminals) in (3, 4)
    if not (complete or bjt3) or set(visible) != set(formals):
        raise ValueError(f"Unsupported internal pin mapping: {call[0]}")
    by_formal = dict(zip(formals, args, strict=True))
    return [call[0], *(by_formal[p] for p in visible), kind]


def parse_netlist(text, subckt=None):
    """Read structural X cards or the top cell of an Analog Canvas Abstract export."""
    blocks, flat = {}, []
    active = None
    for line in re.sub(r"\r?\n\s*\+\s*", " ", text.lstrip("\ufeff")).splitlines():
        words = re.split(r"[$;]", line, maxsplit=1)[0].lower().split()
        if not words or words[0].startswith("*"):
            continue
        if words[0] == ".subckt":
            if len(words) < 2 or active is not None or words[1] in blocks:
                raise ValueError("Invalid or duplicate .subckt declaration")
            active = words[1]
            blocks[active] = (_arguments(words[2:]), [])
        elif words[0] == ".ends":
            if active is None or (len(words) > 1 and words[1] != active):
                raise ValueError("Unmatched .ends")
            active = None
        elif not words[0].startswith("."):
            (flat if active is None else blocks[active][1]).append(words)
    if active is not None:
        raise ValueError(f"Missing .ends for {active}")
    if subckt is not None:
        if subckt.lower() not in blocks:
            raise ValueError(f"Subcircuit not found: {subckt}")
        cards = blocks[subckt.lower()][1]
    elif flat:
        cards = flat
    elif blocks:
        called = {
            args[-1]
            for _, body in blocks.values()
            for w in body
            if w[0].startswith("x") and (args := _arguments(w[1:]))
        }
        roots = blocks.keys() - called
        if len(roots) != 1:
            raise ValueError("Choose the top subcircuit explicitly")
        cards = blocks[roots.pop()][1]
    else:
        cards = flat
    if not cards or len({w[0] for w in cards}) != len(cards):
        raise ValueError("Empty circuit or duplicate instance identifier")
    normalized = []
    for words in cards:
        if words[0].startswith("x"):
            args = _arguments(words[1:])
            if not args:
                raise ValueError(f"Missing model in {words[0]}")
            if args[-1] in blocks:
                words = _wrapper_card(words, blocks[args[-1]])
        normalized.append(" ".join(words))
    devices = reference_devices_text("\n".join(normalized))
    for device in devices:
        if device["kind"] == "inductor-compact":
            device["kind"] = "inductor"
    return devices


def equivalent(actual, reference):
    graphs = [_graph(items, set()) for items in (actual, reference)]
    palette = {}
    packed = []
    for g in graphs:
        nodes = list(g)
        indices = {v: i for i, v in enumerate(nodes)}
        colors = [palette.setdefault(g.nodes[v]["color"], len(palette)) for v in nodes]
        edges = [(indices[u], indices[v]) for u, v in g.edges]
        packed.append(
            (igraph.Graph(n=len(nodes), edges=edges, directed=False), nodes, colors)
        )
    (a, ids_a, colors_a), (b, ids_b, colors_b) = packed
    same, mapping, _ = a.isomorphic_bliss(
        b, color1=colors_a, color2=colors_b, return_mapping_12=True
    )
    if not same:
        return False
    valid = (
        len(mapping) == len(ids_a) == len(ids_b)
        and set(mapping) == set(range(len(ids_b)))
        and a.ecount() == b.ecount()
        and all(colors_a[i] == colors_b[j] for i, j in enumerate(mapping))
        and all(
            graphs[1].has_edge(ids_b[mapping[i]], ids_b[mapping[j]])
            for i, j in a.get_edgelist()
        )
    )
    if not valid:
        raise RuntimeError(
            "Graph equivalence did not provide a complete pin- and edge-preserving bijection"
        )
    return True


def verdict(actual, reference):
    if Counter(d["kind"] for d in actual) != Counter(d["kind"] for d in reference):
        return "device_inventory"

    def interfaces(devices):
        return Counter(
            (d["kind"], frozenset(p["name"] for p in d["pins"])) for d in devices
        )

    if interfaces(actual) != interfaces(reference):
        return "pin_interface"
    return "exact" if equivalent(actual, reference) else "wiring"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path, help="exported SPICE netlist")
    parser.add_argument("reference", type=Path, help="reference SPICE netlist")
    parser.add_argument("--actual-subckt", help="select a subcircuit from the export")
    parser.add_argument("--reference-subckt", help="select a reference subcircuit")
    args = parser.parse_args()
    try:
        actual = parse_netlist(args.actual.read_text("utf-8-sig"), args.actual_subckt)
        reference = parse_netlist(
            args.reference.read_text("utf-8-sig"), args.reference_subckt
        )
        status = verdict(actual, reference)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.exit(2, f"Comparison error: {exc}\n")
    print(
        json.dumps(
            {
                "equivalent": status == "exact",
                "status": status,
                "actual_devices": len(actual),
                "reference_devices": len(reference),
            },
            indent=2,
        )
    )
    return 0 if status == "exact" else 1


if __name__ == "__main__":
    raise SystemExit(main())
