"""Compare two structural SPICE netlists with the release's BLISS graph scorer."""

import argparse
import json
from pathlib import Path

import igraph

from .compare import _graph, reference_devices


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path, help="exported SPICE netlist")
    parser.add_argument("reference", type=Path, help="reference SPICE netlist")
    parser.add_argument("--actual-subckt", help="select a subcircuit from the export")
    parser.add_argument("--reference-subckt", help="select a reference subcircuit")
    args = parser.parse_args()
    try:
        actual = reference_devices(args.actual, args.actual_subckt)
        reference = reference_devices(args.reference, args.reference_subckt)
        for device in (*actual, *reference):
            if device["kind"] == "inductor-compact":
                device["kind"] = "inductor"
        same = equivalent(actual, reference)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.exit(2, f"Comparison error: {exc}\n")
    print(json.dumps({
        "equivalent": same,
        "actual_devices": len(actual),
        "reference_devices": len(reference),
    }, indent=2))
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
