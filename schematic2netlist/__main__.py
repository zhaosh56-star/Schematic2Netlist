import argparse
from pathlib import Path

from .circuit import extract
from .supplies import DEFAULT_NETLIST_PROFILE, NETLIST_PROFILES


def main():
    p = argparse.ArgumentParser(
        description="Recover component-pin connectivity from an Analog Canvas style PNG."
    )
    p.add_argument("png", type=Path)
    p.add_argument(
        "-o", "--out", type=Path, help="output directory; default results/<image stem>"
    )
    backend = p.add_mutually_exclusive_group()
    backend.add_argument(
        "--templates", action="store_true", help="use only the raster template detector"
    )
    backend.add_argument(
        "--detections",
        type=Path,
        help="predicted boxes/poses or explicit pin coordinates",
    )
    backend.add_argument(
        "--weights", type=Path, help="existing local Ultralytics detection weights"
    )
    p.add_argument(
        "--scale",
        type=float,
        help="template zoom in pixels per drawing unit (default: estimate)",
    )
    p.add_argument(
        "--threshold", type=float, default=0.80, help="template match cutoff"
    )
    p.add_argument(
        "--classes",
        nargs="+",
        help="restrict template recognition to listed symbol IDs",
    )
    p.add_argument(
        "--wire-width",
        type=float,
        help="typical conductor thickness in pixels (default: measure)",
    )
    p.add_argument(
        "--dashed-wires",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="trace electrically supported horizontal and vertical dashed wires (default: on)",
    )
    p.add_argument("--yolo-conf", type=float, default=None)
    p.add_argument(
        "--netlist-profile",
        choices=NETLIST_PROFILES,
        default=DEFAULT_NETLIST_PROFILE,
        help="electrical pin conventions for the output (default: %(default)s)",
    )
    for kind in ("nmos", "pmos"):
        p.add_argument(
            f"--{kind}-bulk-net",
            metavar="NET",
            help=f"project supply for a hidden {kind.upper()} body",
        )
    args = p.parse_args()
    if any(v is not None and not v > 0 for v in (args.scale, args.wire_width)):
        p.error("scale and wire width must be positive")
    if not (
        0 < args.threshold <= 1 and (args.yolo_conf is None or 0 < args.yolo_conf <= 1)
    ):
        p.error("confidence thresholds must be in (0, 1]")
    out = args.out or Path("results") / args.png.stem
    default_weights = (
        Path(__file__).resolve().parents[1] / "models" / "analog_canvas14.pt"
    )
    if (
        not (
            args.weights
            or args.detections
            or args.templates
            or args.classes
            or args.scale
            or args.threshold != 0.80
        )
        and default_weights.is_file()
    ):
        args.weights = default_weights
    try:
        result = extract(
            args.png,
            out,
            detections=args.detections,
            weights=args.weights,
            scale=args.scale,
            threshold=args.threshold,
            width=args.wire_width,
            kinds=args.classes,
            yolo_conf=args.yolo_conf,
            dashed_wires=args.dashed_wires,
            netlist_profile=args.netlist_profile,
            bulk_nets={
                k: n
                for k, n in (("nmos", args.nmos_bulk_net), ("pmos", args.pmos_bulk_net))
                if n is not None
            },
        )
    except (ValueError, OSError, KeyError) as exc:
        p.exit(2, f"Error: {exc}\n")
    print(
        f"{len(result['components'])} components/markers, {len(result['nets'])} nets, "
        f"{len(result['warnings'])} warnings -> {out.resolve()}"
    )


if __name__ == "__main__":
    main()
