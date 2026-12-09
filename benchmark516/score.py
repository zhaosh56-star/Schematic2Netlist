"""Score two methods against the same 516 official .cir files, paired by image."""

import argparse
import csv
import io
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import BadZipFile

from schematic2netlist.compare_spice import parse_netlist, verdict

from .data import (
    BASELINE,
    DATASET,
    INPUTS_SHA,
    MANIFEST_SHA,
    Files,
    atomic_write,
    sha,
    write_json,
)

BASELINE_SHA = "6d22774c339a9b28463dfef8015caf90e5615b88a592169ecec8a2ce2576b1a4"


def predict_status(files, row, target, receipts):
    ident = row["id"]
    try:
        if receipts:
            receipt = json.loads(files.read(f"records/{ident}.json"))
            if (receipt["id"], receipt["png_sha256"]) != (ident, row["png_sha256"]):
                raise ValueError("Prediction receipt is for a different input")
            if receipt["status"] in ("invalid_output", "request_error"):
                return receipt["status"], receipt.get("error", "")
            if receipt["status"] != "ok":
                raise ValueError("Unknown prediction receipt status")
            cir = files.checked(f"{ident}.cir", receipt["netlist_sha256"])
        else:
            try:
                cir = files.read(f"{ident}.cir")
            except FileNotFoundError:
                cir = files.read(f"{ident}/circuit.cir")
        actual = parse_netlist(cir.decode("utf-8-sig"))
    except FileNotFoundError:
        return "missing", ""
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return "invalid_output", str(exc)
    return verdict(actual, target), ""


def has_receipts(files):
    try:
        config = json.loads(files.read("run.json"))
    except FileNotFoundError:
        return False
    if config.get("inputs_sha256") != INPUTS_SHA:
        raise ValueError(f"Wrong input roster in {files.path}/run.json")
    return True


def summarize(rows, methods):
    def count(items, method):
        statuses = Counter(r[method] for r in items)
        return {
            "exact": statuses["exact"],
            "total": len(items),
            "accuracy_percent": round(100 * statuses["exact"] / len(items), 4),
            "statuses": dict(sorted(statuses.items())),
        }

    groups = sorted({r["cohort"] for r in rows})
    summary = {
        "reference_manifest_sha256": MANIFEST_SHA,
        "methods": {m: count(rows, m) for m in methods},
        "by_cohort": {
            g: {m: count([r for r in rows if r["cohort"] == g], m) for m in methods}
            for g in groups
        },
    }
    if "model" in methods:
        paired = Counter((r["yolo"] == "exact", r["model"] == "exact") for r in rows)
        summary["paired"] = {
            "both_exact": paired[True, True],
            "yolo_only": paired[True, False],
            "model_only": paired[False, True],
            "neither": paired[False, False],
        }
    return summary


def score(dataset, baseline, predictions, output):
    if (
        baseline.resolve() == BASELINE.resolve()
        and sha(baseline.read_bytes()) != BASELINE_SHA
    ):
        raise ValueError("Archived YOLO predictions changed")
    with ExitStack() as stack:
        gt = stack.enter_context(Files(dataset))
        methods = {"yolo": stack.enter_context(Files(baseline))}
        if predictions is not None:
            methods["model"] = stack.enter_context(Files(predictions))
        receipts = {name: has_receipts(files) for name, files in methods.items()}
        rows = []
        for entry in gt.roster(references=True):
            text = gt.checked(entry["abstract"], entry["abstract_sha256"]).decode(
                "utf-8-sig"
            )
            target = parse_netlist(text)
            record = {
                "id": entry["id"],
                "cohort": entry["cohort"],
                "size": entry["size"],
            }
            for name, files in methods.items():
                record[name], record[name + "_detail"] = predict_status(
                    files, entry, target, receipts[name]
                )
            rows.append(record)
    summary = summarize(rows, methods)
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(output / "cases.csv", table.getvalue().encode("utf-8"))
    write_json(output / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=Path,
        default=DATASET,
        help="Frozen 516 ZIP or extracted directory",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=BASELINE,
        help="YOLO predictions ZIP or directory",
    )
    p.add_argument(
        "--predictions",
        type=Path,
        help="Model run directory, or external <id>.cir files in a ZIP/directory",
    )
    p.add_argument("--output", type=Path, default=Path("results/comparison516"))
    args = p.parse_args()
    try:
        summary = score(args.dataset, args.baseline, args.predictions, args.output)
    except (OSError, ValueError, BadZipFile, IndexError) as error:
        p.exit(2, f"Scoring error: {error}\n")
    for method, r in summary["methods"].items():
        print(f"{method}: {r['exact']}/{r['total']} ({r['accuracy_percent']:.2f}%)")
    if "paired" in summary:
        print("Paired:", json.dumps(summary["paired"]))
    print(f"Per-image verdicts and summary: {args.output}")


if __name__ == "__main__":
    main()
