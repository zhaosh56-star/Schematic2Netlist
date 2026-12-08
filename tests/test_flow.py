import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from schematic2netlist.circuit import assemble, extract, spice
from schematic2netlist.compare import compare, reference_devices
from schematic2netlist.detect import detect
from schematic2netlist.raster import foreground, read_png, save_png, stroke_width
from schematic2netlist.symbols import catalog, device_from_box
from schematic2netlist.wires import restore_dashes

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class WireTests(unittest.TestCase):
    def fixture(self, mode, halo=False, dashed_wires=False, routing=(), width=None):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            img = np.full((190, 190), 255, np.uint8)

            def line(a, b):
                cv2.line(img, a, b, 0, 3)

            ends = {
                "W": ((20, 95), (1, 0)),
                "E": ((170, 95), (-1, 0)),
                "N": ((95, 20), (0, 1)),
                "S": ((95, 170), (0, -1)),
            }
            if mode == "elbow":
                ends.pop("E")
                ends.pop("N")
                line((20, 95), (95, 95))
                line((95, 95), (95, 170))
            elif mode == "tee":
                ends.pop("N")
                line((20, 95), (170, 95))
                line((95, 95), (95, 170))
            elif mode in ("gap", "wide-gap"):
                half = 13 if mode == "gap" else 28
                line((20, 95), (95 - half, 95))
                line((95 + half, 95), (170, 95))
                line((95, 20), (95, 170))
            elif mode == "hop":
                line((20, 95), (83, 95))
                line((107, 95), (170, 95))
                cv2.ellipse(img, (95, 95), (12, 10), 0, 180, 360, 0, 3)
                line((95, 20), (95, 75))
                line((95, 107), (95, 170))
            elif mode == "break":
                ends.pop("N")
                ends.pop("S")
                line((20, 95), (87, 95))
                line((103, 95), (170, 95))
            elif mode in ("dashes", "dashed-cross"):
                ends.pop("N")
                ends.pop("S")
                if mode == "dashed-cross":
                    ends.update(N=((91, 20), (0, 1)), S=((91, 170), (0, -1)))
                    line((91, 20), (91, 170))
                for a, b in [
                    (20, 45),
                    *((x, x + 5) for x in range(52, 140, 12)),
                    (148, 170),
                ]:
                    cv2.rectangle(img, (a, 94), (b, 96), 0, -1)
            elif mode in ("dashed-tee", "dashed-border"):
                ends = {}
                for x, top, bottom in ((32, "A", "B"), (157, "C", "D")):
                    ends[top] = ((x, 20), (0, 1))
                    ends[bottom] = ((x, 170), (0, -1))
                    line((x, 20), (x, 170))
                starts = (
                    range(32, 153, 12) if mode == "dashed-tee" else range(8, 180, 12)
                )
                for x in starts:
                    cv2.rectangle(img, (x, 94), (x + 5, 96), 0, -1)
            elif mode == "shallow":
                ends = {
                    "A": ((20, 65), (1, 0)),
                    "B": ((170, 125), (-1, 0)),
                    "C": ((20, 125), (1, 0)),
                    "D": ((170, 65), (-1, 0)),
                }
                line((20, 65), (170, 125))
                line((20, 125), (170, 65))
            elif mode == "offset-tees":
                ends["W"] = ((20, 90), (1, 0))
                ends["E"] = ((170, 100), (-1, 0))
                line((95, 20), (95, 170))
                line((20, 90), (95, 90))
                line((95, 100), (170, 100))
            elif mode.startswith("diagonal"):
                ends = {
                    "W": ((26, 26), (1, 1)),
                    "E": ((164, 164), (-1, -1)),
                    "N": ((164, 26), (-1, 1)),
                    "S": ((26, 164), (1, -1)),
                }
                line((26, 26), (164, 164))
                line((164, 26), (26, 164))
                if mode == "diagonal-dot":
                    cv2.circle(img, (95, 95), 10, 0, -1)
            else:
                line((20, 95), (170, 95))
                line((95, 20), (95, 170))
                if mode == "dot":
                    cv2.circle(img, (95, 95), 10, 0, -1)
            rows = []
            for name, ((x, y), (dx, dy)) in ends.items():
                bx, by = x - 5 * dx, y - 5 * dy
                b = [bx - 5, by - 5, bx + 5, by + 5]
                cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), 0, 2)
                rows.append(
                    {
                        "id": name,
                        "kind": "probe",
                        "bbox": b,
                        "pins": {"P": {"xy": [x, y], "direction": [dx, dy]}},
                    }
                )
            if halo:
                img = cv2.GaussianBlur(img, (3, 3), 0.65)
            save_png(folder / "w.png", img)
            (folder / "boxes.json").write_text(
                json.dumps({"image_size": [190, 190], "detections": [*rows, *routing]})
            )
            out = extract(
                folder / "w.png",
                folder / "out",
                detections=folder / "boxes.json",
                dashed_wires=dashed_wires,
                width=width,
            )
            grouped = {
                frozenset(member["component"] for member in items)
                for items in out["nets"].values()
            }
            self.assertEqual(len(out["components"]), len(ends))
            return grouped, [e["kind"] for e in out["junctions"]], out["warnings"]

    def test_plain_x(self):
        parts, kinds, notes = self.fixture("cross", halo=True)
        self.assertEqual(parts, {frozenset("WE"), frozenset("NS")})
        self.assertIn("cross", kinds)
        self.assertEqual(notes, [])

    def test_dotted_x(self):
        parts, kinds, _ = self.fixture("dot")
        self.assertEqual(parts, {frozenset("WENS")})
        self.assertIn("dot", kinds)

    def test_detector_classes_control_connectivity_at_same_crossing(self):
        common = {"bbox": [83, 83, 107, 107], "score": 0.94}
        joined, kinds, _ = self.fixture(
            "cross", routing=[{**common, "kind": "junction_dot"}]
        )
        self.assertEqual(joined, {frozenset("WENS")})
        self.assertIn("dot", kinds)
        separate, kinds, _ = self.fixture(
            "dot", routing=[{**common, "kind": "crossover"}]
        )
        self.assertEqual(separate, {frozenset("WE"), frozenset("NS")})
        self.assertIn("cross", kinds)
        tee, _, _ = self.fixture("tee", routing=[{**common, "kind": "crossover"}])
        self.assertEqual(tee, {frozenset("WES")})

    def test_wide_gap_cross_requires_transverse_wire_and_detection(self):
        hint = [{"kind": "crossover", "bbox": [62, 72, 128, 118]}]
        self.assertNotIn("gap-cross", self.fixture("wide-gap")[1])
        groups, kinds, _ = self.fixture("wide-gap", routing=hint)
        self.assertEqual(groups, {frozenset("WE"), frozenset("NS")})
        self.assertIn("gap-cross", kinds)
        self.assertEqual(
            self.fixture("break", routing=hint)[0], {frozenset("W"), frozenset("E")}
        )

    def test_gap(self):
        parts, kinds, _ = self.fixture("gap")
        self.assertEqual(parts, {frozenset("WE"), frozenset("NS")})
        self.assertIn("gap-cross", kinds)

    def test_hop(self):
        parts, kinds, _ = self.fixture("hop")
        self.assertEqual(parts, {frozenset("WE"), frozenset("NS")})
        self.assertIn("gap-cross", kinds)

    def test_tee_and_elbow(self):
        self.assertEqual(self.fixture("tee")[0], {frozenset("WES")})
        self.assertEqual(self.fixture("elbow")[0], {frozenset("WS")})

    def test_empty_gap_is_open(self):
        self.assertEqual(self.fixture("break")[0], {frozenset("W"), frozenset("E")})

    def test_diagonal_cross_and_dot(self):
        self.assertEqual(
            self.fixture("diagonal")[0], {frozenset("WE"), frozenset("NS")}
        )
        self.assertEqual(self.fixture("diagonal-dot")[0], {frozenset("WENS")})

    def test_only_repeated_dashes_can_be_restored(self):
        self.assertEqual(self.fixture("dashes")[0], {frozenset("W"), frozenset("E")})
        self.assertEqual(
            self.fixture("dashes", dashed_wires=True)[0], {frozenset("WE")}
        )
        self.assertEqual(
            self.fixture("break", dashed_wires=True)[0],
            {frozenset("W"), frozenset("E")},
        )

    def test_shallow_crossing_mark_spans_two_skeleton_forks(self):
        cross = {"kind": "crossover", "bbox": [82, 82, 108, 107]}
        group, events, _ = self.fixture("shallow", routing=[cross], width=3)
        self.assertEqual(group, {frozenset("AB"), frozenset("CD")})
        self.assertEqual(events, ["cross"])
        dot = {"kind": "junction_dot", "bbox": [88, 92, 94, 98]}
        joined, events, _ = self.fixture("shallow", routing=[cross, dot], width=3)
        self.assertEqual(joined, {frozenset("ABCD")})
        self.assertIn("dot", events)
        tees, _, _ = self.fixture("offset-tees", routing=[cross], width=3)
        self.assertEqual(tees, {frozenset("WENS")})

    def test_trace_distinguishes_dashed_crossings_branches_and_borders(self):
        for mode, expected in [
            ("dashed-cross", {"WE", "NS"}),
            ("dashed-tee", {"ABCD"}),
            ("dashed-border", {"AB", "CD"}),
        ]:
            with self.subTest(mode=mode):
                group, _, _ = self.fixture(mode, dashed_wires=True, width=3)
                self.assertEqual(group, {frozenset(names) for names in expected})

    def test_open_dash_train_is_followed_from_its_solid_pin_lead(self):
        ink = np.zeros((60, 132), np.uint8)
        cv2.rectangle(ink, (8, 19), (33, 21), 255, -1)
        for x in range(40, 108, 12):
            for y in (20, 40):
                cv2.rectangle(ink, (x, y - 1), (x + 5, y + 1), 255, -1)
        device = SimpleNamespace(pins=[SimpleNamespace(xy=(8, 20))])
        restore_dashes(ink, np.zeros_like(ink), [device], 3)
        self.assertTrue(ink[20, 8:106].all())
        self.assertEqual(ink[40, 48], 0)

    def test_pin_trace_recovers_floating_middle_segment_and_hides_unreached_ink(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            gray = np.full((100, 150), 255, np.uint8)
            for a, b in ((10, 40), (58, 79), (97, 136)):
                cv2.line(gray, (a, 48), (b, 48), 0, 3)
            for x in (49, 88):
                cv2.line(gray, (x, 19), (x, 80), 0, 3)
            cv2.putText(gray, "R", (62, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
            probes = [
                {
                    "id": name,
                    "kind": "probe",
                    "bbox": [x - 1, 46, x + 1, 50],
                    "pins": {"P": {"xy": [x, 48], "direction": [dx, 0]}},
                }
                for name, x, dx in [("W", 10, 1), ("E", 136, -1)]
            ]
            save_png(folder / "image.png", gray)
            boxes = folder / "boxes.json"
            boxes.write_text(
                json.dumps({"image_size": [150, 100], "detections": probes})
            )
            report = extract(folder / "image.png", folder, detections=boxes, width=3)
            self.assertEqual(len(report["nets"]), 1)
            self.assertEqual(
                [e["kind"] for e in report["junctions"]], ["gap-cross"] * 2
            )
            wires = read_png(folder / "wires.png")
            self.assertLess(wires[48, 69], 255)
            self.assertTrue((wires[60:72, 60:74] == 255).all())
            self.assertEqual(wires[25, 49], 255)

    def test_disconnected_supply_symbols_merge_by_polarity_and_signal_ports_stay_separate(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            img = np.full((70, 430), 255, np.uint8)
            detections = []
            kinds = ["ground", "ground", "vdd-port", "vdd-port", "port", "port"]
            for n, kind in enumerate(kinds):
                x = 30 + 70 * n
                cv2.line(img, (x, 10), (x, 40), 0, 2)
                cv2.rectangle(img, (x - 6, 40), (x + 6, 46), 0, -1)
                cv2.putText(img, "A", (x + 8, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1)
                detections.append(
                    {
                        "kind": kind,
                        "id": f"G{n}",
                        "bbox": [x - 6, 40, x + 6, 46],
                        "pins": {"0": {"xy": [x, 40], "direction": [0, -1]}},
                    }
                )
            save_png(path / "input.png", img)
            (path / "pred.json").write_text(
                json.dumps({"image_size": [430, 70], "detections": detections})
            )
            report = extract(
                path / "input.png", path / "out", detections=path / "pred.json"
            )
            nets = [d["pins"][0]["net"] for d in report["components"]]
            self.assertEqual(nets[:4], ["VSS", "VSS", "VEE", "VEE"])
            self.assertEqual(len(set(nets)), 4)
            self.assertEqual(set(report["ports"]), set(nets))

    def test_physical_supply_short_propagates_to_other_markers_and_implicit_bulks(self):
        devices, terminals, roots = [], {}, {}
        for ident, kind, connections in (
            ("G1", "ground", {"0": 1}),
            ("V1", "vdd-port", {"P": 1}),
            ("V2", "vdd-port", {"P": 2}),
            ("M1", "pmos", {"D": 3, "G": 4, "S": 5}),
        ):
            pins = []
            for name, root in connections.items():
                pins.append(SimpleNamespace(name=name, xy=(0, 0), direction=(0, 1)))
                terminals[ident, name] = root
                roots[root] = root
            devices.append(
                SimpleNamespace(
                    id=ident,
                    kind=kind,
                    pins=pins,
                    bbox=(0, 0, 10, 10),
                    ambiguous_ds=False,
                    rotation=0,
                    mirror_x=False,
                    score=1,
                )
            )
        report, names = assemble(devices, roots, terminals, [], [])
        self.assertEqual(names[1], names[2])
        self.assertEqual(report["ports"], [names[1]])
        self.assertIn({"code": "shorted_supply_markers"}, report["warnings"])
        mos = next(d for d in report["components"] if d["id"] == "M1")
        self.assertEqual(mos["bulk_connection"]["net"], names[1])
        del mos["bulk_connection"]
        self.assertIn(f" {names[1]} PMOS4", spice(report))

    def test_empty_png_and_wrong_container(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            save_png(path / "empty.png", np.full((70, 140), 255, np.uint8))
            result = extract(
                path / "empty.png", path / "out", scale=1, kinds=["resistor"]
            )
            self.assertEqual(result["warnings"], [{"code": "no_components"}])
            (path / "vector.png").write_text("<svg/>")
            with self.assertRaisesRegex(ValueError, "PNG"):
                extract(path / "vector.png", path / "out")


class DetectorTests(unittest.TestCase):
    def test_weights_adapter_maps_one_ultralytics_box(self):
        boxes = json.loads(
            (EXAMPLES / "differential_pair.detections.json").read_text()
        )["detections"]
        truth = next(d for d in boxes if d["kind"] == "nmos")
        box = SimpleNamespace(
            cls=np.array([0]), conf=np.array([0.96]), xyxy=np.array([truth["bbox"]])
        )
        yolo = Mock()
        dot = SimpleNamespace(
            cls=np.array([17]),
            conf=np.array([0.9]),
            xyxy=np.array([[91, 91, 110, 110]]),
        )
        cross = SimpleNamespace(
            cls=np.array([16]), conf=np.array([0.8]), xyxy=np.array([[19, 19, 38, 38]])
        )
        yolo.return_value.predict.return_value = [
            SimpleNamespace(
                boxes=[box, dot, cross],
                names={0: "NMOS", 16: "crossover", 17: "junction_dot"},
            )
        ]
        gray = read_png(EXAMPLES / "differential_pair.png")
        contrast, ink = foreground(gray)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=yolo)),
        ):
            weights = Path(tmp) / "detector.pt"
            weights.touch()
            devices, _, info = detect(
                gray, contrast, stroke_width(ink), weights=weights
            )
        yolo.assert_called_once_with(str(weights))
        self.assertEqual(info["backend"], "yolo")
        self.assertEqual(
            [m["kind"] for m in info["routing_detections"]],
            ["junction_dot", "crossover"],
        )
        self.assertEqual(len(devices), 1)
        self.assertEqual((devices[0].id, devices[0].kind), ("M1", "nmos"))
        self.assertEqual([p.name for p in devices[0].pins], ["D", "G", "S"])

    def test_bbox_pose_maps_named_pins(self):
        flat = np.zeros((240, 250), np.uint8)
        a = device_from_box(
            {
                "kind": "nmos",
                "bbox": [80, 80, 160, 140],
                "rotation": 90,
                "mirror_x": True,
            },
            flat,
        )
        dirs = {p.name: p.direction for p in a.pins}
        self.assertEqual(dirs["D"], (-1, 0))
        self.assertEqual(dirs["G"], (0, -1))
        self.assertEqual(dirs["S"], (1, 0))

    def test_explicit_fourth_body_pin(self):
        flat = np.zeros((128, 128), np.uint8)
        d = device_from_box(
            {
                "kind": "pmos",
                "bbox": [20, 20, 94, 94],
                "rotation": 0,
                "mirror_x": False,
                "pin_count": 4,
            },
            flat,
        )
        self.assertEqual([p.name for p in d.pins], ["D", "G", "S", "B"])

    @staticmethod
    def bulk_fixture(folder, kind, rotation, mirror, mode):
        pad = 50
        count = 3 if mode == "three_pins" else 4
        pose = next(
            p
            for p in catalog()[kind]
            if len(p.pins) == count and p.rotation == rotation and p.mirror_x == mirror
        )
        ink = np.pad(pose.ink, pad)
        x, y, w, h = pose.ink_box
        boxes = [
            {
                "id": "M1",
                "kind": kind,
                "pin_count": count,
                "bbox": [x + pad, y + pad, x + w + pad, y + h + pad],
                "rotation": rotation,
                "mirror_x": mirror,
            }
        ]
        if count == 4:
            pin = next(p for p in pose.pins if p.name == "B")
            tip = np.array(pin.xy) + pad
            axis = np.array(pin.direction)
            end = tip + 32 * axis
            start = tip
            if mode == "dangling_bend":
                end = tip + 32 * np.array([-axis[1], axis[0]])
            if mode == "gap":
                start = tip + 12 * axis
            if mode in ("wire_to_port", "dangling_bend", "gap"):
                cv2.line(
                    ink,
                    tuple(np.rint(start).astype(int)),
                    tuple(np.rint(end).astype(int)),
                    255,
                    3,
                )
            if mode in ("wire_to_port", "direct_to_port"):
                contact = end if mode == "wire_to_port" else tip
                cx, cy = contact + 4 * axis
                boxes.append(
                    {
                        "id": "P1",
                        "kind": "port",
                        "bbox": [cx - 4, cy - 4, cx + 4, cy + 4],
                        "pins": {
                            "P": {"xy": contact.tolist(), "direction": (-axis).tolist()}
                        },
                    }
                )
        png, predictions = folder / "mos.png", folder / "boxes.json"
        save_png(png, 255 - ink)
        predictions.write_text(
            json.dumps({"image_size": list(ink.shape[::-1]), "detections": boxes})
        )
        return extract(png, folder, detections=predictions)

    def test_mos_bulk_export_from_raster(self):
        cases = {
            "three_pins": "implicit_to_supply",
            "bare_tip": "open_to_source",
            "gap": "open_to_source",
            "wire_to_port": "wired",
            "direct_to_port": "wired",
            "dangling_bend": "wired",
        }
        for kind, rotation, mirror in (("nmos", 0, False), ("pmos", 90, True)):
            for mode, expected in cases.items():
                with (
                    self.subTest(kind=kind, mode=mode),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    folder = Path(temp)
                    report = self.bulk_fixture(folder, kind, rotation, mirror, mode)
                    mos = next(d for d in report["components"] if d["id"] == "M1")
                    physical = {p["name"]: p["net"] for p in mos["pins"]}
                    self.assertEqual(len(physical), 3 if mode == "three_pins" else 4)
                    exported = reference_devices(folder / "circuit.cir")
                    pins = {p["name"]: p["net"] for p in exported[0]["pins"]}
                    self.assertEqual(list(pins), ["D", "G", "S", "B"])
                    if mode == "three_pins":
                        want = "VSS" if kind == "nmos" else "VDD"
                        self.assertIn(want, report["ports"])
                        self.assertIn(want, report["nets"])
                        self.assertNotEqual(pins["S"], want.lower())
                    else:
                        want = physical["B"] if expected == "wired" else physical["S"]
                    self.assertEqual(
                        mos["bulk_connection"], {"net": want, "basis": expected}
                    )
                    self.assertEqual(pins["B"], want.lower())
                    self.assertTrue(
                        compare(report["components"], exported)[
                            "same_visible_connectivity"
                        ]
                    )
                    if expected == "wired":
                        self.assertNotEqual(pins["B"], pins["S"])
                    if mode in ("wire_to_port", "direct_to_port"):
                        port = next(d for d in report["components"] if d["id"] == "P1")
                        self.assertEqual(port["pins"][0]["net"], want)
                    # Re-export an older report containing only the original physical pins.
                    del mos["bulk_connection"]
                    expected_nodes = [pins[n].upper() for n in ("D", "G", "S", "B")]
                    line = " ".join(["XM1", *expected_nodes, kind.upper() + "4"])
                    self.assertIn(line, spice(report))
                    if mode == "three_pins":
                        self.assertIn(
                            ".subckt extracted " + want + "\n",
                            spice({**report, "ports": []}),
                        )

    def test_boxes_only_preserve_topology_in_all_eight_poses(self):
        gray = read_png(EXAMPLES / "differential_pair.png")
        labels = json.loads(
            (EXAMPLES / "differential_pair.detections.json").read_text()
        )
        reference = reference_devices(EXAMPLES / "differential_pair.reference.cir")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for turns in range(4):
                for mirror in (False, True):
                    raster = np.rot90(gray, -turns)
                    if mirror:
                        raster = np.fliplr(raster)
                    boxes = []
                    for item in labels["detections"]:
                        left, top, right, bottom = item["bbox"]
                        h, w = gray.shape
                        for _ in range(turns):
                            left, top, right, bottom = h - bottom, left, h - top, right
                            h, w = w, h
                        if mirror:
                            left, right = w - right, w - left
                        boxes.append(
                            {"kind": item["kind"], "bbox": [left, top, right, bottom]}
                        )
                    png, predictions = folder / "circuit.png", folder / "boxes.json"
                    save_png(png, raster)
                    predictions.write_text(
                        json.dumps(
                            {
                                "image_size": list(raster.shape[::-1]),
                                "detections": boxes,
                            }
                        )
                    )
                    with self.subTest(turns=turns, mirror=mirror):
                        result = extract(png, folder, detections=predictions)
                        self.assertTrue(
                            compare(result["components"], reference, True)[
                                "same_visible_connectivity"
                            ]
                        )

    def test_symmetric_mos_reports_reversed_ds_only_without_resolving_evidence(self):
        for kind in ("nmos", "pmos"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                pose = next(
                    p
                    for p in catalog()[kind]
                    if len(p.pins) == 4 and p.rotation == 90 and not p.mirror_x
                )
                contrast = np.pad(pose.ink, 24)
                x, y, w, h = pose.ink_box
                box = {
                    "kind": kind,
                    "id": "M1",
                    "bbox": [x + 24, y + 24, x + w + 24, y + h + 24],
                }
                self.assertTrue(
                    device_from_box({**box, "rotation": 90}, contrast).ambiguous_ds
                )
                self.assertFalse(
                    device_from_box(
                        {**box, "rotation": 90, "mirror_x": False}, contrast
                    ).ambiguous_ds
                )
                known = {
                    "pins": {
                        p.name: {
                            "xy": (np.array(p.xy) + 24).tolist(),
                            "direction": p.direction,
                        }
                        for p in pose.pins
                    }
                }
                self.assertFalse(
                    device_from_box({**box, **known}, contrast).ambiguous_ds
                )
                png, pred = folder / "symbol.png", folder / "boxes.json"
                save_png(png, 255 - contrast)
                pred.write_text(
                    json.dumps(
                        {"image_size": list(contrast.shape[::-1]), "detections": [box]}
                    )
                )
                for options in (
                    {"detections": pred},
                    {"scale": pose.ppu, "kinds": [kind]},
                ):
                    report = extract(png, folder, **options)
                    nets = {
                        p["name"]: p["net"] for p in report["components"][0]["pins"]
                    }
                    note = next(
                        n for n in report["warnings"] if n["code"] == "ambiguous_mos_ds"
                    )
                    self.assertNotEqual(nets["D"], nets["S"])
                    self.assertEqual(
                        note["alternative_nets"], {"D": nets["S"], "S": nets["D"]}
                    )
                    self.assertIn(
                        f"Alternative D={nets['S']} S={nets['D']}",
                        (folder / "circuit.cir").read_text(),
                    )

    def test_upper_and_lower_terminals_map_to_different_nets(self):
        with tempfile.TemporaryDirectory() as temp:
            result = extract(EXAMPLES / "differential_pair.png", Path(temp))
            resistors = [d for d in result["components"] if d["kind"] == "resistor"]
            self.assertEqual(len(resistors), 2)
            for d in resistors:
                self.assertNotEqual(d["pins"][0]["net"], d["pins"][1]["net"])

    def test_saved_pngs_only(self):
        with tempfile.TemporaryDirectory() as work:
            for name, physical_count in (("differential_pair", 9), ("active_load", 12)):
                with self.subTest(image=name):
                    report = extract(EXAMPLES / (name + ".png"), Path(work) / name)
                    ref = reference_devices(EXAMPLES / (name + ".reference.cir"))
                    self.assertEqual(len(report["components"]), physical_count)
                    self.assertEqual(report["warnings"], [])
                    self.assertTrue(
                        compare(report["components"], ref, True)[
                            "same_visible_connectivity"
                        ]
                    )
                    self.assertTrue(
                        compare(report["components"], ref)["same_visible_connectivity"]
                    )
                    if name == "active_load":
                        # The power name is printed beside the wire without a port symbol.
                        self.assertTrue(
                            any(
                                s["name"] == "VDD" and s["marker"] is None
                                for s in report["supply_labels"]
                            )
                        )
                        for mos in (
                            d for d in report["components"] if d["kind"] == "pmos"
                        ):
                            source = next(
                                p["net"] for p in mos["pins"] if p["name"] == "S"
                            )
                            self.assertEqual(source, mos["bulk_connection"]["net"])
                    # Deliberately short drain to gate: changing a partition must fail.
                    mos = next(d for d in report["components"] if d["kind"] == "nmos")
                    mos["pins"][0]["net"] = mos["pins"][1]["net"]
                    self.assertFalse(
                        compare(report["components"], ref, True)[
                            "same_visible_connectivity"
                        ]
                    )


if __name__ == "__main__":
    unittest.main()
