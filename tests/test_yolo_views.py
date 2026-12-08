import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from schematic2netlist.symbols import catalog
from schematic2netlist.yolo import (
    align_device,
    confirm_ports,
    page_scale,
    predict,
    suppress_symbol_conflicts,
    windows,
)


class TiledDetectorTests(unittest.TestCase):
    def test_supply_terminal_follows_the_stem_to_a_dotted_bus(self):
        ink = np.zeros((192, 192), np.uint8)
        ink[50:55, 80:112] = 255  # thick cap of the T
        ink[54:84, 95:97] = 255
        cv2.line(ink, (17, 83), (175, 83), 255, 2)
        cv2.circle(ink, (96, 83), 5, 255, -1)
        body = np.zeros_like(ink)
        body[50:61, 79:113] = 1
        tip = (96, 83)
        for turns, direction in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
            with self.subTest(direction=direction):
                yy, xx = np.rot90(body, turns).nonzero()
                box = [xx.min(), yy.min(), xx.max() + 1, yy.max() + 1]
                record = {"kind": "vdd-port", "bbox": box, "score": 0.92}
                device = align_device(
                    record, np.rot90(ink, turns).copy(), 1.64, body=True
                )
                self.assertEqual(device.pins[0].direction, direction)
                self.assertLess(np.linalg.norm(np.subtract(device.pins[0].xy, tip)), 2)
            tip = (tip[1], ink.shape[1] - 1 - tip[0])

        record = {"kind": "vdd-port", "bbox": [79, 50, 113, 61]}
        supplied = align_device(
            {**record, "rotation": 180, "mirror_x": False}, ink, 1.64, body=True
        )
        self.assertEqual(supplied.pins[0].direction, (0, -1))
        # Ink on both sides cannot independently disambiguate the terminal.
        ink[22:50, 95:97] = 255
        ambiguous = align_device(record, ink, 1.64, body=True)
        self.assertEqual(ambiguous.pins[0].direction, (0, -1))

    def test_body_box_recovers_leads_of_rotated_capacitor_and_both_coils(self):
        for style, rotation, mirrored in (
            ("capacitor", 90, True),
            ("inductor", 180, False),
            ("inductor-compact", 270, True),
        ):
            with self.subTest(style=style):
                poses = catalog()[style]
                upright = poses[0]
                # Independently transform the annotation rectangle on the raster grid.
                mask = np.zeros_like(upright.ink)
                x, y, w, h = upright.body_box
                mask[y : y + h, x : x + w] = 1
                mask = np.rot90(mask, -rotation // 90)
                if mirrored:
                    mask = np.fliplr(mask)
                yy, xx = mask.nonzero()
                pose = next(
                    p
                    for p in poses
                    if p.rotation == rotation and p.mirror_x == mirrored
                )
                pad = 20
                page = np.pad(pose.ink, pad)
                rec = {
                    "id": "DUT",
                    "kind": style.split("-")[0],
                    "score": 1,
                    "bbox": [
                        xx.min() + pad,
                        yy.min() + pad,
                        xx.max() + pad + 1,
                        yy.max() + pad + 1,
                    ],
                }
                found = align_device(rec, page, page_scale([rec], body=True), body=True)
                wanted = [np.asarray(pin.xy) + pad for pin in pose.pins]
                actual = [pin.xy for pin in found.pins]
                error = min(
                    max(np.linalg.norm(a - b) for a, b in zip(wanted, order))
                    for order in (actual, actual[::-1])
                )
                self.assertLessEqual(error, 2)
                self.assertEqual((found.id, found.kind), ("DUT", rec["kind"]))

    def test_symbol_conflicts_keep_best_class_neighbours_and_routing(self):
        def box(kind, left, score):
            return {"kind": kind, "bbox": [left, 10, left + 20, 30], "score": score}

        weak = box("nmos", 10, 0.71)
        strong = box("pmos", 11, 0.91)
        neighbour = box("nmos", 28, 0.86)
        route = box("junction_dot", 11, 0.75)
        cross = box("crossover", 10, 0.40)
        self.assertEqual(
            suppress_symbol_conflicts([weak, route, neighbour, strong, cross], 0.50),
            [route, neighbour, strong, cross],
        )
        self.assertEqual(suppress_symbol_conflicts([cross], 0.50), [cross])
        self.assertEqual(suppress_symbol_conflicts([], 0.50), [])
        with self.assertRaises(ValueError):
            suppress_symbol_conflicts([strong], 0.0)

    def test_port_confirmation_preserves_junctions_and_requires_matching_ink(self):
        raw = [
            {"kind": "junction_dot", "bbox": [10, 10, 20, 20], "score": 0.9},
            {"kind": "port-filled", "bbox": [10, 10, 20, 20], "score": 0.2},
            {"kind": "port", "bbox": [40, 40, 48, 47], "score": 0.11},
            {"kind": "port", "bbox": [75, 40, 82, 47], "score": 0.24},
            {"kind": "port", "bbox": [55, 50, 62, 57], "score": 0.95},
        ]
        with patch(
            "schematic2netlist.yolo._fit_device",
            side_effect=[("confirmed", 0.90), ("text", 0.5)],
        ) as fit:
            found = confirm_ports(raw, 0.4, np.zeros((90, 90), np.uint8), 1.6, 0.88)
        self.assertEqual(found, ["confirmed"])
        self.assertEqual(fit.call_count, 2)

    def test_window_overlap_keeps_border_symbols_visible(self):
        views = windows((930, 1330), 2)
        for a, b in ((0, 0), (430, 400), (592, 593), (1200, 800), (1270, 870)):
            self.assertTrue(
                any(
                    x <= a and y <= b and a + 60 <= r and b + 60 <= d
                    for x, y, r, d in views
                )
            )

    def test_overlapping_predictions_return_one_full_image_box(self):
        def result(values):
            data = Mock()
            data.cpu.return_value.numpy.return_value = np.array(
                values, dtype=np.float32
            )
            return SimpleNamespace(names={0: "nmos"}, boxes=SimpleNamespace(data=data))

        model = Mock()
        model.predict.return_value = [
            result([[260, 55, 290, 95, 0.82, 0], [307, 20, 320, 45, 0.8, 0]]),
            result([[80, 55, 110, 95, 0.9, 0]]),
        ]
        with (
            tempfile.TemporaryDirectory() as t,
            patch("schematic2netlist.yolo._load", return_value=model),
        ):
            weights = Path(t) / "model.pt"
            weights.touch()
            records = predict(np.zeros((140, 500), np.uint8), 1, weights)
            merged, candidates = predict(
                np.zeros((140, 500), np.uint8), 1, weights, with_tile_candidates=True
            )
        self.assertEqual(records, merged)
        self.assertEqual(len(candidates), 2)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["kind"], "nmos")
        self.assertEqual(records[0]["bbox"], [260, 55, 290, 95])


if __name__ == "__main__":
    unittest.main()
