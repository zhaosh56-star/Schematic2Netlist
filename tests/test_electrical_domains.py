import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import resvg_py

from schematic2netlist.circuit import assemble, spice
from schematic2netlist.compare import reference_devices
from schematic2netlist.raster import foreground, stroke_width
from schematic2netlist.supplies import bar_over_gate, bind_power_words, power_words


def circuit(parts, labels, directions=None, *, notes=(), **options):
    devices, terminals, roots = [], {}, {}
    for ident, kind, pin_nets in parts:
        pins = []
        for name, root in pin_nets.items():
            terminals[ident, name] = root
            roots[root] = root
            direction = (directions or {}).get(ident, (0, 1))
            pins.append(SimpleNamespace(name=name, xy=(0, 0), direction=direction))
        devices.append(
            SimpleNamespace(
                id=ident,
                kind=kind,
                pins=pins,
                bbox=(0, 0, 1, 1),
                ambiguous_ds=False,
                rotation=0,
                mirror_x=False,
                score=1,
            )
        )
    evidence = [
        (root, {"name": name, "marker": marker, "bbox": [0, 0, 2, 2], "score": 1})
        for root, name, marker in labels
    ]
    return assemble(devices, roots, terminals, [], list(notes), evidence, **options)[0]


class ElectricalDomainTests(unittest.TestCase):
    def test_bjt_profile_changes_only_the_implicit_interface(self):
        parts = [
            ("Q1", "npn", {"E": 3, "B": 2, "C": 1}),
            ("Q2", "pnp", {"E": 3, "B": 2, "C": 1}),
            ("Q3", "npn", {"SUB": 7, "E": 3, "C": 1, "B": 2}),
            ("Q4", "pnp", {"SUB": 7, "E": 3, "C": 1, "B": 2}),
        ]
        for profile in ("abstract", "sky130"):
            doc = circuit(parts, [], netlist_profile=profile)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "circuit.cir"
                path.write_text(spice(doc), encoding="utf-8")
                devs = {d["id"]: d["pins"] for d in reference_devices(path)}
            self.assertEqual(
                [p["name"] for p in devs["XQ1"]],
                ["C", "B", "E"] + (["SUB"] if profile == "sky130" else []),
            )
            self.assertEqual([p["name"] for p in devs["XQ2"]], ["C", "B", "E"])
            self.assertEqual(devs["XQ3"], devs["XQ4"])
            self.assertEqual(devs["XQ3"][-1]["name"], "SUB")
            self.assertNotEqual(devs["XQ3"][-1]["net"], "vss")
            self.assertEqual("VSS" in doc["ports"], profile == "sky130")

    def test_abstract_uses_the_visible_vss_without_shorting_ground_or_source(self):
        parts = [
            ("GND1", "ground", {"0": 1}),
            ("P", "vdd-port", {"P": 2}),
            ("M", "nmos", {"D": 3, "G": 4, "S": 5}),
        ]
        doc = circuit(parts, [(2, "VSS", "P")], netlist_profile="abstract")
        devices = {d["id"]: d for d in doc["components"]}
        self.assertEqual(devices["GND1"]["pins"][0]["net"], "GND")
        self.assertEqual(devices["M"]["bulk_connection"]["net"], "VSS")
        self.assertNotIn(devices["M"]["pins"][2]["net"], ("VSS", "GND"))
        warning = next(
            w for w in doc["warnings"] if w["code"] == "ambiguous_hidden_bulk_supply"
        )
        self.assertEqual(warning["candidate_nets"], ["GND", "VSS"])
        self.assertEqual(warning["selected"], "VSS")

    def test_two_numbered_rails_are_not_shortened_by_a_hidden_body(self):
        parts = [
            ("P1", "vdd-port", {"P": 1}),
            ("P2", "vdd-port", {"P": 2}),
            ("M", "pmos", {"D": 3, "G": 4, "S": 1}),
        ]
        labels = [(1, "VDD1", "P1"), (2, "VDD2", "P2")]
        doc = circuit(parts, labels, netlist_profile="abstract")
        mos = next(d for d in doc["components"] if d["id"] == "M")
        self.assertEqual(mos["bulk_connection"]["net"], "VDD")
        self.assertTrue({"VDD", "VDD1", "VDD2"} <= doc["nets"].keys())
        self.assertIn(
            {
                "code": "ambiguous_hidden_bulk_supply",
                "kind": "pmos",
                "selected": "VDD",
                "candidate_nets": ["VDD1", "VDD2"],
            },
            doc["warnings"],
        )
        tied = circuit(
            parts,
            [(1, "VDD1", "P1"), (1, "VDD2", None)],
            netlist_profile="abstract",
            bulk_nets={"pmos": "vdd2"},
        )
        mos = next(d for d in tied["components"] if d["id"] == "M")
        self.assertEqual(mos["bulk_connection"]["net"], mos["pins"][2]["net"])

    def test_hidden_body_override_preserves_drawn_and_open_body_connections(self):
        parts = [
            ("H", "nmos", {"D": 1, "G": 2, "S": 3}),
            ("P", "pmos", {"D": 1, "G": 2, "S": 3}),
            ("W", "nmos", {"D": 1, "G": 2, "S": 3, "B": 4}),
            ("O", "nmos", {"D": 1, "G": 2, "S": 3, "B": 5}),
        ]
        doc = circuit(
            parts,
            [],
            netlist_profile="abstract",
            bulk_nets={"nmos": "N1", "pmos": "n1"},
            notes=[{"code": "open_pin", "component": "O", "pin": "B"}],
        )
        by_id = {d["id"]: d for d in doc["components"]}
        self.assertEqual(doc["ports"], ["N1"])
        self.assertEqual(by_id["H"]["bulk_connection"]["net"], "N1")
        self.assertEqual(by_id["P"]["bulk_connection"]["net"], "N1")
        self.assertNotIn("N1", {p["net"] for d in by_id.values() for p in d["pins"]})
        self.assertEqual(
            by_id["W"]["bulk_connection"],
            {"net": by_id["W"]["pins"][3]["net"], "basis": "wired"},
        )
        self.assertEqual(
            by_id["O"]["bulk_connection"],
            {"net": by_id["O"]["pins"][2]["net"], "basis": "open_to_source"},
        )
        original = spice(doc)
        del by_id["H"]["bulk_connection"]
        self.assertEqual(spice(doc), original)

    def test_missing_rail_and_invalid_profiles_are_explicit(self):
        parts = [("M", "nmos", {"D": 3, "G": 4, "S": 5})]
        doc = circuit(parts, [], netlist_profile="abstract")
        self.assertIn(
            {
                "code": "unobserved_hidden_bulk_supply",
                "kind": "nmos",
                "selected": "VSS",
            },
            doc["warnings"],
        )
        for options in (
            {"netlist_profile": "unknown"},
            {"bulk_nets": {"nmos": "two nets"}},
            {"bulk_nets": {"nmos": "VSS$comment"}},
            {"bulk_nets": {"npn": "VSS"}},
        ):
            with self.assertRaises(ValueError):
                circuit(parts, [], **options)

    def test_vee_without_a_ground_connection_does_not_prove_the_mos_body_net(self):
        parts = [
            ("VNEG", "vdd-port", {"P": 1}),
            ("M", "nmos", {"D": 1, "G": 2, "S": 3}),
        ]
        for overrides, expected in (({}, "VSS"), ({"nmos": "VEE"}, "VEE")):
            doc = circuit(
                parts,
                [(1, "VEE", "VNEG")],
                netlist_profile="abstract",
                bulk_nets=overrides,
            )
            mos = next(d for d in doc["components"] if d["id"] == "M")
            self.assertEqual(mos["bulk_connection"]["net"], expected)
            if not overrides:
                self.assertIn(
                    {
                        "code": "ambiguous_hidden_bulk_supply",
                        "kind": "nmos",
                        "selected": "VSS",
                        "candidate_nets": ["VEE"],
                    },
                    doc["warnings"],
                )

    def test_raster_power_names_keep_complete_numbers_and_reject_output_labels(self):
        for label in ("VCC1", "VCC2", "VCC12", "VSS2", "VDDA", "VOC", "VOD"):
            with self.subTest(label=label):
                svg = (
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="125" height="55">'
                    f'<text x="8" y="29" font-family="Arial" font-size="23" font-style="italic" '
                    f'font-weight="bold">{label[0]}<tspan dx=".8" dy="7.7" font-style="normal" '
                    f'font-size="17.5">{label[1:]}</tspan></text></svg>'
                )
                png = resvg_py.svg_to_bytes(svg_string=svg, background="#fff")
                gray = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
                contrast, ink = foreground(gray)
                actual = [
                    n for _, n, _ in power_words(contrast, ink, stroke_width(ink))
                ]
                self.assertEqual(actual, [label] if label[-1].isdigit() else [])

    def test_bias_text_names_the_bar_it_is_attached_to(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="140" height="100">'
            '<text x="50" y="30" font-family="Arial" font-weight="bold" font-size="24">VBB</text>'
            '<path d="M60 43h30m-15 0v36" stroke="black" stroke-width="3"/></svg>'
        )
        gray = cv2.imdecode(
            np.frombuffer(
                resvg_py.svg_to_bytes(svg_string=svg, background="#fff"), np.uint8
            ),
            cv2.IMREAD_GRAYSCALE,
        )
        contrast, ink = foreground(gray)
        fragments = np.zeros_like(ink, dtype=np.int32)
        fragments[43:80, 75] = 1
        for kind, expected in (("vdd-port", ["VBB"]), ("port", [])):
            marker = SimpleNamespace(
                id="P1",
                kind=kind,
                bbox=(59, 42, 91, 79),
                pins=[SimpleNamespace(name="P")],
            )
            bound = bind_power_words(
                contrast,
                ink,
                stroke_width(ink),
                [marker],
                fragments,
                {1: 1},
                {("P1", "P"): 1},
            )
            self.assertEqual([label["name"] for _, label in bound], expected)

    def test_unmarked_horizontal_caps_set_polarity_and_sideways_caps_stay_local(self):
        parts = [
            (name, "vdd-port", {"P": i})
            for i, name in enumerate(
                ("Top", "Bottom", "OtherBottom", "Left", "Right"), 1
            )
        ]
        parts += [("Earth", "ground", {"0": 6}), ("Q", "npn", {"C": 1, "B": 7, "E": 2})]
        doc = circuit(
            parts,
            [],
            {
                "Bottom": (0, -1),
                "OtherBottom": (0, -1),
                "Left": (1, 0),
                "Right": (-1, 0),
            },
        )
        devices = {d["id"]: d for d in doc["components"]}
        net = {k: d["pins"][0]["net"] for k, d in devices.items()}
        self.assertEqual(
            (net["Top"], net["Bottom"], net["Earth"]), ("VDD", "VEE", "VSS")
        )
        self.assertEqual(net["Bottom"], net["OtherBottom"])
        self.assertEqual(
            len({net[n] for n in ("Top", "Bottom", "Earth", "Left", "Right")}), 5
        )
        self.assertEqual(devices["Q"]["implicit_pins"]["SUB"], net["Earth"])

    def test_an_unlabelled_low_rail_feeds_hidden_pins_only_with_a_device_connection(
        self,
    ):
        for emitter, expected in ((2, "VEE"), (3, "VSS")):
            doc = circuit(
                [
                    ("Rail", "vdd-port", {"P": 2}),
                    ("Q", "npn", {"C": 4, "B": 5, "E": emitter}),
                ],
                [],
                {"Rail": (0, -1)},
            )
            transistor = next(d for d in doc["components"] if d["id"] == "Q")
            self.assertEqual(transistor["implicit_pins"]["SUB"], expected)

    def test_printed_domains_override_orientation_without_shorting_numbered_rails(self):
        doc = circuit(
            [(f"P{i}", "vdd-port", {"P": i}) for i in range(1, 6)],
            [(1, "VCC1", "P1"), (2, "VCC2", "P2"), (3, "VCC1", None), (5, "VEE", "P5")],
            {"P1": (0, -1), "P3": (1, 0)},
        )
        nets = {d["id"]: d["pins"][0]["net"] for d in doc["components"]}
        self.assertEqual(
            [nets[k] for k in ("P1", "P2", "P3", "P5")], ["VCC1", "VCC2", "VCC1", "VEE"]
        )
        self.assertNotIn(nets["P4"], ("VCC1", "VCC2", "VEE"))

    def test_named_bars_preserve_power_domains_and_fixed_device_pin_roles(self):
        doc = circuit(
            [
                ("P1", "vdd-port", {"P": 1}),
                ("P2", "vdd-port", {"P": 2}),
                ("G1", "ground", {"0": 3}),
                ("P3", "vdd-port", {"P": 4}),
                ("M", "pmos", {"D": 5, "G": 6, "S": 4}),
                ("Q", "npn", {"C": 5, "B": 6, "E": 2}),
                ("U", "opamp", {"IN+": 6, "IN-": 7, "OUT": 5}),
            ],
            [(1, "VCC", "P1"), (2, "VEE", "P2"), (4, "VCC", "P3")],
        )
        by_id = {d["id"]: d for d in doc["components"]}
        self.assertEqual(doc["supply_nets"], {"VDD": "VCC", "VSS": "VSS"})
        self.assertEqual(by_id["M"]["bulk_connection"]["net"], "VCC")
        self.assertEqual(by_id["Q"]["implicit_pins"], {"SUB": "VEE"})
        self.assertEqual(by_id["U"]["implicit_pins"], {"VDD": "VCC", "VSS": "VEE"})
        self.assertEqual(len(by_id["U"]["pins"]), 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "circuit.cir"
            path.write_text(spice(doc), encoding="utf-8")
            parsed = {
                d["id"]: {p["name"]: p["net"] for p in d["pins"]}
                for d in reference_devices(path)
            }
        self.assertEqual(parsed["XQ"]["SUB"], "vee")
        self.assertEqual(parsed["XU"]["VDD"], "vcc")
        self.assertEqual(parsed["XU"]["VSS"], "vee")
        self.assertEqual(parsed["XM"]["S"], parsed["XM"]["B"])

    def test_printed_ground_names_plain_ground_and_keeps_a_separate_negative_supply(
        self,
    ):
        doc = circuit(
            [
                ("G1", "ground", {"0": 1}),
                ("G2", "ground", {"0": 2}),
                ("VP", "vdd-port", {"P": 3}),
                ("M", "nmos", {"D": 4, "G": 5, "S": 3}),
                ("A", "opamp", {"IN+": 4, "IN-": 5, "OUT": 6}),
            ],
            [(1, "GND", "G1"), (3, "VSS", "VP")],
        )
        parts = {d["id"]: d for d in doc["components"]}
        self.assertEqual(parts["G2"]["pins"][0]["net"], "GND")
        self.assertEqual(parts["M"]["bulk_connection"]["net"], "GND")
        self.assertEqual(parts["VP"]["pins"][0]["net"], "VSS")
        self.assertEqual(parts["A"]["implicit_pins"]["VSS"], "VSS")

    def test_drawn_opamp_supplies_and_bjt_substrate_keep_their_pin_connections(self):
        doc = circuit(
            [
                ("Q", "npn", {"C": 1, "B": 2, "E": 3, "SUB": 6}),
                ("U", "opamp", {"IN+": 1, "IN-": 2, "OUT": 3, "VDD": 4, "VSS": 5}),
            ],
            [(4, "VDD", None), (6, "VEE", None)],
        )
        self.assertTrue(all("implicit_pins" not in d for d in doc["components"]))
        self.assertNotEqual(
            next(
                p["net"]
                for d in doc["components"]
                if d["id"] == "U"
                for p in d["pins"]
                if p["name"] == "VSS"
            ),
            "VEE",
        )

    def test_ambiguous_text_between_two_distinct_wires_is_ignored(self):
        image = np.zeros((65, 70), np.uint8)
        fragments = np.zeros_like(image, dtype=np.int32)
        fragments[18, 10:55] = 1
        fragments[42, 10:55] = 2
        with patch(
            "schematic2netlist.supplies.power_words",
            return_value=[(0.99, "VDD", (20, 25, 48, 35))],
        ):
            self.assertEqual(
                bind_power_words(
                    image, image, 2, [], fragments, {1: 1, 2: 2}, {"a": 1, "b": 2}
                ),
                [],
            )

    def test_dedicated_vss_wire_stays_separate_unless_a_ground_symbol_is_on_it(self):
        for low_root, expected_ground in ((3, "GND"), (1, "VSS")):
            with self.subTest(low_root=low_root):
                report = circuit(
                    [
                        ("G1", "ground", {"0": 1}),
                        ("G2", "ground", {"0": 2}),
                        ("P", "vdd-port", {"P": low_root}),
                        ("M", "nmos", {"D": 4, "G": 5, "S": low_root}),
                    ],
                    [(low_root, "VSS", "P")],
                )
                parts = {d["id"]: d for d in report["components"]}
                self.assertEqual(parts["G2"]["pins"][0]["net"], expected_ground)
                self.assertEqual(parts["M"]["bulk_connection"]["net"], expected_ground)
                self.assertEqual(parts["P"]["pins"][0]["net"], "VSS")

    def test_overlapping_gate_plate_is_not_an_independent_unlabelled_power_symbol(self):
        gate = SimpleNamespace(name="G", xy=(20, 30), direction=(-1, 0))
        mos = SimpleNamespace(bbox=(20, 0, 65, 60), pins=[gate])
        tip = SimpleNamespace(xy=(11, 30), direction=(-1, 0))
        overlapping = SimpleNamespace(bbox=(11, 14, 46, 46), pins=[tip])
        self.assertTrue(bar_over_gate(overlapping, [mos]))
        # A real symbol outside the device can meet the gate head-on.
        tip.direction = (1, 0)
        outside = SimpleNamespace(bbox=(-20, 14, 15, 46), pins=[tip])
        self.assertFalse(bar_over_gate(outside, [mos]))
