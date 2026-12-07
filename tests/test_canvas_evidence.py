import unittest
from types import SimpleNamespace

import cv2
import networkx as nx
import numpy as np

from schematic2netlist.circuit import assemble, share_coincident_terminals
from schematic2netlist.detect import (
    capacitor_plates_and_stems,
    coil_has_continuous_stroke,
    fitted_collision,
    ground_on_control_pin,
    ground_on_straight_wire,
)
from schematic2netlist.multiplicity import repeated_strokes
from schematic2netlist.raster import (
    foreground,
    include_faint_wires,
    pale_symbol_view,
    stroke_width,
)
from schematic2netlist.symbols import Pin, catalog
from schematic2netlist.wires import (
    attach_pins,
    mask_devices,
    mask_labelled_blocks,
    plain_orthogonal_cross,
    preserve_terminal_bend,
    separate_label_bypasses,
    shadowed_supply_stem,
    split_junctions,
    visible_shadowed_supply,
)
from schematic2netlist.yolo import (
    capacitor_explained_by_gate,
    opposite_arrow_visible,
    source_axis_score,
    source_has_lead,
)


class DrawingEvidenceTests(unittest.TestCase):
    def test_labelled_block_with_three_offset_same_side_contacts(self):
        ink = np.zeros((150, 190), np.uint8)
        cv2.rectangle(ink, (40, 30), (135, 114), 255, 2)
        for x, letter in zip((59, 75, 87, 104), "BIAS"):
            cv2.putText(ink, letter, (x, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)
        for y in (48, 68, 93):
            cv2.line(ink, (135, y), (172, y), 255, 2)
        cv2.line(ink, (86, 114), (86, 139), 255, 2)
        for turns in range(4):
            test = np.rot90(ink, turns).copy()
            self.assertEqual(len(mask_labelled_blocks(test, np.zeros_like(test), 2)), 1)
        # A visible device inside the same boundary prevents treating a regular
        # surrounding wire loop as an opaque functional block.
        device_mask = np.zeros_like(ink)
        device_mask[43:57, 79:99] = 255
        self.assertFalse(mask_labelled_blocks(ink.copy(), device_mask, 2))

    def test_one_bit_glyph_has_no_multiplicity_evidence(self):
        gray = np.full((30, 40), 255, np.uint8)
        gray[8:23, 12:15] = 0
        self.assertEqual(repeated_strokes(gray, [5, 3, 29, 26])[0], 1)
        self.assertEqual(repeated_strokes(gray, [-20, -30, -5, -4])[0], 1)

    def test_coincident_mos_devices_keep_the_same_open_bulk_and_named_terminals(self):
        pose = next(p for p in catalog()["nmos"] if len(p.pins) == 4)
        device = pose.place("M1", 0, 0, 1, 1)
        device.multiplicity = 3
        devices = [device]
        terminals = {(device.id, p.name): i for i, p in enumerate(device.pins)}
        notes = [{"code": "open_pin", "component": device.id, "pin": "B"}]
        roots = {i: i for i in terminals.values()}
        share_coincident_terminals(devices, terminals, notes)
        report, _ = assemble(devices, roots, terminals, [], notes)
        self.assertEqual([d["id"] for d in report["components"]], ["M1", "M2", "M3"])
        self.assertTrue(
            all(
                d["pins"] == report["components"][0]["pins"]
                for d in report["components"]
            )
        )
        self.assertTrue(
            all(
                d["bulk_connection"]["basis"] == "open_to_source"
                for d in report["components"]
            )
        )

    def test_supply_bar_superimposed_on_one_end_of_a_wire(self):
        for scenario in (
            "centred",
            "plain tee",
            "off-centre",
            "through rail",
            "explicit dot",
        ):
            ink = np.zeros((134, 148), np.uint8)
            ink[48:54, 53:135] = 255
            ink[51:103, 68:71] = 255
            if scenario != "plain tee":
                shift = 6 if scenario == "off-centre" else 0
                ink[53:55, 53 + shift : 86 + shift] = 255
            if scenario == "through rail":
                ink[48:54, 8:54] = 255
            for turns in range(4):
                image = np.rot90(ink, turns).copy()
                marks = []
                if scenario == "explicit dot":
                    x, y, w, h = 69, 51, ink.shape[1], ink.shape[0]
                    for _ in range(turns):
                        x, y, w, h = y, w - 1 - x, h, w
                    marks = [
                        {
                            "kind": "junction_dot",
                            "bbox": [x - 5, y - 5, x + 5, y + 5],
                            "used": False,
                        }
                    ]
                _, _, _, graph, events = split_junctions(
                    image, 3, marks, drawing_scale=1.6
                )
                with self.subTest(scenario=scenario, rotation=turns):
                    self.assertEqual(
                        [e["kind"] for e in events],
                        [
                            "overlaid-supply"
                            if scenario == "centred"
                            else "dot"
                            if marks
                            else "join"
                        ],
                    )
                    self.assertEqual(
                        nx.number_connected_components(graph),
                        2 if scenario == "centred" else 1,
                    )

    def test_ground_bars_have_gaps_along_the_terminal_axis(self):
        for pose in catalog()["ground"]:
            ground = pose.place("G1", 30, 30, 1, 1)
            ink = np.pad(pose.ink, 30)
            pin = ground.pins[0]
            axis = np.asarray(pin.direction)
            span = np.dot(np.abs(axis), np.subtract(ground.bbox[2:], ground.bbox[:2]))
            self.assertFalse(ground_on_straight_wire(ground, ink, 3))
            start = tuple(np.rint(pin.xy + 12 * axis).astype(int))
            end = tuple(np.rint(pin.xy - (span + 12) * axis).astype(int))
            cv2.line(ink, start, end, 255, 2)
            self.assertTrue(ground_on_straight_wire(ground, ink, 3))

    def test_oblique_cross_and_five_way_dot_survive_subpixel_rendering(self):
        scale = 8

        def point(center, delta):
            return tuple(np.rint((center + delta) * scale).astype(int))

        for kind, offset in (("cross", (0, 0)), ("dot", (0.25, 0.75))):
            with self.subTest(kind=kind):
                center = np.array([50, 50]) + offset
                stroke = np.zeros((101 * scale, 101 * scale), np.uint8)

                segments = [((-44, 0), (44, 0))]
                if kind == "cross":
                    segments.append(((-43, 43), (43, -43)))
                else:
                    segments.extend([((0, -44), (0, 44)), ((-43, 43), (0, 0))])
                for start, end in segments:
                    cv2.line(
                        stroke,
                        point(center, start),
                        point(center, end),
                        255,
                        round(2.8 * scale),
                    )
                if kind == "dot":
                    cv2.circle(stroke, point(center, (0, 0)), 7 * scale, 255, -1)
                gray = cv2.resize(stroke, (101, 101), interpolation=cv2.INTER_AREA)
                ink = (gray >= 105).astype(np.uint8) * 255
                _, _, _, graph, events = split_junctions(ink, 3)
                self.assertEqual([e["kind"] for e in events], [kind])
                self.assertEqual(
                    nx.number_connected_components(graph), 2 if kind == "cross" else 1
                )
                if kind == "cross":
                    mark = {
                        "kind": "crossover",
                        "bbox": [43, 43, 57, 57],
                        "used": False,
                    }
                    _, _, _, graph, events = split_junctions(ink, 3, [mark])
                    self.assertEqual([e["kind"] for e in events], ["cross"])
                    self.assertEqual(nx.number_connected_components(graph), 2)
                    self.assertTrue(mark["used"])

    def test_mos_arrow_distinguishes_polarity_with_identical_external_leads(self):
        for kind, opposite in (("pmos", "nmos"), ("nmos", "pmos")):
            for pose in (p for p in catalog()[kind] if len(p.pins) == 3):
                with self.subTest(kind=kind, angle=pose.rotation, mirror=pose.mirror_x):
                    ink = np.pad(pose.ink, 22)
                    actual = pose.place("M1", 22, 22, 1, 1)
                    pins = {p.name: p for p in actual.pins}
                    aligned = []
                    for other in (p for p in catalog()[opposite] if len(p.pins) == 3):
                        gate = next(pin for pin in other.pins if pin.name == "G")
                        offset = np.subtract(pins["G"].xy, gate.xy)
                        candidate = other.place("M2", *offset, 1, 1)
                        if all(
                            p.direction == pins[p.name].direction
                            and np.linalg.norm(np.subtract(p.xy, pins[p.name].xy)) < 2
                            for p in candidate.pins
                        ):
                            aligned.append(candidate)
                    self.assertEqual(len(aligned), 1)
                    self.assertTrue(opposite_arrow_visible(aligned[0], actual, ink, 4))
                    self.assertFalse(opposite_arrow_visible(actual, aligned[0], ink, 4))

    def test_mos_gate_requires_a_wire_across_the_alleged_capacitor(self):
        pose = next(
            p
            for p in catalog()["nmos"]
            if len(p.pins) == 3 and p.rotation == 0 and not p.mirror_x
        )
        ink = np.pad(pose.ink, 20)
        mos = pose.place("M1", 20, 20, 1, 1)
        pins = {p.name: p for p in mos.pins}
        span = np.linalg.norm(np.subtract(pins["D"].xy, pins["S"].xy))
        axis = np.array(pins["G"].direction)
        center = pins["G"].xy - 0.31 * span * axis
        capacitor = SimpleNamespace(
            pins=[
                Pin("1", center - 0.5 * span * axis, -axis),
                Pin("2", center + 0.5 * span * axis, axis),
            ]
        )
        width = stroke_width((ink > 100).astype(np.uint8) * 255)
        self.assertFalse(capacitor_explained_by_gate(capacitor, mos, ink, width))
        ends = np.rint([center - 0.3 * span * axis, center + 0.3 * span * axis]).astype(
            int
        )
        cv2.line(ink, tuple(ends[0]), tuple(ends[1]), 255, round(width))
        self.assertTrue(capacitor_explained_by_gate(capacitor, mos, ink, width))

    def test_terminal_corner_requires_continuous_original_ink(self):
        ink = np.zeros((70, 80), np.uint8)
        cv2.line(ink, (22, 10), (22, 42), 255, 2)
        cv2.line(ink, (22, 42), (61, 42), 255, 2)
        pin = Pin("S", (22.2, 42.7), (0, 1), 13)
        for interrupted in (False, True):
            source = ink.copy()
            if interrupted:
                source[39:46, 30] = 0
            mask = np.zeros_like(ink)
            mask[36:44, 25:31] = 255
            preserve_terminal_bend(mask, source, np.array([0, 0]), pin, 2)
            self.assertEqual(mask[42, 27] != 0, interrupted)

    def test_transverse_tap_halfway_along_the_mos_lead(self):
        pin = Pin("S", (29, 53), (0, 1), 16)
        ink = np.zeros((80, 80), np.uint8)
        ink[32:66, 28:31] = ink[39:42, 29:71] = 255
        for gap in (False, True):
            source = ink.copy()
            if gap:
                source[47, 28:31] = 0
            mask = np.zeros_like(ink)
            mask[35:44, 30:37] = 255
            preserve_terminal_bend(mask, source, np.array([0, 0]), pin, 2)
            self.assertEqual(bool(mask[40, 34]), gap)

    def test_full_stroke_widths_explain_an_even_pixel_crossing(self):
        ink = np.zeros((81, 81), np.uint8)
        ink[39:42, 6:75] = 255
        ink[6:75, 40:42] = 255
        self.assertTrue(plain_orthogonal_cross(ink, (40, 40), 2))
        cv2.circle(ink, (40, 40), 4, 255, -1)
        self.assertFalse(plain_orthogonal_cross(ink, (40, 40), 2))

    def test_offset_terminal_at_crossing_follows_its_declared_axis(self):
        ink = np.zeros((101, 101), np.uint8)
        cv2.line(ink, (8, 50), (92, 50), 255, 2)
        cv2.line(ink, (50, 8), (50, 92), 255, 2)
        _, _, fragments, graph, events = split_junctions(ink, 3)
        source = SimpleNamespace(
            id="I1", kind="current-source", pins=[Pin("+", (50.65, 50.8), (0, -1))]
        )
        terminals, roots, _ = attach_pins([source], fragments, graph, 3, ink, events)
        landed = roots[terminals["I1", "+"]]
        self.assertEqual(roots.get(fragments[20, 50]), landed)
        self.assertNotEqual(roots.get(fragments[50, 80]), landed)

    def test_a_short_diagonal_bypass_requires_adjacent_printed_letters(self):
        for label in (False, True):
            source = np.zeros((110, 110), np.uint8)
            if label:
                cv2.putText(
                    source, "X4", (64, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, 255, 1
                )
            fragments = np.zeros_like(source, dtype=np.int32)
            fragments[55:58, 55:58] = 9
            events = [
                {
                    "kind": "cross",
                    "routing_detection": 0,
                    "xy": [50.0, 50.0],
                    "fragments": [1, 2, 3, 4],
                },
                {"kind": "join", "xy": [62.0, 50.0], "fragments": [2, 9, 5]},
                {"kind": "join", "xy": [50.0, 62.0], "fragments": [4, 9, 6]},
            ]
            graph = nx.Graph([(1, 2), (3, 4), (2, 9), (9, 5), (4, 9), (9, 6)])
            separate_label_bypasses(
                graph, events, fragments, np.zeros_like(source), source, 3
            )
            self.assertEqual(nx.has_path(graph, 1, 3), not label)
            self.assertTrue(nx.has_path(graph, 1, 5))
            self.assertTrue(nx.has_path(graph, 3, 6))

    def test_two_independent_leads_on_one_edge_of_a_labelled_block(self):
        ink = np.zeros((150, 190), np.uint8)
        cv2.rectangle(ink, (45, 18), (159, 132), 255, 2)
        for y, word in ((68, "Active"), (92, "Circuit")):
            cv2.putText(ink, word, (72, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        for y in (44, 105):
            cv2.line(ink, (6, y), (45, y), 255, 2)
        self.assertTrue(mask_labelled_blocks(ink, np.zeros_like(ink), 2))
        _, labels = cv2.connectedComponents(ink)
        self.assertNotEqual(labels[44, 8], labels[105, 8])

    def test_two_through_wires_cross_the_ends_of_a_supply_bar(self):
        ink = np.zeros((100, 100), np.uint8)
        cv2.line(ink, (32, 38), (66, 38), 255, 3)
        cv2.line(ink, (49, 38), (49, 72), 255, 2)
        supply = SimpleNamespace(
            bbox=(32, 36, 66, 73), pins=[Pin("P", (49, 72), (0, 1))]
        )
        self.assertIsNone(shadowed_supply_stem(ink, supply, 2))
        for x in (32, 66):
            cv2.line(ink, (x, 22), (x, 54), 255, 2)
        self.assertIsNotNone(shadowed_supply_stem(ink, supply, 2))

    def test_weak_supply_needs_a_thick_bar_and_one_sided_stem(self):
        device = SimpleNamespace(
            bbox=(20, 31, 55, 68), pins=[Pin("P", (37, 68), (0, 1))]
        )
        ink = np.zeros((90, 80), np.uint8)
        ink[12:78, 19:22] = ink[12:78, 53:56] = 255
        ink[31:76, 36:39] = ink[31:34, 20:55] = 255
        self.assertFalse(visible_shadowed_supply(ink, device, 3))
        ink[31:37, 20:55] = 255
        self.assertTrue(visible_shadowed_supply(ink, device, 3))
        ink[12:31, 36:39] = 255
        self.assertFalse(visible_shadowed_supply(ink, device, 3))

    def test_three_nets_at_a_bounded_supply_bar_with_and_without_a_detection(self):
        supply = SimpleNamespace(
            kind="vdd-port",
            bbox=(36, 45, 70, 82),
            hull=[(36, 45), (70, 45), (70, 82), (36, 82)],
            pins=[Pin("P", (53, 81), (0, 1))],
        )
        for thick in (False, True):
            ink = np.zeros((112, 112), np.uint8)
            ink[18:95, 36:39] = ink[18:95, 68:71] = ink[45:96, 52:55] = 255
            ink[45 : 45 + (6 if thick else 3), 37:70] = 255
            for marked in [False, True] if thick else [False]:
                clean = mask_devices(ink, [supply], [], 3)[0] if marked else ink
                for rotation in range(4):
                    _, _, _, graph, _ = split_junctions(
                        np.rot90(clean, rotation).copy(), 3, drawing_scale=1.6
                    )
                    with self.subTest(thick=thick, marked=marked, rotation=rotation):
                        self.assertEqual(
                            nx.number_connected_components(graph), 3 if thick else 1
                        )

    def test_ground_bars_cannot_be_a_capacitor_with_the_same_outward_tip(self):
        ground = SimpleNamespace(
            kind="ground",
            score=0.94,
            bbox=(10, 16, 30, 52),
            pins=[Pin("0", (20, 52), (0, 1))],
        )
        capacitor = SimpleNamespace(
            kind="capacitor",
            score=0.78,
            bbox=(10, 9, 30, 54),
            pins=[Pin("1", (20, 9), (0, -1)), Pin("2", (20, 54), (0, 1))],
        )
        self.assertTrue(fitted_collision(capacitor, ground, 2))
        # With close detector scores, the far terminal must visibly be absent.
        capacitor.score = 0.92
        capacitor.pins[0] = Pin("1", (20, 9), (0, -1), lead=14)
        ink = np.zeros((68, 48), np.uint8)
        self.assertTrue(fitted_collision(capacitor, ground, 2, ink))
        cv2.line(ink, (20, 10), (20, 25), 255, 2)
        self.assertFalse(fitted_collision(capacitor, ground, 2, ink))
        ground.pins = [Pin("0", (20, 54), (0, -1))]
        self.assertFalse(fitted_collision(capacitor, ground, 2))

    def test_each_coil_style_conducts_between_its_terminal_stems(self):
        for style in ("inductor", "inductor-compact"):
            for pose in catalog()[style]:
                with self.subTest(
                    style=style, angle=pose.rotation, mirror=pose.mirror_x
                ):
                    ink = np.pad(pose.ink, 20)
                    device = pose.place("L1", 20, 20, 1, 1)
                    width = stroke_width((ink > 100).astype(np.uint8) * 255)
                    self.assertTrue(coil_has_continuous_stroke(device, ink, width))
                    x, y = np.rint(np.mean([p.xy for p in device.pins], axis=0)).astype(
                        int
                    )
                    if device.pins[0].direction[0]:
                        ink[:, x - 4 : x + 5] = 0
                    else:
                        ink[y - 4 : y + 5, :] = 0
                    self.assertFalse(coil_has_continuous_stroke(device, ink, width))

    def test_capacitor_second_review_requires_a_visible_dielectric_gap(self):
        for pose in catalog()["capacitor"]:
            ink = np.pad(pose.ink, 20)
            device = pose.place("C1", 20, 20, 1, 1)
            width = stroke_width((ink > 100).astype(np.uint8) * 255)
            self.assertTrue(capacitor_plates_and_stems(device, ink, width))
            x, y = np.rint(np.mean([p.xy for p in device.pins], axis=0)).astype(int)
            ink[y - 5 : y + 6, x - 5 : x + 6] = 255
            self.assertFalse(capacitor_plates_and_stems(device, ink, width))

    def test_displaced_transistor_must_have_ink_on_both_long_terminals(self):
        strong = SimpleNamespace(
            kind="pmos",
            bbox=(8, 8, 44, 70),
            pins=[Pin("D", (38, 9), (0, -1), 16), Pin("S", (38, 69), (0, 1), 16)],
        )
        weak = SimpleNamespace(
            kind="pmos",
            bbox=(7, 8, 43, 70),
            pins=[Pin("D", (14, 9), (0, -1), 16), Pin("S", (14, 69), (0, 1), 16)],
        )
        ink = np.zeros((83, 60), np.uint8)
        for top, bottom in ((8, 25), (53, 71)):
            cv2.line(ink, (38, top), (38, bottom), 255, 2)
        self.assertTrue(fitted_collision(weak, strong, 2, ink))
        cv2.line(ink, (14, 8), (14, 25), 255, 2)
        self.assertFalse(fitted_collision(weak, strong, 2, ink))

    def test_shallow_unmarked_cross_and_marked_junction_in_both_axes(self):
        for dot in (False, True):
            ink = np.zeros((111, 241), np.uint8)
            for a, b in (((10, 37), (230, 73)), ((10, 73), (230, 37))):
                cv2.line(ink, a, b, 255, 2, cv2.LINE_AA)
            if dot:
                cv2.circle(ink, (120, 55), 5, 255, -1)
            binary = (ink > 120).astype(np.uint8) * 255
            for vertical in (False, True):
                view = binary.T.copy() if vertical else binary
                _, _, parts, graph, events = split_junctions(view, 2)
                if vertical:
                    parts = parts.T
                self.assertTrue(nx.has_path(graph, parts[37, 11], parts[73, 229]))
                self.assertEqual(nx.has_path(graph, parts[37, 11], parts[37, 229]), dot)
                if not dot:
                    cross = next(e for e in events if e["kind"] == "cross")
                    self.assertIn("evidence", cross)
                    self.assertNotIn("routing_detection", cross)

    def test_ground_behind_transistor_gate_and_opposing_real_contact(self):
        bbox = (10, 10, 45, 50)
        transistor = SimpleNamespace(
            kind="nmos", bbox=bbox, pins=[Pin("G", (10, 30), (-1, 0))]
        )
        ground = SimpleNamespace(
            bbox=(10, 22, 34, 38), pins=[Pin("0", (10, 30), (-1, 0))]
        )
        self.assertTrue(ground_on_control_pin(ground, [transistor], 2))
        ground.pins = [Pin("0", (10, 30), (1, 0))]
        self.assertFalse(ground_on_control_pin(ground, [transistor], 2))

    def test_each_amplifier_orientation_supports_both_sign_renderings(self):
        for rotation in (0, 90, 180, 270):
            for mirror in (False, True):
                poses = [
                    p
                    for p in catalog()["opamp"]
                    if (p.rotation, p.mirror_x) == (rotation, mirror)
                ]
                first, second = poses
                self.assertEqual(first.pins, second.pins)
                self.assertFalse(np.array_equal(first.ink, second.ink))
                self.assertTrue(np.array_equal(first.hull, second.hull))

    def test_pale_conductor_continues_between_two_dark_crossings(self):
        gray = np.full((95, 95), 255, np.uint8)
        cv2.line(gray, (44, 4), (44, 90), 162, 2)
        for y in (38, 54):
            cv2.line(gray, (5, y), (90, y), 0, 2)
        contrast, binary = foreground(gray)
        traced = include_faint_wires(contrast, binary, 3)
        self.assertTrue(traced[6:89, 44].all())
        boosted = pale_symbol_view(contrast, binary, traced, 3)
        self.assertIsNotNone(boosted)
        self.assertGreater(boosted[22, 44], 240)
        self.assertIsNone(pale_symbol_view(contrast, binary, binary, 3))

    def test_four_separate_leads_of_a_labelled_block(self):
        ink = np.zeros((120, 160), np.uint8)
        cv2.rectangle(ink, (36, 34), (124, 86), 255, 2)
        cv2.putText(ink, "AB", (65, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1)
        for p, q in [
            ((7, 60), (36, 60)),
            ((124, 60), (151, 60)),
            ((80, 9), (80, 34)),
            ((80, 86), (80, 112)),
        ]:
            cv2.line(ink, p, q, 255, 2)
        incomplete = ink.copy()
        incomplete[87:] = 0
        self.assertFalse(mask_labelled_blocks(incomplete, np.zeros_like(ink), 2))
        self.assertEqual(len(mask_labelled_blocks(ink, np.zeros_like(ink), 2)), 1)
        _, labels = cv2.connectedComponents(ink)
        self.assertEqual(
            len({labels[60, 8], labels[60, 150], labels[10, 80], labels[110, 80]}), 4
        )

    def test_circled_character_and_source_stub(self):
        ink = np.zeros((90, 90), np.uint8)
        cv2.circle(ink, (45, 45), 15, 255, 2)
        cv2.putText(ink, "1", (40, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        box = (29, 29, 61, 61)
        self.assertFalse(source_has_lead(ink, box))
        cv2.line(ink, (45, 30), (45, 9), 255, 2)
        self.assertTrue(source_has_lead(ink, box))

    def test_source_axis_uses_both_visible_terminal_stems(self):
        poses = catalog()["current-source"]
        vertical = next(p for p in poses if p.rotation == 0 and not p.mirror_x)
        horizontal = next(p for p in poses if p.rotation == 90 and not p.mirror_x)
        ink = np.zeros((220, 220), np.uint8)
        cv2.line(ink, (110, 28), (110, 192), 255, 3)

        def fit(pose):
            h, w = pose.ink.shape
            return (0.7, pose, 110 - w / 2, 110 - h / 2, 1, 1, 0.7)

        self.assertGreater(
            source_axis_score(fit(vertical), ink),
            source_axis_score(fit(horizontal), ink),
        )

    def test_filled_dot_with_five_incident_wires(self):
        ink = np.zeros((101, 101), np.uint8)
        for point in [(10, 50), (90, 50), (50, 10), (50, 90), (18, 82)]:
            cv2.line(ink, (50, 50), point, 255, 2)
        cv2.circle(ink, (50, 50), 6, 255, -1)
        _, _, _, _, events = split_junctions(ink, 3)
        self.assertTrue(
            any(e["kind"] == "dot" and len(e["fragments"]) == 5 for e in events)
        )
        marker = {"kind": "crossover", "bbox": [40, 40, 60, 60], "used": False}
        _, _, _, _, events = split_junctions(ink, 3, [marker])
        self.assertTrue(
            any(e["kind"] == "dot" and len(e["fragments"]) == 5 for e in events)
        )
