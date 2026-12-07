import unittest
from pathlib import Path

from schematic2netlist.compare import reference_devices
from schematic2netlist.compare_spice import equivalent


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class SpiceGraphTests(unittest.TestCase):
    def setUp(self):
        self.actual = reference_devices(EXAMPLES / "bulk_wired.generated.cir")
        self.reference = reference_devices(EXAMPLES / "bulk_wired.reference.cir")

    def test_different_instance_and_net_names_match(self):
        self.assertTrue(equivalent(self.actual, self.reference))

    def test_shorting_the_explicit_bulk_to_source_fails(self):
        device = next(d for d in self.actual if d["id"] == "XM5")
        pins = {p["name"]: p for p in device["pins"]}
        self.assertNotEqual(pins["B"]["net"], pins["S"]["net"])
        pins["B"]["net"] = pins["S"]["net"]
        self.assertFalse(equivalent(self.actual, self.reference))
