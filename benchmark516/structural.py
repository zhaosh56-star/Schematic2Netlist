"""Validate the model's structural SPICE and write the release's ordered X cards."""

import re

MODEL_PINS = {
    "NMOS4": "D G S B",
    "PMOS4": "D G S B",
    "NPN": "C B E",
    "PNP": "C B E",
    "NPN4": "C B E SUB",
    "PNP4": "C B E SUB",
    "RESISTOR": "1 2",
    "CAPACITOR": "1 2",
    "INDUCTOR": "1 2",
    "DIODE": "A K",
    "VOLTAGE_SOURCE": "+ -",
    "CURRENT_SOURCE": "+ -",
    "OPAMP3": "IN+ IN- OUT",
    "OPAMP5": "IN+ IN- OUT VDD VSS",
}
NAME = re.compile(r"[A-Za-z0-9_!+:/-][A-Za-z0-9_.!+:/-]*\Z")


def structural_spice(answer):
    """Only normalize presentation. Never complete, rewire, or drop an instance."""
    text = answer.strip()
    fence = re.fullmatch(
        r"```(?:spice|sp|cir|netlist|text)?[ \t]*\r?\n(.*?)\r?\n```",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if fence:
        text = fence[1]
    lines = [
        s.strip().split()
        for s in text.splitlines()
        if s.strip() and not s.lstrip().startswith("*")
    ]
    if (
        len(lines) < 3
        or lines[0][0].lower() != ".subckt"
        or lines[-1][0].lower() != ".ends"
    ):
        raise ValueError(
            "Expected a complete .subckt with at least one device and .ends"
        )
    header, end = lines[0], lines[-1]
    if len(header) < 2 or any(not NAME.fullmatch(s) for s in header[1:]):
        raise ValueError("Invalid circuit name or port in .subckt")
    if len(end) > 2 or (len(end) == 2 and end[1].lower() != header[1].lower()):
        raise ValueError("Mismatched .ends")
    result = [
        "* PNG schematic extraction - structural SPICE subcircuit calls",
        " ".join([".subckt", "extracted", *header[2:]]),
    ]
    ids, signatures = set(), {}
    for fields in lines[1:-1]:
        ident, model = fields[0], fields[-1].upper()
        if (
            not re.fullmatch(r"X[A-Za-z0-9_][A-Za-z0-9_.-]*", ident, re.IGNORECASE)
            or ident.lower() in ids
        ):
            raise ValueError(f"Invalid or duplicate X instance: {ident}")
        if model not in MODEL_PINS or len(fields) != 2 + len(MODEL_PINS[model].split()):
            raise ValueError(f"Unknown model or wrong pin count: {ident} {model}")
        if any(not NAME.fullmatch(net) for net in fields[1:-1]):
            raise ValueError(f"Invalid node in {ident}")
        result.append(" ".join([ident, *fields[1:-1], model]))
        ids.add(ident.lower())
        signatures[model] = MODEL_PINS[model]
    result.extend([".ends extracted", ""])
    result.extend(f"* {model} ({pins})" for model, pins in signatures.items())
    return "\n".join(result) + "\n"
