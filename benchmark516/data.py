"""Frozen benchmark inputs. Inference reads only inputs.csv and PNG bytes."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import mkstemp
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / "datasets/analog_canvas_wired_abstract_yolo14_devices.zip"
BASELINE = HERE / "yolo-netlists.zip"
INPUTS_SHA = "0bb8e5fa53abce5af035f36e0d85dbe14b1e259012e066b8bf8fac6be95c19ec"
MANIFEST_SHA = "582a94d19524768d59c239b47e4a2538dff3ef846da2c8183c80879cd46d292f"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Files:
    """Read a ZIP or its extracted directory using the same relative filenames."""

    def __init__(self, path):
        self.path = Path(path)
        self.zip = None

    def __enter__(self):
        if not self.path.is_dir():
            self.zip = ZipFile(self.path)
        return self

    def __exit__(self, *args):
        if self.zip:
            self.zip.close()

    def read(self, name):
        if self.zip:
            try:
                return self.zip.read(name)
            except KeyError:
                raise FileNotFoundError(name) from None
        return (self.path / name).read_bytes()

    def checked(self, name, expected):
        data = self.read(name)
        if sha(data) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        return data

    def roster(self, *, references=False):
        name, digest = (
            ("manifest.csv", MANIFEST_SHA) if references else ("inputs.csv", INPUTS_SHA)
        )
        rows = csv.DictReader(
            io.StringIO(self.checked(name, digest).decode("utf-8-sig"))
        )
        return list(rows)


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as temp:
            temp.write(data)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, record):
    atomic_write(
        path, (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()
    )
