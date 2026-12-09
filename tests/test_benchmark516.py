import base64
import csv
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark516.data import BASELINE, DATASET, Files, sha
from benchmark516.run_vlm import run
from benchmark516.score import score
from benchmark516.structural import structural_spice
from schematic2netlist.compare_spice import parse_netlist, verdict

ONE = ".subckt test\nXR1 a b RESISTOR\n.ends test"


class NetlistTests(unittest.TestCase):
    def test_sky_wrapper_pin_order_and_bulk(self):
        wrapped = """
.subckt top
Xtr d b g s custom
R1 g b 1k
.ends top
.subckt custom D B G S
Xfoundry D G S B sky130_fd_pr__nfet_01v8 W=1u
.ends custom
"""
        correct = "XM1 n1 n2 n3 n4 NMOS4\nXR1 n4 n2 RESISTOR"
        wrong = correct.replace("n3 n4 NMOS4", "n3 n3 NMOS4")
        self.assertEqual(
            verdict(parse_netlist(correct), parse_netlist(wrapped)), "exact"
        )
        self.assertEqual(
            verdict(parse_netlist(wrong), parse_netlist(wrapped)), "wiring"
        )

    def test_full_output_contract(self):
        self.assertIn(
            "XR1 a b RESISTOR", structural_spice("```spice\n" + ONE + "\n```")
        )
        for malformed in (
            ONE.replace(".ends test", ""),
            ONE.replace(".ends test", "XR1 a b RESISTOR\n.ends test"),
            ONE.replace("a b RESISTOR", "a b n3 RESISTOR"),
            ONE.replace("RESISTOR", "VDD"),
            "Here is the result:\n" + ONE,
        ):
            with self.assertRaises(ValueError):
                structural_spice(malformed)
        with Files(BASELINE) as baseline, Files(DATASET) as dataset:
            for r in dataset.roster():
                structural_spice(baseline.read(r["id"] + ".cir").decode())

    def test_archived_yolo_and_paired_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = score(DATASET, BASELINE, BASELINE, Path(tmp))
            self.assertEqual(
                result["methods"]["yolo"]["statuses"],
                {"exact": 500, "device_inventory": 2, "wiring": 14},
            )
            self.assertEqual(
                result["paired"],
                {"both_exact": 500, "yolo_only": 0, "model_only": 0, "neither": 16},
            )
            self.assertEqual(result["by_cohort"]["three_pin_mos"]["yolo"]["exact"], 393)
            self.assertEqual(result["by_cohort"]["all_explicit"]["yolo"]["exact"], 107)


class VisionClientTests(unittest.TestCase):
    def test_png_only_http_resume_truncation_and_full_denominator(self):
        requests = []
        with Files(DATASET) as ds:
            first, second = ds.roster()[:2]
        with Files(BASELINE) as baseline:
            known_response = baseline.read(first["id"] + ".cir").decode()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers.get("Authorization"), body))
                if len(requests) == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                    self.end_headers()
                    return
                answer = {
                    "message": {
                        "content": "<think>ignored</think>\n" + known_response,
                        "reasoning_content": "ignored",
                    },
                    "finish_reason": "stop" if len(requests) == 2 else "length",
                }
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps({"choices": [answer], "model": "test-vision"}).encode()
                )

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.dict("os.environ", DS_API_KEY="local-test-token"),
                redirect_stdout(io.StringIO()),
            ):
                root = Path(tmp)
                opt = SimpleNamespace(
                    dataset=DATASET,
                    image=None,
                    workers=1,
                    temperature=0,
                    max_tokens=1000,
                    model="test-vision",
                    limit=1,
                    retries=1,
                    timeout=10,
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    out=root / "model",
                )
                self.assertEqual(run(opt), 0)
                opt.limit = 2
                self.assertEqual(run(opt), 1)
                self.assertEqual(run(opt), 1)
                self.assertEqual(len(requests), 3)
                for (path, auth, body), row in zip(
                    requests, [first, first, second], strict=True
                ):
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(auth, "Bearer local-test-token")
                    self.assertEqual(
                        set(body), {"messages", "model", "temperature", "max_tokens"}
                    )
                    self.assertEqual(len(body["messages"]), 1)
                    parts = body["messages"][0]["content"]
                    self.assertEqual([p["type"] for p in parts], ["text", "image_url"])
                    prefix, data = parts[1]["image_url"]["url"].split(",", maxsplit=1)
                    self.assertEqual(prefix, "data:image/png;base64")
                    self.assertEqual(
                        sha(base64.b64decode(data, validate=True)), row["png_sha256"]
                    )
                    self.assertNotIn(row["id"], parts[0]["text"])
                self.assertFalse((opt.out / (second["id"] + ".cir")).exists())
                result = score(DATASET, BASELINE, opt.out, root / "scored")
                self.assertEqual(
                    result["methods"]["model"]["statuses"],
                    {"exact": 1, "invalid_output": 1, "missing": 514},
                )
                with (root / "scored/cases.csv").open(encoding="utf-8") as fp:
                    self.assertEqual(len(list(csv.DictReader(fp))), 516)
                opt.model = "other"
                with self.assertRaisesRegex(ValueError, "different model"):
                    run(opt)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
