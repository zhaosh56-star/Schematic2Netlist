"""Extract structural SPICE directly from benchmark PNGs via a vision chat endpoint."""

import argparse
import base64
import errno
import http.client
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile

from .data import DATASET, HERE, INPUTS_SHA, Files, atomic_write, sha, write_json
from .structural import MODEL_PINS, structural_spice


def prompt_text():
    interfaces = "\n".join(f"{model}: {pins}" for model, pins in MODEL_PINS.items())
    return (
        (HERE / "prompt.txt")
        .read_text(encoding="utf-8")
        .format(interfaces=interfaces)
        .strip()
    )


@contextmanager
def lock_run(directory):
    """OS locks release automatically if the process stops."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                if not lock.tell():
                    lock.write(b"0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise ValueError(
                    f"Another inference process is using {directory}"
                ) from exc
            raise
        yield


def configure(directory, options, prompt, inputs_sha):
    url = options.base_url.rstrip("/")
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "Use an HTTP(S) base URL, with credentials supplied through DS_API_KEY"
        )
    endpoint = url if url.endswith("/chat/completions") else url + "/chat/completions"
    cfg = {
        "endpoint": endpoint,
        "model": options.model,
        "temperature": options.temperature,
        "max_tokens": options.max_tokens,
        "inputs_sha256": inputs_sha,
        "prompt_sha256": sha(prompt.encode()),
        "response_format": "structural-spice-v1",
    }
    stamp = directory / "run.json"
    if stamp.exists():
        if json.loads(stamp.read_text("utf-8")) != cfg:
            raise ValueError(
                "This output contains a different model, prompt, endpoint or sampling configuration; select a new --out"
            )
    elif any(p.name != ".run.lock" for p in directory.iterdir()):
        raise ValueError(
            f"Output directory already contains unrelated files: {directory}"
        )
    else:
        write_json(stamp, cfg)
    return cfg


class RequestFailure(Exception):
    def __init__(self, detail, status=None):
        super().__init__(detail)
        self.status = status


def request_image(png, prompt, cfg, options, key):
    image_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    payload = {
        "model": cfg["model"],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(
        cfg["endpoint"],
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    for attempt in range(options.retries + 1):
        delay = min(2**attempt, 30)
        try:
            with urlopen(request, timeout=options.timeout) as response:
                return json.loads(response.read())
        except HTTPError as error:
            detail = error.read(1500).decode(errors="replace")
            if key:
                detail = detail.replace(key, "[redacted]")
            problem = RequestFailure(f"HTTP {error.code}: {detail}", error.code)
            if error.code not in (408, 429, 500, 502, 503, 504):
                raise problem from None
            wait = error.headers.get("Retry-After", "")
            if wait and wait.isdigit():
                delay = min(int(wait), 60)
        except (
            URLError,
            TimeoutError,
            ConnectionError,
            http.client.IncompleteRead,
        ) as error:
            problem = RequestFailure(str(error))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise RequestFailure(f"Endpoint returned invalid JSON: {error}") from None
        if attempt == options.retries:
            raise problem
        time.sleep(delay)


def extract(row, dataset, prompt, cfg, options, key):
    ident = row["id"]
    png = dataset.checked(row["png"], row["png_sha256"])
    record = {"id": ident, "png_sha256": row["png_sha256"]}
    try:
        reply = request_image(png, prompt, cfg, options, key)
    except RequestFailure as error:
        record.update(
            status="request_error", error=str(error), http_status=error.status
        )
    else:
        try:
            choice = reply["choices"][0]
            content = choice["message"]["content"]
            if isinstance(content, list):
                content = "".join(p["text"] for p in content if p["type"] == "text")
            if not isinstance(content, str):
                raise TypeError("Missing final text in message.content")
            # A server without a separate reasoning field may prepend this tag.
            content = content.strip()
            if content.startswith("<think>"):
                _, closed, content = content.partition("</think>")
                if not closed:
                    raise ValueError("Model stopped before its final answer")
                content = content.strip()
            finish = choice.get("finish_reason")
            record.update(
                content=content,
                finish_reason=finish,
                usage=reply.get("usage"),
                served_model=reply.get("model"),
            )
            if finish not in ("stop", None):
                raise ValueError(f"Incomplete model answer: finish_reason={finish}")
            netlist = structural_spice(content).encode()
        except (ValueError, TypeError, IndexError, KeyError) as error:
            record.update(status="invalid_output", error=str(error))
        else:
            atomic_write(options.out / (ident + ".cir"), netlist)
            record.update(status="ok", netlist_sha256=sha(netlist))
    write_json(options.out / "records" / (ident + ".json"), record)
    return record


def completed(directory, row):
    record_path = directory / "records" / (row["id"] + ".json")
    if not record_path.is_file():
        return None
    record = json.loads(record_path.read_text("utf-8"))
    if (record["id"], record["png_sha256"]) != (row["id"], row["png_sha256"]):
        raise ValueError(f"Input changed: {row['id']}")
    if record["status"] == "request_error":
        return None
    if record["status"] == "invalid_output":
        return record["status"]
    netlist = directory / (row["id"] + ".cir")
    if (
        record["status"] != "ok"
        or sha(netlist.read_bytes()) != record["netlist_sha256"]
    ):
        raise ValueError(f"Saved prediction changed: {row['id']}")
    return "ok"


def run(options):
    prompt = prompt_text()
    key = os.environ.get("DS_API_KEY")
    with (
        lock_run(options.out),
        Files(options.image.parent if options.image else options.dataset) as dataset,
    ):
        if options.image:
            png = dataset.read(options.image.name)
            if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("The single input must be a PNG")
            rows = [
                {
                    "id": options.image.stem,
                    "png": options.image.name,
                    "png_sha256": sha(png),
                }
            ]
            inputs_sha = sha(json.dumps(rows, sort_keys=True).encode())
        else:
            rows, inputs_sha = dataset.roster(), INPUTS_SHA
        if options.limit:
            rows = rows[: options.limit]
        cfg = configure(options.out, options, prompt, inputs_sha)
        pending, failures = [], 0
        for row in rows:
            status = completed(options.out, row)
            if status is None:
                pending.append(row)
            elif status != "ok":
                failures += 1
        done = len(rows) - len(pending)
        print(f"{done}/{len(rows)} cached; {len(pending)} to request", flush=True)

        def report(record):
            nonlocal done, failures
            done += 1
            failures += record["status"] != "ok"
            print(f"{done}/{len(rows)} {record['id']} {record['status']}", flush=True)

        if pending:
            # Test the actual PNG protocol once before queueing the whole dataset.
            first = extract(pending[0], dataset, prompt, cfg, options, key)
            report(first)
            if first["status"] == "request_error":
                raise ValueError(
                    f"First image request failed. Check the vision endpoint and model: {first['error']}"
                )
        with ThreadPoolExecutor(max_workers=options.workers) as pool:
            jobs = [
                pool.submit(extract, row, dataset, prompt, cfg, options, key)
                for row in pending[1:]
            ]
            for job in as_completed(jobs):
                report(job.result())
    print(
        f"Valid netlists: {len(rows) - failures}/{len(rows)}. Output: {options.out}",
        flush=True,
    )
    return int(bool(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DATASET)
    p.add_argument(
        "--base-url",
        default=os.environ.get("DS_BASE_URL"),
        help="OpenAI-compatible vision server, e.g. http://127.0.0.1:8000/v1",
    )
    p.add_argument(
        "--model", default=os.environ.get("DS_MODEL"), help="Served vision model ID"
    )
    p.add_argument("--out", type=Path, default=Path("results/ds516"))
    p.add_argument("--workers", type=int, default=1)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument(
        "--limit", type=int, help="Smoke test the first N of the frozen images"
    )
    selection.add_argument(
        "--image", type=Path, help="Extract one standalone PNG instead of the benchmark"
    )
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0)
    args = p.parse_args()
    if not args.base_url or not args.model:
        p.error("Set DS_BASE_URL and DS_MODEL or pass --base-url and --model")
    if (
        min(args.workers, args.max_tokens, args.timeout) <= 0
        or args.retries < 0
        or (args.limit is not None and not 1 <= args.limit <= 516)
    ):
        p.error(
            "Use positive limits and timeouts, 1..516 images, and nonnegative retries"
        )
    try:
        return run(args)
    except (OSError, ValueError, BadZipFile) as error:
        p.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
