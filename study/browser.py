"""Local-only browser harness. Captures come from the same rasterizer as the demo."""

import argparse
import csv
import functools
import gzip
import http.server
import json
import os
import platform
import secrets
import subprocess
import threading
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def run_browser(action, config):
    work = ROOT / ".work"
    work.mkdir(exist_ok=True)
    key = secrets.token_urlsafe(24)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            name = urlsplit(self.path).path
            if self.headers.get("X-Study-Key") != key or not name.startswith(
                "/capture/"
            ):
                self.send_error(403)
                return
            dest = (work / name.removeprefix("/capture/")).resolve()
            if not dest.is_relative_to(work.resolve()):
                self.send_error(403)
                return
            dest.parent.mkdir(parents=True, exist_ok=True)
            size = int(self.headers["Content-Length"])
            payload = self.rfile.read(size)
            if len(payload) != size:
                self.send_error(400)
                return
            temp = dest.with_suffix(dest.suffix + ".partial")
            temp.write_bytes(payload)
            temp.replace(dest)
            self.send_response(204)
            self.end_headers()

    handler = functools.partial(Handler, directory=str(ROOT))
    with (
        http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server,
        sync_playwright() as p,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        browser = p.chromium.launch(channel=os.getenv("CHROME_CHANNEL", "chrome"))
        page = browser.new_page(
            viewport={"width": 1440, "height": 960}, device_scale_factor=1
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda m: (
                print(m.text, flush=True)
                if m.type in ["error", "warning", "log"]
                else None
            ),
        )
        try:
            result = action(
                page, base, dict(config, key=key, browserVersion=browser.version)
            )
            if errors:
                raise RuntimeError("Browser errors: " + ", ".join(errors))
            return result
        finally:
            browser.close()
            server.shutdown()


def invoke(page, base, cfg):
    page.goto(base + "/study/harness.html")
    page.evaluate("""async c=>(await import('/study/runner.js'))[c.task](c)""", cfg)
    if cfg["task"] == "compareTiming":
        rows = []
        with gzip.open(ROOT / "results/coefficient-times.csv.gz", "wt") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["model", "frame", "completion_ms", "gpu_frame_ms", "compute_ms"]
            )
            for model in ["fixed", "temporal"]:
                folder = ROOT / (".work/timing-" + model)
                summary = json.loads((folder / "summary.json").read_text())
                row = summary["runs"][0]
                rows.append(row)
                for t, sample in enumerate(
                    json.loads((folder / "1080.json").read_text()), row["warmup"]
                ):
                    writer.writerow([model, t, *sample])
        result = dict(
            browser=cfg["browserVersion"],
            os=platform.platform(),
            adapter=summary["adapter"],
            runs=rows,
        )
        (ROOT / "results/coefficient-timing.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
    if cfg["task"] == "benchmark" and not any(
        k in cfg for k in ("width", "height", "frames")
    ):
        folder = ROOT / ".work/bench"
        result = json.loads((folder / "summary.json").read_text())
        result.update(browser=cfg["browserVersion"], os=platform.platform())
        if platform.system() == "Darwin":
            result["chip"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        (ROOT / "results/performance.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        with gzip.open(ROOT / "results/frame-times.csv.gz", "wt") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "height",
                    "frame",
                    "completion_ms",
                    "gpu_frame_ms",
                    "reconstruction_ms",
                ]
            )
            for row in result["runs"]:
                for t, sample in enumerate(
                    json.loads((folder / f"{row['h']}.json").read_text())
                ):
                    writer.writerow([row["h"], t + row["warmup"], *sample])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "task", choices=["capture", "benchmark", "evaluate", "parity", "compareTiming"]
    )
    ap.add_argument("--frames", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    args = vars(ap.parse_args())
    run_browser(invoke, {k: v for k, v in args.items() if v is not None})
