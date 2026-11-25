"""Sample macOS graphics residency outside timing runs, with a fresh GPU process per size."""

import json
import re
import subprocess

from browser import ROOT, run_browser

REGIONS = ("IOAccelerator (graphics)", "owned unmapped (graphics)", "IOSurface")


def resident(pid):
    table = subprocess.run(
        ["vmmap", "-summary", str(pid)], check=True, capture_output=True, text=True
    ).stdout
    result = {}
    for name in REGIONS:
        row = re.search(
            r"^" + re.escape(name) + r"\s+\S+\s+([\d.]+)([KMGT]?)\s", table, re.M
        )
        if not row:
            raise RuntimeError("Missing vmmap region " + name)
        result[name] = round(float(row[1]) * 1024 ** (" KMGT".index(row[2] or " ")))
    return result


def measure(page, base, cfg):
    page.goto(base + "/study/harness.html")
    page.evaluate(
        """async()=>{window.g=await (await import('/web/raster.js')).gpu()}"""
    )
    cdp = page.context.browser.new_browser_cdp_session()
    pid = next(
        p["id"]
        for p in cdp.send("SystemInfo.getProcessInfo")["processInfo"]
        if p["type"] == "GPU"
    )
    baseline = resident(pid)
    page.evaluate(
        """async h=>{
      const {Engine}=await import('/web/engine.js');
      window.run=await Engine.create(window.g,document.querySelector('canvas'),h*16/9,h);
      for(let t=0;t<90;t++){run.draw();await g.device.queue.onSubmittedWorkDone();}
    }""",
        cfg["h"],
    )
    samples = [resident(pid) for _ in range(3)]
    totals = sorted(sum(s.values()) for s in samples)
    return dict(
        height=cfg["h"],
        baseline=baseline,
        samples=samples,
        medianResidentBytes=totals[1],
        deltaBytes=totals[1] - sum(baseline.values()),
    )


if __name__ == "__main__":
    rows = [run_browser(measure, {"h": h}) for h in (720, 1080, 1440)]
    (ROOT / "results/memory.json").write_text(json.dumps(rows, indent=2) + "\n")
    print([(r["height"], r["deltaBytes"] / 1048576) for r in rows])
