"""Record the live workbench. Synthetic clock steps keep export cadence deterministic."""

import io
import math
import subprocess

from browser import ROOT, run_browser
from PIL import Image


def record(page, base, cfg):
    page.set_viewport_size({"width": 1440, "height": 1050})
    page.goto(base)
    page.wait_for_selector(".viewport.ready")
    page.clock.install()
    # Crop to the work surface with its controls, mode key and both comparison labels.
    box = page.locator(".workspace").bounding_box()
    top = round(box["y"]) - 12
    bottom = page.locator("#legend").bounding_box()
    crop = {
        "x": 0,
        "y": top,
        "width": 1440,
        "height": round(bottom["y"] + bottom["height"]) - top,
    }
    cover = page.screenshot(
        clip={
            "x": 0,
            "y": 0,
            "width": 1440,
            "height": round(bottom["y"] + bottom["height"]),
        }
    )
    Image.open(io.BytesIO(cover)).save(
        ROOT / "media/workbench.webp", quality=90, method=6
    )
    output = ROOT / "media/parallax-study.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "image2pipe",
            "-framerate",
            "24",
            "-vcodec",
            "mjpeg",
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "pad=1440:810:(ow-iw)/2:(oh-ih)/2:color=0x141614",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    )
    view = page.locator("#viewport").bounding_box()
    y = view["y"] + view["height"] * 0.5

    def position(fraction):
        page.mouse.move(view["x"] + view["width"] * fraction, y)

    try:
        for i in range(360):
            if i == 16:
                position(0.5)
                page.mouse.down()
            if 16 <= i <= 87:
                phase = (i - 16) / 71
                position(0.5 + 0.38 * math.sin(2 * math.pi * phase))
            if i == 88:
                page.mouse.up()
            if i == 96:
                page.locator('[data-mode="1"]').click()
            if i == 140:
                page.locator('[data-mode="2"]').click()
            if i == 158:
                page.select_option("#path", "orbit")
                page.wait_for_function("!document.querySelector('#path').disabled")
            if i == 216:
                page.select_option("#path", "pan")
                page.wait_for_function("!document.querySelector('#path').disabled")
            if i == 288:
                page.locator('[data-mode="0"]').click()
            page.clock.run_for(42)
            proc.stdin.write(page.screenshot(type="jpeg", quality=93, clip=crop))
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    run_browser(record, {})
