"""Build the downloadable WebGPU workbench from the files used by the served demo."""

import base64
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def data_url(path, mime):
    payload = base64.b64encode((ROOT / path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def build():
    script = subprocess.run(
        [
            "npx",
            "--yes",
            "esbuild@0.28.2",
            "web/app.js",
            "--bundle",
            "--format=esm",
            "--target=es2022",
            "--charset=utf8",
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout

    resources = {
        **{
            p.relative_to(ROOT).as_posix(): "image/webp"
            for p in sorted((ROOT / "media").glob("pan-*.webp"))
        },
        "models/fixed.f16": "application/octet-stream",
        "models/fixed.json": "application/json",
        "models/temporal.f16": "application/octet-stream",
        "models/temporal.json": "application/json",
        "results/frame-times.csv.gz": "application/gzip",
        **{
            f"results/{name}.json": "application/json"
            for name in (
                "quality",
                "performance",
                "memory",
                "coefficient-timing",
                "fast-pan",
            )
        },
        **{
            p.relative_to(ROOT).as_posix(): "text/plain"
            for p in sorted((ROOT / "web/shaders").glob("*.wgsl"))
        },
    }
    assets = "\n".join(
        f'<script type="application/octet-stream" id="asset/{path}">{data_url(path, mime)}</script>'
        for path, mime in resources.items()
    )
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "web/style.css").read_text(encoding="utf-8")
    replacements = [
        (
            '<link rel="stylesheet" href="web/style.css" />',
            f"<style>\n{css}</style>",
            1,
        ),
        *[
            (f'src="{path}"', f'src="{data_url(path, "image/webp")}"', 1)
            for path in ("media/meridian.webp", "media/silicon.webp")
        ],
        (
            'href="README.md"',
            f'download="Parallax-study.md" href="{data_url("README.md", "text/markdown")}"',
            2,
        ),
        (
            '<script type="module" src="web/app.js"></script>',
            f'{assets}\n<script type="module">\n{script}</script>',
            1,
        ),
    ]
    for original, replacement, count in replacements:
        if html.count(original) != count:
            raise ValueError(f"Update the standalone template for {original}")
        html = html.replace(original, replacement)
    return html


if __name__ == "__main__":
    output = ROOT / "parallax.html"
    html = build()
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=ROOT, delete=False) as temp:
        temp.write(html)
    built = Path(temp.name)
    built.chmod(0o644)
    built.replace(output)
    print(f"Built {output.name} ({output.stat().st_size:,} bytes)")
