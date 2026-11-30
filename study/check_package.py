"""Verify that the movable offline download renders the same frame as the source demo."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from browser import ROOT, run_browser


def snapshots(page):
    page.wait_for_selector(".viewport.ready")
    page.wait_for_function("document.querySelector('.hero-art').naturalWidth > 0")
    page.locator("#compute-trace").wait_for()
    assert page.locator("#frame").text_content() == "Frame 0020"
    snapshots = {}
    for mode, split, name in [
        (0, 0, "neural"),
        (0, 100, "fixed"),
        (1, 50, "heatmap"),
        (2, None, "rejection"),
    ]:
        page.locator(f'[data-mode="{mode}"]').click()
        if split is not None:
            page.locator("#split").fill(str(split))
        snapshots[name] = page.locator("#screen").screenshot()
    page.select_option("#baseline", "bilinear")
    page.locator('[data-mode="0"]').click()
    page.locator("#split").fill("100")
    snapshots["bilinear"] = page.locator("#screen").screenshot()
    page.select_option("#baseline", "fixed")
    assert page.locator("#frame").text_content() == "Frame 0020"
    assert len(set(snapshots.values())) == len(snapshots)
    return snapshots


def check(served, base, _config):
    served.goto(base)
    expected = snapshots(served)
    with TemporaryDirectory() as temp:
        copy = Path(temp) / "Renamed workbench.html"
        shutil.copyfile(ROOT / "parallax.html", copy)
        offline = served.context.browser.new_context(
            offline=True, viewport=served.viewport_size
        )
        try:
            page = offline.new_page()
            other_requests = []
            errors = []

            def record_request(request):
                if request.url != copy.as_uri() and urlsplit(
                    request.url
                ).scheme not in {"data", "blob"}:
                    other_requests.append(request.url)

            page.on("request", record_request)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(copy.as_uri())
            for name, image in snapshots(page).items():
                assert image == expected[name], f"Offline {name} view changed"
            trace_image = "canvas => canvas.toDataURL()"
            assert page.locator("#trace-line").evaluate(trace_image) == served.locator(
                "#trace-line"
            ).evaluate(trace_image)
            page.get_by_role("button", name="Play camera sequence").click()
            page.wait_for_function(
                "Number(document.querySelector('#frame').textContent.slice(6)) > 30"
            )
            page.get_by_role("button", name="Pause camera sequence").click()
            for tab in [served, page]:
                tab.locator('nav a[href="#measurements"]').click()
                tab.locator("#performance td").first.wait_for()
            for table in ["#quality", "#performance", "#instability-bars"]:
                assert (
                    page.locator(table).inner_text()
                    == served.locator(table).inner_text()
                )
            assert not other_requests, other_requests
            assert not errors, errors
        finally:
            offline.close()
    print(
        "Five views match. Fast pan and measurement tables work in the isolated offline copy."
    )


if __name__ == "__main__":
    run_browser(check, {})
