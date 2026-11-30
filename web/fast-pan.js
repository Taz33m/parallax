import { loadAsset } from "./assets.js";

export async function fastPan(locate) {
  const report = await (await loadAsset("results/fast-pan.json")).json();
  const $ = (selector) => document.querySelector(selector);
  const rows = report.rows.filter((r) => r.pixels);
  const rgbWins = rows.filter((r) => r.unetL1 < r.fixedL1).length;
  const perceptualWins = rows.filter((r) => r.unetSpatialLPIPS < r.fixedSpatialLPIPS).length;
  $("#pan-summary").textContent =
    `Across ${report.frames} held-out frames, the U-Net has lower RGB error in ${rgbWins} of ${rows.length} motion and visibility groups, and lower spatial LPIPS in ${perceptualWins} of ${rows.length}.`;
  for (const row of report.rows) {
    const tr = $("#pan-rows").insertRow();
    function cell(text, wins = false) {
      const td = tr.insertCell();
      td.textContent = text;
      if (wins) td.className = "lower-error";
    }
    cell(row.motion);
    cell(row.history);
    cell(row.pixels.toLocaleString("en-US"));
    for (const [a, b] of [
      [row.fixedL1, row.unetL1],
      [row.fixedSpatialLPIPS, row.unetSpatialLPIPS],
    ]) {
      cell(a?.toFixed(5) ?? "—", a < b);
      cell(b?.toFixed(5) ?? "—", b < a);
    }
    cell(`${row.unetWinFrames} / ${row.frames}`);
  }

  const names = {
    accepted: "Paving grid · accepted history",
    slow: "Paving grid · slow motion",
    perceptual: "Diagonal bands · strongest LPIPS gain",
    rejected: "Silhouette · mixed visibility",
    fixed: "Flat surface · fixed filter wins",
  };
  const strips = await Promise.all(
    report.examples.map(async (example) =>
      createImageBitmap(await (await loadAsset("media/pan-" + example.id + ".webp")).blob()),
    ),
  );
  const select = $("#pan-example");
  for (const example of report.examples) select.add(new Option(names[example.id], example.id));
  select.value = "perceptual";
  select.disabled = false;
  function show() {
    const index = select.selectedIndex;
    const e = report.examples[index];
    document.querySelectorAll(".crop-strip canvas").forEach((canvas, i) => {
      canvas
        .getContext("2d")
        .drawImage(strips[index], i * e.size, 0, e.size, e.size, 0, 0, canvas.width, canvas.height);
    });
    const perceptual = e.id === "perceptual";
    const fixed = perceptual ? e.fixedSpatialLPIPS : e.fixedL1;
    const unet = perceptual ? e.unetSpatialLPIPS : e.unetL1;
    const winner = unet < fixed ? "U-Net" : "Fixed filter";
    const improvement = 100 * (1 - Math.min(fixed, unet) / Math.max(fixed, unet));
    $("#crop-title").textContent =
      `${winner} · ${improvement.toFixed(1)}% lower ${perceptual ? "spatial LPIPS" : "RGB error"} in this crop`;
    $("#crop-metrics").textContent =
      `Fixed → U-Net · RGB L1 ${e.fixedL1.toFixed(5)} → ${e.unetL1.toFixed(5)} · Spatial LPIPS ${e.fixedSpatialLPIPS.toFixed(5)} → ${e.unetSpatialLPIPS.toFixed(5)}`;
    $("#crop-rejection").textContent =
      e.id === "rejected"
        ? `Within the in-view rejected foreground alone, fixed has lower L1 (${e.rejectedFixedL1.toFixed(5)} versus ${e.rejectedUnetL1.toFixed(5)} for the U-Net).`
        : "";
    $("#crop-location").textContent =
      `Frame ${e.frame} · (${e.x}, ${e.y}) · ${e.size} × ${e.size} · Median foreground motion ${e.medianMotion.toFixed(1)} px/frame · ${(100 * e.rejectedInView).toFixed(1)}% of crop in-view rejected foreground`;
  }
  select.addEventListener("change", show);
  $("#locate-crop").addEventListener("click", () => locate(report.examples[select.selectedIndex]));
  show();
}
