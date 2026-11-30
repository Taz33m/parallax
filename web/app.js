import { gpu } from "./raster.js";
import { Engine } from "./engine.js";
import { loadAsset } from "./assets.js";
import { fastPan } from "./fast-pan.js";
const $ = (s) => document.querySelector(s);
const controls = [
  ...document.querySelectorAll("aside button,aside select,.transport button,#split,#locate-crop"),
];
let engine,
  context,
  playing = false,
  busy = false,
  mode = 0,
  animation = 0;
const lock = (on) =>
  controls.forEach((el) => {
    el.disabled = on;
  });
const setStatus = (text, on) => {
  $("#status").textContent = text;
  $("#lamp").classList.toggle("on", on);
};
const showFrame = () => {
  $("#frame").textContent = "Frame " + String(Math.max(0, engine.frame - 1)).padStart(4, "0");
};
function playingState(on) {
  playing = on;
  $("#play").classList.toggle("playing", on);
  $("#play-label").textContent = on ? "Pause" : "Play";
  $("#play").setAttribute("aria-label", on ? "Pause camera sequence" : "Play camera sequence");
  cancelAnimationFrame(animation);
  if (on) {
    $("#crop-outline").hidden = true;
    animation = requestAnimationFrame(tick);
  }
}
function tick() {
  if (!playing || busy) return;
  engine.draw();
  showFrame();
  animation = requestAnimationFrame(tick);
}
function redraw() {
  const split = Number($("#split").value);
  $("#divider").style.left = split + "%";
  $("#split").setAttribute(
    "aria-valuetext",
    Math.round(split) + " percent " + $("#baseline").selectedOptions[0].textContent,
  );
  if (engine) {
    engine.compareFixed = $("#baseline").value === "fixed";
    engine.split = split / 100;
    engine.mode = mode;
    engine.redraw();
  }
}
function inspection(i) {
  mode = i;
  document.querySelectorAll(".mode").forEach((b, k) => {
    b.classList.toggle("selected", k === i);
    b.setAttribute("aria-pressed", String(k === i));
  });
  for (const el of ["#left-label", "#right-label", "#divider", "#split"]) $(el).hidden = i === 2;
  $("#left-label").textContent = $("#baseline").selectedOptions[0].textContent;
  $("#view-info").textContent = [
    $("#baseline").value === "fixed" ? "Fixed / learned" : "Bilinear / learned",
    "Mean RGB error · 12×",
    "Depth / variance rejection",
  ][i];
  $("#legend").innerHTML = [
    '<span class="hint-symbol">↔</span> Drag the divider to compare the same frame.',
    '<i class="ramp"></i> Dark to bright · mean absolute RGB error, scaled 12× against the native reference.',
    '<i class="swatch red"></i> Depth rejected <i class="swatch cyan"></i> Variance or range clamped',
  ][i];
  redraw();
}
function route() {
  const page = ["measurements", "method", "fast-pan"].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "workbench";
  for (const el of document.querySelectorAll("main>section")) el.hidden = el.id !== page;
  for (const el of document.querySelectorAll("nav a")) {
    if (el.hash === "#" + page) el.setAttribute("aria-current", "page");
    else el.removeAttribute("aria-current");
  }
  if (page !== "workbench") playingState(false);
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();
function failed(error) {
  busy = false;
  playingState(false);
  lock(true);
  setStatus("Recorded preview", false);
  $("#viewport").classList.remove("ready");
  $("#divider").style.left = "50%";
  $("#left-label").hidden = false;
  $("#right-label").hidden = false;
  $("#divider").hidden = false;
  $("#frame").textContent = "Recorded frame 0020";
  $("#baseline").value = "fixed";
  $("#left-label").textContent = "Fixed temporal";
  $("#view-info").textContent = "Fixed / learned";
  $("#legend").textContent = "Recorded 1080p comparison from the held-out evaluation.";
  $("#notice").hidden = false;
  $("#notice").textContent = error.message;
}
async function configure(initial = false, crop = null) {
  if (busy) return;
  busy = true;
  lock(true);
  $("#crop-outline").hidden = true;
  const resume = playing;
  playingState(false);
  try {
    const h = Number($("#resolution").value),
      w = (h * 16) / 9;
    if (engine) {
      await context.device.queue.onSubmittedWorkDone();
      engine.destroy();
      engine = null;
    }
    const path = $("#path").value;
    engine = await Engine.create(
      context,
      $("#screen"),
      w,
      h,
      3,
      { static: 73, orbit: 109, pan: 151 }[path],
      "temporal",
      true,
    );
    engine.path = path;
    engine.compareFixed = $("#baseline").value === "fixed";
    engine.split = Number($("#split").value) / 100;
    engine.mode = mode;
    // Start on a measured held-out frame with a fully populated history.
    const count = crop ? crop.frame + 1 : initial ? 21 : 1;
    for (let k = 0; k < count; k++) engine.draw();
    await context.device.queue.onSubmittedWorkDone();
    $("#viewport").classList.add("ready");
    $("#input-size").textContent = w / 2 + " × " + h / 2 + " input";
    setStatus("WebGPU online", true);
    showFrame();
    busy = false;
    lock(false);
    if (crop) {
      const box = $("#crop-outline");
      Object.assign(box.style, {
        left: (100 * crop.x) / w + "%",
        top: (100 * crop.y) / h + "%",
        width: (100 * crop.size) / w + "%",
        height: (100 * crop.size) / h + "%",
      });
      box.hidden = false;
    } else {
      playingState(!$("#workbench").hidden && (resume || (!initial && path !== "static")));
    }
  } catch (error) {
    failed(error);
  }
}
$("#baseline").addEventListener("change", () => inspection(mode));
$("#path").addEventListener("change", () => configure());
$("#resolution").addEventListener("change", () => configure());
$("#split").addEventListener("input", redraw);
// Match the handle exactly to the pointer, including the extreme edges of the image.
function seek(ev) {
  const r = $("#viewport").getBoundingClientRect();
  $("#split").value = Math.max(0, Math.min(100, (100 * (ev.clientX - r.left)) / r.width));
  redraw();
}
$("#split").addEventListener("pointerdown", (ev) => {
  ev.preventDefault();
  ev.target.focus();
  ev.target.setPointerCapture(ev.pointerId);
  seek(ev);
});
$("#split").addEventListener("pointermove", (ev) => {
  if (ev.target.hasPointerCapture(ev.pointerId)) seek(ev);
});
$("#split").addEventListener("pointerup", (ev) => {
  if (ev.target.hasPointerCapture(ev.pointerId)) ev.target.releasePointerCapture(ev.pointerId);
});
document
  .querySelectorAll(".mode")
  .forEach((b) => b.addEventListener("click", () => inspection(+b.dataset.mode)));
$("#play").addEventListener("click", () => playingState(!playing));
$("#restart").addEventListener("click", () => {
  $("#crop-outline").hidden = true;
  engine.frame = 0;
  engine.draw();
  showFrame();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) playingState(false);
});
async function recordedTrace() {
  const blob = await (await loadAsset("results/frame-times.csv.gz")).blob();
  // Static hosts may serve the archive with Content-Encoding: gzip.
  const signature = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  const compressed = signature[0] === 31 && signature[1] === 139;
  const csv = compressed
    ? await new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))).text()
    : await blob.text();
  const [header, ...rows] = csv.trim().split(/\r?\n/);
  const columns = header.split(",");
  const times = rows
    .map((row) => row.split(","))
    .filter((row) => row[columns.indexOf("height")] === "1080")
    .map((row) => Number(row[columns.indexOf("reconstruction_ms")]));
  if (!times.length || !times.every(Number.isFinite)) return;
  const peaks = [];
  const binSize = 25;
  for (let i = 0; i < times.length; i += binSize) {
    peaks.push(Math.max(...times.slice(i, i + binSize)));
  }
  const ceiling = Math.max(1, Math.ceil(Math.max(...peaks)));
  const canvas = $("#trace-line"),
    ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.beginPath();
  peaks.forEach((ms, i) => {
    const x = (i * width) / Math.max(1, peaks.length - 1),
      y = height * (1 - ms / ceiling);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#86cf00";
  ctx.lineWidth = 2.7;
  ctx.stroke();
  ctx.lineTo(width, height);
  ctx.lineTo(0, height);
  ctx.closePath();
  ctx.fillStyle = "rgba(118,185,0,.14)";
  ctx.fill();
  $("#trace-scale").textContent = "0–" + ceiling + " ms";
  $("#trace-caption").textContent =
    times.length.toLocaleString("en-US") + " frames · peak per " + binSize + " frames";
  $("#compute-trace").hidden = false;
}
async function measurements() {
  const [q, b, memory, timings] = await Promise.all(
    ["quality", "performance", "memory", "coefficient-timing"].map((n) =>
      loadAsset("results/" + n + ".json").then((r) => r.json()),
    ),
  );
  const quality = q.overall,
    r = b.runs.find((x) => x.h === 1080);
  const ratio = quality.Bilinear.instability / quality["Temporal U-Net"].instability;
  $("#m-ratio").innerHTML = ratio.toFixed(2) + "<span>×</span>";
  $("#m-time").innerHTML = r.reconstruction.p50.toFixed(2) + "<span>ms</span>";
  function row(target, labels, best) {
    const tr = document.createElement("tr");
    if (best) tr.className = "best";
    labels.forEach((v) => {
      const td = document.createElement("td");
      td.textContent = v;
      tr.append(td);
    });
    $(target).append(tr);
  }
  Object.entries(quality).forEach(([name, v]) =>
    row(
      "#quality",
      [
        name,
        v.psnr.toFixed(2) + " dB",
        v.ssim.toFixed(4),
        v.lpips.toFixed(4),
        v.instability.toFixed(5),
        v.rejectedL1.toFixed(5),
      ],
      name === "Temporal U-Net",
    ),
  );
  // Normalize every bar to the same measured maximum, with zero at the left.
  const largest = Math.max(...Object.values(quality).map((v) => v.instability));
  for (const [name, { instability }] of Object.entries(quality)) {
    const bar = document.createElement("div");
    bar.className = "metric-bar";
    if (instability === Math.min(...Object.values(quality).map((v) => v.instability)))
      bar.classList.add("best");
    const label = document.createElement("span");
    label.textContent = name;
    const value = document.createElement("strong");
    value.textContent = instability.toFixed(5);
    const track = document.createElement("i");
    track.style.setProperty("--fill", (100 * instability) / largest + "%");
    bar.append(label, value, track);
    $("#instability-bars").append(bar);
  }
  for (const run of timings.runs) {
    row(
      "#coefficient-timing",
      [
        run.model === "fixed" ? "Fixed temporal" : "Temporal U-Net",
        run.dispatches,
        ...[
          run.reconstruction.p50,
          run.reconstruction.p99,
          run.completion.p50,
          run.completion.p99,
        ].map((t) => t.toFixed(2) + " ms"),
      ],
      false,
    );
  }
  b.runs.forEach((v) =>
    row(
      "#performance",
      [
        v.h + "p",
        ...[v.completion.p50, v.completion.p99, v.reconstruction.p50, v.reconstruction.p99].map(
          (n) => n.toFixed(2) + " ms",
        ),
        (v.logicalBytes / 1048576).toFixed(1) + " MiB",
        (memory.find((r) => r.height === v.h).deltaBytes / 1048576).toFixed(1) + " MiB",
      ],
      v.h === 1080,
    ),
  );
}
lock(true);
fastPan(async (crop) => {
  if (busy || !engine) return;
  playingState(false);
  $("#resolution").value = "1080";
  $("#path").value = "pan";
  $("#baseline").value = "fixed";
  $("#split").value = (100 * (crop.x + crop.size / 2)) / 1920;
  inspection(0);
  location.hash = "workbench";
  await configure(false, crop);
}).catch((error) => {
  $("#pan-summary").textContent = "Fast-pan captures unavailable. " + error.message;
});
recordedTrace().catch((error) => console.warn("Recorded compute trace unavailable", error));
measurements().catch((e) => {
  $("#notice").hidden = false;
  $("#notice").textContent = "Measurement files unavailable. " + e.message;
});
try {
  context = await gpu();
  context.device.addEventListener("uncapturederror", (e) => failed(e.error));
  context.device.lost.then((info) =>
    failed(Error("GPU session ended. Reload to reconnect. " + info.message)),
  );
  await configure(true);
} catch (error) {
  failed(error);
}
