import { gpu, Raster, readTextures } from "../web/raster.js";
async function save(c, name, body) {
  const r = await fetch("/capture/" + name, {
    method: "POST",
    headers: { "X-Study-Key": c.key },
    body,
  });
  if (!r.ok) throw Error("Capture failed " + r.status);
}
export async function capture(c) {
  const { device, info } = await gpu();
  console.log(info);
  const w = 320,
    h = 192;
  for (const scene of [0, 1, 2])
    for (const seed of [11, 27, 38, 62, 93]) {
      const raster = await Raster.create(device, w, h, scene, seed),
        meta = [],
        chunks = [];
      const path = seed === 11 ? "static" : seed === 93 ? "pan" : "orbit";
      for (let t = 0; t < (c.frames || 24); t++) {
        meta.push(raster.prepare(t, path));
        const e = device.createCommandEncoder();
        raster.encode(e);
        device.queue.submit([e.finish()]);
        chunks.push(
          ...(await readTextures(device, [
            [raster.low, 8],
            [raster.gt, 4],
          ])),
        );
      }
      raster.destroy();
      const prefix = "train/" + scene + "-" + seed;
      await save(c, prefix + ".bin", new Blob(chunks));
      await save(c, prefix + ".json", JSON.stringify({ scene, seed, path, w, h, meta }));
      console.log("Captured " + prefix);
    }
}
import { Network } from "../web/network.js";
import { Engine } from "../web/engine.js";
export async function parity(c) {
  const { device } = await gpu(),
    w = 320,
    h = 192;
  for (const [scene, seed, path] of [
    [0, 11, "static"],
    [2, 93, "pan"],
  ]) {
    const r = await Raster.create(device, w, h, scene, seed);
    for (const name of ["temporal", "spatial", "fixed"]) {
      const n = await Network.create(r, name),
        chunks = [];
      for (let t = 0; t < 8; t++) {
        const data = r.prepare(t, path, t === 0);
        n.prepare(data, t > 0);
        const e = device.createCommandEncoder();
        r.encode(e);
        const output = n.encode(e);
        device.queue.submit([e.finish()]);
        chunks.push(...(await readTextures(device, [[output, 8]])));
      }
      await save(c, "parity/" + scene + "-" + seed + "-" + name + ".bin", new Blob(chunks));
      n.destroy();
    }
    r.destroy();
  }
}
export async function evaluate(c) {
  const { device } = await gpu(),
    w = c.width || 1920,
    h = c.height || 1080;
  for (const [seed, path] of [
    [73, "static"],
    [109, "orbit"],
    [151, "pan"],
  ]) {
    const r = await Raster.create(device, w, h, 3, seed),
      n = await Network.create(r),
      a = await Network.create(r, "spatial"),
      f = await Network.create(r, "fixed");
    const frames = c.frames || 32,
      meta = [];
    for (let t = 0; t < frames + 8; t++) {
      const data = r.prepare(t, path);
      n.prepare(data, t > 0);
      f.prepare(data, t > 0);
      a.prepare(data, t > 0);
      const e = device.createCommandEncoder();
      r.encode(e);
      const temporal = n.encode(e),
        spatial = a.encode(e),
        fixed = f.encode(e);
      device.queue.submit([e.finish()]);
      if (t >= 8) {
        meta.push(data);
        const arrays = await readTextures(device, [
          [r.low, 8],
          [r.gt, 4],
          [temporal, 8],
          [spatial, 8],
          [n.debug, 4],
          [fixed, 8],
        ]);
        await save(c, "eval/" + path + "/" + t + ".bin", new Blob(arrays));
      }
    }
    await save(
      c,
      "eval/" + path + "/meta.json",
      JSON.stringify({ w, h, seed, path, frames, meta, first: 8 }),
    );
    n.destroy();
    a.destroy();
    f.destroy();
    r.destroy();
    console.log("Scoring captures ready: " + path);
  }
}
const quantile = (arr, p) => [...arr].sort((a, b) => a - b)[Math.ceil(arr.length * p) - 1];
export async function benchmark(c) {
  const g = await gpu(),
    { device } = g;
  if (!g.timing) throw Error("timestamp-query unavailable");
  const result = { adapter: JSON.parse(g.info), userAgent: navigator.userAgent, runs: [] };
  const sizes = c.width
    ? [[c.width, c.height]]
    : [
        [1280, 720],
        [1920, 1080],
        [2560, 1440],
      ];
  for (const [w, h] of sizes) {
    const model = c.model || "temporal";
    const scene = await Engine.create(
      g,
      document.querySelector("canvas"),
      w,
      h,
      3,
      c.seed ?? 73,
      model,
    );
    scene.path = c.path ?? "orbit";
    const q = device.createQuerySet({ type: "timestamp", count: 4 });
    const resolve = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const staging = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const samples = [];
    const warmup = 90;
    for (let i = 0; i < warmup + (c.frames || 2000); i++) {
      const start = performance.now();
      scene.draw(q);
      await device.queue.onSubmittedWorkDone();
      const completed = performance.now() - start;
      if (i < warmup) continue;
      const e = device.createCommandEncoder();
      e.resolveQuerySet(q, 0, 4, resolve, 0);
      e.copyBufferToBuffer(resolve, 0, staging, 0, 32);
      device.queue.submit([e.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const ns = new BigUint64Array(staging.getMappedRange());
      samples.push([completed, Number(ns[3] - ns[0]) / 1e6, Number(ns[2] - ns[1]) / 1e6]);
      staging.unmap();
    }
    const stats = {};
    for (const [i, k] of ["completion", "gpuFrame", "reconstruction"].entries()) {
      const v = samples.map((a) => a[i]);
      stats[k] = { p50: quantile(v, 0.5), p99: quantile(v, 0.99) };
    }
    const row = {
      w,
      h,
      frames: samples.length,
      warmup,
      logicalBytes: scene.bytes,
      passes: 4,
      dispatches: model === "fixed" ? 1 : 12,
      model,
      path: scene.path,
      seed: scene.seed,
      ...stats,
    };
    result.runs.push(row);
    console.log(JSON.stringify(row));
    await save(c, (c.folder || "bench") + "/" + h + ".json", JSON.stringify(samples));
    scene.destroy();
    q.destroy();
    resolve.destroy();
    staging.destroy();
  }
  await save(c, (c.folder || "bench") + "/summary.json", JSON.stringify(result, null, 2));
}

export async function compareTiming(c) {
  // Identical 1080p seed, pan trajectory and canvas work; one active filter per run.
  for (const model of ["fixed", "temporal"]) {
    await benchmark({
      ...c,
      width: 1920,
      height: 1080,
      seed: 151,
      path: "pan",
      model,
      folder: "timing-" + model,
    });
  }
}
