import { geometry, camera, jitter, reprojection } from "./scene.js";
import { loadAsset } from "./assets.js";
export async function moduleFrom(device, url, header = "") {
  const r = await loadAsset("web/" + url);
  const module = device.createShaderModule({ label: url, code: header + (await r.text()) });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === "error");
  if (errors.length)
    throw Error(errors.map((m) => url + " line " + m.lineNum + " " + m.message).join("\n"));
  return module;
}
export async function gpu() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter)
    throw Error(
      globalThis.isSecureContext
        ? "Live reconstruction requires access to a WebGPU hardware adapter."
        : "Open the standalone HTML file directly or serve the demo over localhost or HTTPS.",
    );
  if (!adapter.features.has("shader-f16"))
    throw Error("This adapter lacks shader-f16. Use a WebGPU browser with native FP16.");
  const timing = adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({
    requiredFeatures: timing ? ["shader-f16", "timestamp-query"] : ["shader-f16"],
  });
  return {
    device,
    timing,
    info: JSON.stringify(adapter.info, [
      "vendor",
      "architecture",
      "device",
      "description",
      "isFallbackAdapter",
    ]),
  };
}
export function group(device, pipeline, items) {
  return device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: items.map(([binding, v]) => ({
      binding,
      resource: v instanceof GPUBuffer ? { buffer: v } : v,
    })),
  });
}
export class Raster {
  static async create(device, w, h, scene, seed) {
    const r = new Raster();
    Object.assign(r, { device, w, h, scene, seed, bytes: 0, resources: [] });
    const tex = (label, width, height, format, usage, bpp) => {
      const texture = device.createTexture({ label, size: [width, height], format, usage });
      r.resources.push(texture);
      r.bytes += width * height * bpp;
      return texture;
    };
    const mesh = geometry(scene);
    r.count = mesh.length / 10;
    const buffer = (size, usage) => {
      const b = device.createBuffer({ size, usage });
      r.bytes += size;
      r.resources.push(b);
      return b;
    };
    r.mesh = buffer(mesh.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(r.mesh, 0, mesh);
    const colors =
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_SRC;
    const depth = GPUTextureUsage.RENDER_ATTACHMENT;
    r.low = tex("jittered RGB + eye depth", w / 2, h / 2, "rgba16float", colors, 8);
    r.gt = tex("native reference", w, h, "rgba8unorm", colors, 4);
    r.shadow = tex(
      "sun visibility",
      1024,
      1024,
      "depth32float",
      depth | GPUTextureUsage.TEXTURE_BINDING,
      4,
    );
    r.ld = tex("LR z", w / 2, h / 2, "depth24plus", depth, 4);
    r.fd = tex("native z", w, h, "depth24plus", depth, 4);
    r.uniforms = [0, 1].map(() => buffer(176, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
    const mod = await moduleFrom(device, "shaders/scene.wgsl");
    const attributes = [
      { shaderLocation: 0, offset: 0, format: "float32x3" },
      { shaderLocation: 1, offset: 12, format: "float32x3" },
      { shaderLocation: 2, offset: 24, format: "float32x3" },
      { shaderLocation: 3, offset: 36, format: "float32" },
    ];
    const pipeline = (vertex, format, z) =>
      device.createRenderPipelineAsync({
        layout: "auto",
        vertex: { module: mod, entryPoint: vertex, buffers: [{ arrayStride: 40, attributes }] },
        ...(format
          ? { fragment: { module: mod, entryPoint: "shade", targets: [{ format }] } }
          : {}),
        primitive: { topology: "triangle-list" },
        depthStencil: { format: z, depthWriteEnabled: true, depthCompare: "less" },
      });
    [r.sun, r.native, r.input] = await Promise.all([
      pipeline("shadow", null, "depth32float"),
      pipeline("scene", "rgba8unorm", "depth24plus"),
      pipeline("scene", "rgba16float", "depth24plus"),
    ]);
    const shadow = r.shadow.createView(),
      s = device.createSampler({ compare: "less-equal", minFilter: "linear", magFilter: "linear" });
    r.groups = [
      group(device, r.sun, [[0, r.uniforms[0]]]),
      group(device, r.native, [
        [0, r.uniforms[0]],
        [1, shadow],
        [2, s],
      ]),
      group(device, r.input, [
        [0, r.uniforms[1]],
        [1, shadow],
        [2, s],
      ]),
    ];
    r.views = [shadow, r.gt, r.fd, r.low, r.ld].map((v) =>
      v instanceof GPUTexture ? v.createView() : v,
    );
    return r;
  }
  prepare(t, path, reset = false) {
    const cur = camera(this.scene, this.seed, t, this.w / this.h, path),
      phase = jitter(t);
    const m = reprojection(reset || !this.last ? cur : this.last, cur);
    this.last = cur;
    for (const [i, b] of this.uniforms.entries()) {
      const shift = i ? [(4 * phase[0]) / this.w, (-4 * phase[1]) / this.h] : [0, 0];
      this.device.queue.writeBuffer(
        b,
        0,
        new Float32Array([...cur.vp, ...cur.lp, ...cur.light, 0, ...shift, 0, 0, t, i, 0, 0]),
      );
    }
    return { phase, m };
  }
  encode(e, ref = true, stamp = null) {
    const run = (pipeline, bind, cv, dv, clear) => {
      const pass = e.beginRenderPass({
        ...(stamp && pipeline === this.native ? { timestampWrites: stamp } : {}),
        colorAttachments: cv
          ? [{ view: cv, loadOp: "clear", storeOp: "store", clearValue: clear }]
          : [],
        depthStencilAttachment: {
          view: dv,
          depthClearValue: 1,
          depthLoadOp: "clear",
          depthStoreOp: cv ? "discard" : "store",
        },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.setVertexBuffer(0, this.mesh);
      pass.draw(this.count);
      pass.end();
    };
    if (!this.shadowReady) {
      run(this.sun, this.groups[0], null, this.views[0]);
      this.shadowReady = true;
    }
    if (ref) run(this.native, this.groups[1], this.views[1], this.views[2], [0.82, 0.84, 0.83, 1]);
    run(this.input, this.groups[2], this.views[3], this.views[4], [0.82, 0.84, 0.83, 120]);
  }
  destroy() {
    this.resources.forEach((r) => r.destroy());
  }
}
// Copy aligned GPU rows into tightly packed little-endian files for Python.
export async function readTextures(device, items) {
  const e = device.createCommandEncoder();
  const copies = items.map(([tex, bpp]) => {
    const width = tex.width,
      height = tex.height,
      row = width * bpp,
      pitch = Math.ceil(row / 256) * 256;
    const buf = device.createBuffer({
      size: pitch * height,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    e.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: pitch }, [width, height]);
    return { buf, height, row, pitch };
  });
  device.queue.submit([e.finish()]);
  return Promise.all(
    copies.map(async ({ buf, height, row, pitch }) => {
      await buf.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(buf.getMappedRange()),
        out = new Uint8Array(row * height);
      for (let y = 0; y < height; y++) out.set(src.subarray(y * pitch, y * pitch + row), y * row);
      buf.unmap();
      buf.destroy();
      return out;
    }),
  );
}
