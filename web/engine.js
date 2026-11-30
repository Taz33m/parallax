import { Raster, moduleFrom, group } from "./raster.js";
import { Network } from "./network.js";
export class Engine {
  static async create(
    g,
    canvas,
    w,
    h,
    scene = 3,
    seed = 73,
    model = "temporal",
    compareFixed = false,
  ) {
    const e = new Engine(),
      { device } = g;
    Object.assign(e, {
      device,
      w,
      h,
      frame: 0,
      split: 0.5,
      mode: 0,
      path: "orbit",
      canvas,
      seed,
      scene,
    });
    e.raster = await Raster.create(device, w, h, scene, seed);
    e.net = await Network.create(e.raster, model);
    if (compareFixed) e.fixed = await Network.create(e.raster, "fixed");
    canvas.width = w;
    canvas.height = h;
    e.context = canvas.getContext("webgpu");
    const format = navigator.gpu.getPreferredCanvasFormat();
    e.context.configure({ device, format, alphaMode: "opaque" });
    const mod = await moduleFrom(device, "shaders/present.wgsl");
    e.pipe = await device.createRenderPipelineAsync({
      layout: "auto",
      vertex: { module: mod, entryPoint: "screen" },
      fragment: { module: mod, entryPoint: "present", targets: [{ format }] },
    });
    e.disp = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.UNIFORM,
    });
    const s = device.createSampler({ minFilter: "linear", magFilter: "linear" });
    const presentationGroups = (leftFrames) =>
      e.net.frames.map((t, i) =>
        group(device, e.pipe, [
          [0, e.disp],
          [1, (leftFrames?.[i] ?? e.raster.low).createView()],
          [2, t.createView()],
          [3, e.raster.gt.createView()],
          [4, e.net.debug.createView()],
          [5, s],
        ]),
      );
    e.groups = presentationGroups();
    if (e.fixed) e.fixedGroups = presentationGroups(e.fixed.frames);
    e.compareFixed = compareFixed;
    e.phase = [0, 0];
    return e;
  }
  present(enc, stamp) {
    const data = new ArrayBuffer(32);
    new Float32Array(data).set([this.w, this.h, ...this.phase, this.split]);
    new Uint32Array(data)[5] = this.mode;
    new Float32Array(data)[6] = 12;
    new Uint32Array(data)[7] = Number(this.compareFixed);
    this.device.queue.writeBuffer(this.disp, 0, data);
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        },
      ],
      ...(stamp ? { timestampWrites: stamp } : {}),
    });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, (this.compareFixed ? this.fixedGroups : this.groups)[this.net.index]);
    pass.draw(3);
    pass.end();
  }
  draw(query) {
    const enc = this.device.createCommandEncoder();
    const data = this.raster.prepare(this.frame, this.path, this.frame === 0);
    this.phase = data.phase;
    this.raster.encode(enc, true, query ? { querySet: query, beginningOfPassWriteIndex: 0 } : null);
    if (this.fixed) {
      this.fixed.prepare(data, this.frame > 0);
      this.fixed.encode(enc);
    }
    this.net.prepare(data, this.frame > 0);
    this.net.encode(
      enc,
      query ? { querySet: query, beginningOfPassWriteIndex: 1, endOfPassWriteIndex: 2 } : null,
    );
    this.present(enc, query ? { querySet: query, endOfPassWriteIndex: 3 } : null);
    this.device.queue.submit([enc.finish()]);
    this.frame++;
  }
  redraw() {
    const enc = this.device.createCommandEncoder();
    this.present(enc);
    this.device.queue.submit([enc.finish()]);
  }
  destroy() {
    this.raster.destroy();
    this.fixed?.destroy();
    this.net.destroy();
    this.disp.destroy();
  }
  get bytes() {
    return this.raster.bytes + this.net.bytes + (this.fixed?.bytes ?? 0) + 32 + this.w * this.h * 4;
  }
}
