import { moduleFrom, group } from "./raster.js";
import { loadAsset } from "./assets.js";
export class Network {
  static async create(raster, name = "temporal") {
    const net = new Network(),
      { device, w, h } = raster;
    Object.assign(net, {
      device,
      w,
      h,
      bytes: 0,
      resources: [],
      steps: [],
      index: 0,
      temporal: name !== "spatial",
      fixed: name === "fixed",
    });
    const buffer = (size, usage, data) => {
      const b = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
      net.resources.push(b);
      net.bytes += size;
      if (data) device.queue.writeBuffer(b, 0, data);
      return b;
    };
    const fetchModel = (ext) => loadAsset("models/" + name + ext);
    const layout = await (await fetchModel(".json")).json(),
      blob = await (await fetchModel(".f16")).arrayBuffer();
    if (blob.byteLength !== layout.params * 2) throw Error("Weight length mismatch");
    const weights = buffer(blob.byteLength, GPUBufferUsage.STORAGE, blob);
    const mod = await moduleFrom(device, "shaders/reconstruction.wgsl");
    const make = (module, entryPoint, constants = {}) =>
      device.createComputePipelineAsync({
        layout: "auto",
        compute: { module, entryPoint, constants },
      });
    net.resolve = await make(mod, "resolve", { fixedField: net.fixed });
    if (!net.fixed) {
      net.pack = await make(mod, "pack");
      net.conv = await make(await moduleFrom(device, "shaders/convolution.wgsl"), "conv");
    }
    const makeTex = (format) => {
      const t = device.createTexture({
        size: [w, h],
        format,
        usage:
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_SRC,
      });
      net.resources.push(t);
      net.bytes += w * h * (format === "rgba16float" ? 8 : 4);
      return t;
    };
    net.frames = [makeTex("rgba16float"), makeTex("rgba16float")];
    net.debug = makeTex("rgba8unorm");
    net.uniform = buffer(96, GPUBufferUsage.UNIFORM);
    net.fw = Math.ceil(w / 16);
    net.fh = Math.ceil(h / 16);
    const alloc = (width, height, ch) => ({
      w: width,
      h: height,
      ch,
      b: buffer(width * height * ch * 2, GPUBufferUsage.STORAGE),
    });
    const first = net.fixed ? { b: weights } : alloc(net.fw, net.fh, 12);
    let src = first;
    const skips = [first];
    for (const [i, l] of (layout.layers ?? []).entries()) {
      const skip = i >= 6 ? skips[9 - i] : null;
      const dst = alloc(
        skip?.w || Math.ceil(src.w / l.stride),
        skip?.h || Math.ceil(src.h / l.stride),
        l.output,
      );
      const data = new Uint32Array([
        src.w,
        src.h,
        src.ch / 4,
        skip ? skip.ch / 4 : 0,
        dst.w,
        dst.h,
        dst.ch / 4,
        l.stride,
        l.weight,
        l.bias,
        +!!skip,
        +(i < 9),
      ]);
      const params = buffer(48, GPUBufferUsage.UNIFORM, data);
      net.steps.push({
        bind: group(device, net.conv, [
          [0, params],
          [1, src.b],
          [2, (skip || src).b],
          [3, weights],
          [4, dst.b],
        ]),
        groups: Math.ceil((dst.w * dst.h * dst.ch) / 256),
      });
      if (i < 4) skips.push(dst);
      src = dst;
    }
    const linear = device.createSampler({ minFilter: "linear", magFilter: "linear" });
    net.bindings = net.frames.map((t, i) => {
      const base = [
        [0, net.uniform],
        [1, raster.low.createView()],
        [2, t.createView()],
        [3, linear],
      ];
      return [
        net.fixed ? null : group(device, net.pack, [...base, [4, first.b]]),
        group(device, net.resolve, [
          ...base,
          [5, src.b],
          [6, net.frames[1 - i].createView()],
          [7, net.debug.createView()],
        ]),
      ];
    });
    return net;
  }
  prepare({ phase, m }, ready) {
    const data = new ArrayBuffer(96);
    new Float32Array(data).set(m);
    new Uint32Array(data, 64, 4).set([this.w, this.h, this.fw, this.fh]);
    new Float32Array(data, 80, 2).set(phase);
    new Uint32Array(data, 88, 2).set([+ready, +this.temporal]);
    this.device.queue.writeBuffer(this.uniform, 0, data);
  }
  encode(e, timestamps) {
    const p = e.beginComputePass(timestamps ? { timestampWrites: timestamps } : {});
    const [pack, resolve] = this.bindings[this.index];
    if (!this.fixed) {
      p.setPipeline(this.pack);
      p.setBindGroup(0, pack);
      p.dispatchWorkgroups(Math.ceil(this.fw / 8), Math.ceil(this.fh / 8));
      p.setPipeline(this.conv);
      for (const s of this.steps) {
        p.setBindGroup(0, s.bind);
        p.dispatchWorkgroups(s.groups);
      }
    }
    p.setPipeline(this.resolve);
    p.setBindGroup(0, resolve);
    p.dispatchWorkgroups(Math.ceil(this.w / 8), Math.ceil(this.h / 8));
    p.end();
    this.index = 1 - this.index;
    return this.frames[this.index];
  }
  destroy() {
    this.resources.forEach((r) => r.destroy());
  }
}
