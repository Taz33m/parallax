enable f16;

// NHWC with four half channels per vector. The decoder concatenates a lateral
// skip after nearest-neighbor upsampling. Each dispatch computes one full layer.
struct Layer {
  src: vec4u,      // width, height, source channel packs, skip channel packs
  dst: vec4u,      // width, height, output channel packs, convolution stride
  offsets: vec4u,  // packed weight offset, bias offset, decoder flag, ReLU flag
}
@group(0) @binding(0) var<uniform> layer: Layer;
@group(0) @binding(1) var<storage, read> input: array<vec4h>;
@group(0) @binding(2) var<storage, read> skip: array<vec4h>;
@group(0) @binding(3) var<storage, read> weights: array<vec4h>;
@group(0) @binding(4) var<storage, read_write> output: array<vec4h>;

@compute @workgroup_size(64)
fn conv(@builtin(global_invocation_id) id: vec3u) {
  let linear = id.x;
  let packs = layer.dst.z;
  if (linear >= layer.dst.x * layer.dst.y * packs) { return; }
  let outputPack = linear % packs;
  let cell = linear / packs;
  let pixel = vec2i(i32(cell % layer.dst.x), i32(cell / layer.dst.x));
  let decoder = layer.offsets.z != 0u;
  let channels = layer.src.z + layer.src.w;
  let bounds = vec2i(select(layer.src.xy, layer.dst.xy, decoder));
  var sum = weights[layer.offsets.y + outputPack];

  for (var ky = 0; ky < 3; ky++) {
    for (var kx = 0; kx < 3; kx++) {
      let p = pixel * i32(layer.dst.w) + vec2i(kx - 1, ky - 1);
      if (any(p < vec2i(0)) || any(p >= bounds)) { continue; }
      let q = vec2u(p);
      let src = select(q, q / 2u, decoder);
      let base = (src.y * layer.src.x + src.x) * layer.src.z;
      let lateral = (q.y * layer.dst.x + q.x) * layer.src.w;
      var wi = layer.offsets.x + ((outputPack * 9u + u32(ky * 3 + kx)) * channels) * 4u;
      for (var c = 0u; c < channels; c++) {
        var v: vec4h;
        if (c < layer.src.z) {
          v = input[base + c];
        } else {
          v = skip[lateral + c - layer.src.z];
        }
        sum = fma(weights[wi], v.xxxx, sum);
        sum = fma(weights[wi + 1u], v.yyyy, sum);
        sum = fma(weights[wi + 2u], v.zzzz, sum);
        sum = fma(weights[wi + 3u], v.wwww, sum);
        wi += 4u;
      }
    }
  }
  if (layer.offsets.w != 0u) { sum = max(sum, vec4h(0)); }
  output[linear] = sum;
}
