enable f16;

struct Params {
  previousFromCurrent: mat4x4f,
  dims: vec4u,  // output width/height, coefficient field width/height
  phase: vec2f, // projection displacement in low-resolution pixels
  ready: u32,
  temporal: u32,
}

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var low: texture_2d<f32>;
@group(0) @binding(2) var previous: texture_2d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var<storage, read_write> features: array<vec4h>;
@group(0) @binding(5) var<storage, read> field: array<vec4h>;
@group(0) @binding(6) var output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var rejections: texture_storage_2d<rgba8unorm, write>;

struct Sample {
  color: vec3f,
  depth: f32,
  history: vec3f,
  valid: f32,
  motion: vec2f,
  center: vec2i,
}

fn inputs(pixel: vec2u) -> Sample {
  let size = vec2f(u.dims.xy);
  let uv = (vec2f(pixel) + 0.5) / size;
  // Taking floor in texel space makes half-texel jitter ties deterministic.
  let samplePixel = (vec2f(pixel) + 0.5) * 0.5 + u.phase;
  let sampleUV = samplePixel / vec2f(textureDimensions(low));
  let bounds = vec2i(textureDimensions(low)) - 1;
  let center = clamp(vec2i(floor(samplePixel)), vec2i(0), bounds);
  let depth = textureLoad(low, center, 0).a;
  let color = textureSampleLevel(low, linearSampler, sampleUV, 0).rgb;

  // For near=0.1, far=120, NDC depth is A - B / eyeDepth.
  // Sky approaches A at infinity so inverse projection yields a world direction.
  let sky = depth >= 119.99;
  let ndcDepth = 120.0 / 119.9 - select((12.0 / 119.9) / depth, 0.0, sky);
  let clip = vec4f(uv * vec2f(2, -2) + vec2f(-1, 1), ndcDepth, 1) * depth;
  let oldClip = u.previousFromCurrent * clip;
  let oldUV = oldClip.xy / max(oldClip.w, 0.001) * vec2f(0.5, -0.5) + 0.5;
  let oldPixel = clamp(vec2i(oldUV * size), vec2i(0), vec2i(u.dims.xy) - 1);
  let stored = textureLoad(previous, oldPixel, 0).a;
  let matchesDepth = abs(stored - oldClip.w) < 0.035 + 0.012 * oldClip.w;
  let valid = u.ready * u.temporal != 0u
      && all(oldUV >= vec2f(0)) && all(oldUV < vec2f(1)) && oldClip.w > 0.0
      && select(matchesDepth, stored >= 119.99, sky);

  let history = textureSampleLevel(previous, linearSampler, oldUV, 0).rgb;
  return Sample(color, depth, history, f32(valid), oldUV - uv, center);
}

@compute @workgroup_size(8, 8)
fn pack(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= u.dims.zw)) { return; }
  let sample = inputs(min(id.xy * 16u + 8u, u.dims.xy - 1u));
  let i = (id.y * u.dims.z + id.x) * 3u;
  features[i] = vec4h(vec4f(sample.color, sample.depth / 120.0));
  features[i + 1u] = vec4h(vec4f(
    clamp(sample.motion * 40.0, vec2f(-1), vec2f(1)), sample.valid, u.phase.x));
  features[i + 2u] = vec4h(vec4f(sample.history * sample.valid, u.phase.y));
}

fn coefficients(pixel: vec2i) -> vec4f {
  let cell = vec2u(clamp(pixel, vec2i(0), vec2i(u.dims.zw) - 1));
  return vec4f(field[cell.y * u.dims.z + cell.x]);
}

override fixedField: bool = false;
fn coefficientLogits(pixel: vec2i) -> vec4f {
  if (fixedField) { return vec4f(field[0]); }
  let grid = (vec2f(pixel) + 0.5) / 16.0 - 0.5;
  let cell = vec2i(floor(grid));
  let fraction = fract(grid);
  return mix(
    mix(coefficients(cell), coefficients(cell + vec2i(1, 0)), fraction.x),
    mix(coefficients(cell + vec2i(0, 1)), coefficients(cell + vec2i(1)), fraction.x),
    fraction.y);
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= u.dims.xy)) { return; }
  let pixel = vec2i(id.xy);
  let sample = inputs(id.xy);

  let logits = coefficientLogits(pixel);
  let coeff = 1.0 / (1.0 + exp(-logits));

  var minimum = vec3f(1);
  var maximum = vec3f(0);
  var sum = vec3f(0);
  var squares = vec3f(0);
  let limit = vec2i(textureDimensions(low)) - 1;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let neighbor = clamp(sample.center + vec2i(x, y), vec2i(0), limit);
      let color = textureLoad(low, neighbor, 0).rgb;
      minimum = min(minimum, color);
      maximum = max(maximum, color);
      sum += color;
      squares += color * color;
    }
  }
  let mean = sum / 9.0;
  let deviation = sqrt(max(squares / 9.0 - mean * mean, vec3f(0.000001)));
  let radius = 1.0 + 1.5 * coeff.w;
  let clipped = clamp(sample.history,
    max(minimum, mean - radius * deviation), min(maximum, mean + radius * deviation));

  let flat = exp(-4.0 * dot(deviation, vec3f(1)));
  let spatial = sample.color + (mean - sample.color)
      * (coeff.x * flat - 0.55 * tanh(logits.y) * (1.0 - flat));
  let rgb = mix(spatial, clipped, 0.96 * coeff.z * sample.valid);
  textureStore(output, pixel, vec4f(clamp(rgb, vec3f(0), vec3f(1)), sample.depth));

  let clamped = any(abs(sample.history - clipped) > vec3f(0.001));
  let speed = min(length(sample.motion * vec2f(u.dims.xy)) / 24.0, 1.0);
  textureStore(rejections, pixel, vec4f(1.0 - sample.valid, sample.valid * f32(clamped), speed, 1));
}
