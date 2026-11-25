// Column-major matrices use WebGPU's [0, 1] clip-space depth convention.
const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const norm = (a) => a.map((v) => v / Math.hypot(...a));
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
function multiply(a, b) {
  return Array.from({ length: 16 }, (_, i) =>
    [0, 1, 2, 3].reduce((s, k) => s + a[k * 4 + (i % 4)] * b[(i >> 2) * 4 + k], 0),
  );
}
function inverse(m) {
  const rows = Array.from({ length: 4 }, (_, r) => [
    ...Array.from({ length: 4 }, (_, c) => m[c * 4 + r]),
    ...Array.from({ length: 4 }, (_, c) => +(r === c)),
  ]);
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(rows[r][c]) > Math.abs(rows[p][c])) p = r;
    [rows[c], rows[p]] = [rows[p], rows[c]];
    const d = rows[c][c];
    rows[c] = rows[c].map((v) => v / d);
    for (let r = 0; r < 4; r++)
      if (r !== c) {
        const d = rows[r][c];
        rows[r] = rows[r].map((v, i) => v - d * rows[c][i]);
      }
  }
  return Array.from({ length: 16 }, (_, i) => rows[i % 4][4 + (i >> 2)]);
}
function lookAt(eye, at) {
  const z = norm(sub(eye, at)),
    x = norm(cross([0, 1, 0], z)),
    y = cross(z, x);
  return [
    x[0],
    y[0],
    z[0],
    0,
    x[1],
    y[1],
    z[1],
    0,
    x[2],
    y[2],
    z[2],
    0,
    -dot(x, eye),
    -dot(y, eye),
    -dot(z, eye),
    1,
  ];
}
export function random(seed) {
  let n = seed >>> 0;
  return () => {
    n = (Math.imul(n, 1664525) + 1013904223) >>> 0;
    return n / 4294967296;
  };
}
export const sceneNames = ["Relay Hall", "Step Garden", "Signal Yard", "Meridian Court"];
export function camera(scene, seed, frame, aspect, path = "orbit") {
  const rnd = random(seed * 97 + scene),
    phase = rnd() * 6.28,
    dist = 15 + rnd() * 3,
    lift = 4 + rnd() * 2;
  const t = frame / 60;
  const a =
    0.19 +
    Math.sin(phase) * 0.32 +
    (path === "static"
      ? 0
      : path === "pan"
        ? 0.78 * Math.sin(t * 2.7)
        : 0.34 * (Math.sin(t * 0.26 + phase) - Math.sin(phase)));
  const at = [0, 2.15, -0.7],
    eye = [dist * Math.sin(a), lift, dist * Math.cos(a)];
  const f = 2.05,
    n = 0.1,
    h = 120;
  const vp = multiply(
    [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, h / (n - h), -1, 0, 0, (n * h) / (n - h), 0],
    lookAt(eye, at),
  );
  const light = norm([-0.55 - rnd() * 0.55, 0.88 + rnd() * 0.45, 0.22 + rnd() * 0.5]);
  const lp = multiply(
    [1 / 28, 0, 0, 0, 0, 1 / 28, 0, 0, 0, 0, -1 / 110, 0, 0, 0, 0, 1],
    lookAt(
      light.map((v) => v * 50),
      [0, 0, 0],
    ),
  );
  return { vp, inv: inverse(vp), lp, light };
}
export const reprojection = (prev, cur) => multiply(prev.vp, cur.inv);
const halton = (i, b) => {
  let v = 0,
    f = 1;
  while (i) {
    f /= b;
    v += f * (i % b);
    i = Math.floor(i / b);
  }
  return v;
};
export const jitter = (t) => [halton(1 + (t % 16), 2) - 0.5, halton(1 + (t % 16), 3) - 0.5];

// Meshes share one static interleaved buffer. Material IDs select analytic surface detail.
export function geometry(scene) {
  const verts = [];
  const vertex = (p, n, c, m) => verts.push(...p, ...n, ...c, m);
  const ivory = [0.79, 0.76, 0.67],
    chalk = [0.91, 0.88, 0.77],
    grey = [0.46, 0.48, 0.46],
    black = [0.13, 0.15, 0.15];
  const orange = [0.9, 0.265, 0.095],
    clay = [0.63, 0.28, 0.18],
    sage = [0.32, 0.48, 0.45],
    blue = [0.24, 0.38, 0.51];
  function quad(a, b, c, d, n, col, m = 0) {
    for (const p of [a, b, c, a, c, d]) vertex(p, n, col, m);
  }
  function box(x, y, z, w, h, d, col, m = 0) {
    const v = (i, j, k) => [x + (i - 0.5) * w, y + j * h, z + (k - 0.5) * d];
    for (const [axis, i, n] of [
      [0, 0, [-1, 0, 0]],
      [0, 1, [1, 0, 0]],
      [1, 0, [0, -1, 0]],
      [1, 1, [0, 1, 0]],
      [2, 0, [0, 0, -1]],
      [2, 1, [0, 0, 1]],
    ]) {
      const points = [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
      ].map(([a, b]) => {
        const q = [];
        q[axis] = i;
        q[(axis + 1) % 3] = a;
        q[(axis + 2) % 3] = b;
        return v(...q);
      });
      quad(...points, n, col, m);
    }
  }
  function drum(x, y, z, r, h, col, segments = 64) {
    for (let i = 0; i < segments; i++) {
      const a = (i * 2 * Math.PI) / segments,
        b = ((i + 1) * 2 * Math.PI) / segments;
      const p = (k, dy) => [x + r * Math.cos(k), y + dy, z + r * Math.sin(k)];
      const normal = (k) => [Math.cos(k), 0, Math.sin(k)];
      for (const [k, dy] of [
        [a, 0],
        [b, 0],
        [b, h],
        [a, 0],
        [b, h],
        [a, h],
      ])
        vertex(p(k, dy), normal(k), col, 0);
      for (const q of [[x, y + h, z], p(a, h), p(b, h)]) vertex(q, [0, 1, 0], col, 0);
    }
  }
  function ring(x, y, z, r, t, rot, col) {
    const point = (a, b) => {
      const radial = r + t * Math.cos(b),
        nx = Math.cos(a) * Math.cos(b),
        nz = Math.sin(b);
      const xx = radial * Math.cos(a),
        zz = t * Math.sin(b);
      return [
        [
          x + xx * Math.cos(rot) + zz * Math.sin(rot),
          y + radial * Math.sin(a),
          z - xx * Math.sin(rot) + zz * Math.cos(rot),
        ],
        [
          nx * Math.cos(rot) + nz * Math.sin(rot),
          Math.sin(a) * Math.cos(b),
          -nx * Math.sin(rot) + nz * Math.cos(rot),
        ],
      ];
    };
    for (let i = 0; i < 96; i++)
      for (let j = 0; j < 20; j++)
        for (const [di, dj] of [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 0],
          [1, 1],
          [0, 1],
        ]) {
          const [p, n] = point(((i + di) * Math.PI) / 48, ((j + dj) * Math.PI) / 10);
          vertex(p, n, col, 0);
        }
  }
  box(0, -0.36, 0, 110, 0.36, 100, ivory, 1);
  if (scene === 3) {
    // Held-out geometry: a vermilion oculus in a terraced travertine court.
    for (let i = 0; i < 5; i++)
      box(-1.2, i * 0.19, -1.9 - i * 0.28, 9.6 - i * 0.35, 0.19, 5.4 - i * 0.48, chalk, 2);
    ring(-1.65, 3.43, -2.0, 2.22, 0.47, -0.2, orange);
    box(1.8, 0.95, -2.4, 1.05, 4.6, 1.25, black, 3);
    for (let i = 0; i < 12; i++) box(-11 + i * 0.52, 0, -6.7, 0.24, 6.3, 2.6, ivory, 2);
    box(-7.9, 6.3, -6.7, 6.4, 0.35, 2.6, chalk);
    for (let i = 0; i < 10; i++) box(5.0 + i * 0.55, 0, -5.8, 0.24, 3.8 + i * 0.3, 2.4, grey, 2);
    box(2.2, 0, -10, 18, 1.15, 1.6, clay, 2);
    drum(4.8, 0, 0.8, 1.1, 1.0, ivory);
    for (let i = 0; i < 5; i++) box(-9 + i * 0.58, 0, 1.4, 0.26, 1.8, 0.28, black);
  } else if (scene === 0) {
    for (let i = 0; i < 7; i++) {
      box(-7 + i * 2.3, 0, -4, 0.72, 4.6, 1.25, clay, 2);
      box(-7 + i * 2.3, 4.6, -4, 2.4, 0.5, 1.5, ivory);
    }
    for (let i = 0; i < 4; i++) drum(-3.3 + i * 2.1, 0, (i % 2) - 0.8, 0.73, 1.2 + i * 0.5, blue);
  } else if (scene === 1) {
    for (let i = 0; i < 9; i++)
      box(-4 + i * 0.8, 0, -1.4 + i * 0.27, 1.25, 0.6 + i * 0.55, 4.5, sage, 2);
    for (let i = 0; i < 5; i++) drum(-7 + i * 3.2, 0, -6.7, 1.15, 2 + (i % 3), chalk);
    ring(-4, 2.2, 1, 1.5, 0.25, 0.5, clay);
  } else {
    for (let i = 0; i < 4; i++) {
      drum(-5 + i * 3, 0, -2.4 + (i % 2), 1, 1 + i * 0.38, black);
      drum(-5 + i * 3, 1 + i * 0.38, -2.4 + (i % 2), 0.64, 2.2, orange);
    }
    for (let i = 0; i < 17; i++) box(-8 + i, 0, -7, 0.16, 5, 0.28, blue);
    box(0, 4.7, -7, 17, 0.3, 1, grey);
  }
  // Distant skyline gives lateral pans and foreground occlusion depth complexity.
  const rnd = random(703 + scene * 121);
  for (let i = 0; i < 38; i++) {
    const x = -47 + i * 2.6,
      z = -18 - rnd() * 14,
      h = 2 + rnd() * 7;
    box(x, 0, z, 1.3 + rnd() * 3, h, 2.8, [0.55 + rnd() * 0.11, 0.56 + rnd() * 0.1, 0.56], 2);
  }
  return new Float32Array(verts);
}
