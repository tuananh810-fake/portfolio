// TinyMobileFaceNet in plain JavaScript. Every step uses whole numbers, like the Python golden model.
(function (root) {
  "use strict";
  const SHIFT = 65536;

  function parseModel(meta, buffer) {
    const channels = meta.layers.reduce((n, l) => n + l[2], 0);
    const alphas = meta.layers.reduce((n, l) => n + (l[7] ? l[2] : 0), 0);
    const bias = new Int32Array(buffer, 0, channels);
    const mult = new Int32Array(buffer, channels * 4, channels);
    const prelu = new Int8Array(buffer, channels * 8, alphas);
    const weights = new Int8Array(buffer, channels * 8 + alphas);
    let w = 0, c = 0, a = 0;
    const layers = meta.layers.map(([name, inC, outC, k, stride, pad, groups, hasPrelu]) => {
      const count = outC * (inC / groups) * k * k;
      const layer = {
        name, inC, outC, k, stride, pad, groups,
        w: weights.subarray(w, w + count), b: bias.subarray(c, c + outC), m: mult.subarray(c, c + outC),
        a: hasPrelu ? prelu.subarray(a, a + outC) : null
      };
      w += count; c += outC; if (hasPrelu) a += outC;
      return layer;
    });
    return { layers, res2: meta.res2, res4: meta.res4 };
  }

  // x is channels first: x[c * size * size + row * size + col]
  function conv(x, size, L) {
    const { inC, outC, k, stride, pad, groups } = L;
    const out = Math.floor((size + 2 * pad - k) / stride) + 1;
    const y = new Int8Array(outC * out * out);
    const perGroup = inC / groups, outPerGroup = outC / groups;
    for (let o = 0; o < outC; o++) {
      const first = Math.floor(o / outPerGroup) * perGroup;
      const base = o * perGroup * k * k, mult = L.m[o], alpha = L.a ? L.a[o] : 0;
      for (let r = 0; r < out; r++) for (let c = 0; c < out; c++) {
        let acc = L.b[o];
        for (let i = 0; i < perGroup; i++) {
          const plane = (first + i) * size * size, wi = base + i * k * k;
          for (let kr = 0; kr < k; kr++) {
            const row = r * stride - pad + kr;
            if (row < 0 || row >= size) continue;
            for (let kc = 0; kc < k; kc++) {
              const col = c * stride - pad + kc;
              if (col >= 0 && col < size) acc += x[plane + row * size + col] * L.w[wi + kr * k + kc];
            }
          }
        }
        // acc * mult stays far below 2^53, so a double holds it exactly
        let v = acc >= 0 ? Math.floor((acc * mult + 32768) / SHIFT) : -Math.floor((-acc * mult + 32768) / SHIFT);
        if (L.a && v < 0) v = Math.floor((v * alpha) / 128);
        y[o * out * out + r * out + c] = v > 127 ? 127 : v < -127 ? -127 : v;
      }
    }
    return { x: y, size: out };
  }

  function residual(skip, branch, [ms, mb]) {
    const y = new Int8Array(skip.length);
    for (let i = 0; i < y.length; i++) {
      const acc = skip[i] * ms + branch[i] * mb;
      const v = acc >= 0 ? (acc + 16384) >> 15 : -((-acc + 16384) >> 15);
      y[i] = v > 127 ? 127 : v < -127 ? -127 : v;
    }
    return y;
  }

  /** Runs all 18 layers. onLayer(name, values) is optional. Returns 128 signed bytes. */
  function run(model, input, onLayer) {
    let s = { x: input, size: 32 }, skip = null;
    model.layers.forEach((L, i) => {
      if (i === 6 || i === 12) skip = s.x;
      s = conv(s.x, s.size, L);
      if (onLayer) onLayer(L.name, s.x);
      if (i === 8 || i === 14) {
        s.x = residual(skip, s.x, i === 8 ? model.res2 : model.res4);
        if (onLayer) onLayer(i === 8 ? "RES_stage2_out" : "RES_stage4_out", s.x);
      }
    });
    return s.x;
  }

  /** 64x64 RGBA pixels to the 12x32x32 whole-number input. */
  function toInput(rgba, flip) {
    const x = new Int8Array(12 * 32 * 32);
    for (let r = 0; r < 64; r++) for (let c = 0; c < 64; c++) {
      const src = (r * 64 + (flip ? 63 - c : c)) * 4, block = (r % 2) * 2 + (c % 2);
      for (let ch = 0; ch < 3; ch++) {
        const v = ((rgba[src + ch] - 127.5) / 128) * 127;
        const n = v >= 0 ? Math.floor(v + 0.5) : -Math.floor(-v + 0.5);
        x[(block * 3 + ch) * 1024 + (r >> 1) * 32 + (c >> 1)] = n;
      }
    }
    return x;
  }

  function normalise(v) {
    let sum = 0;
    for (const n of v) sum += n * n;
    const len = Math.sqrt(sum) || 1;
    return Float64Array.from(v, (n) => n / len);
  }

  /** Same recipe as the LFW test: the photo and its mirror image, added, then scaled to length 1. */
  function embed(model, rgba) {
    const a = normalise(run(model, toInput(rgba, false))), b = normalise(run(model, toInput(rgba, true)));
    return normalise(a.map((n, i) => n + b[i]));
  }

  const similarity = (a, b) => a.reduce((sum, n, i) => sum + n * b[i], 0);

  function crc32(bytes) {
    let crc = -1;
    for (const raw of bytes) {
      crc ^= raw & 255;
      for (let i = 0; i < 8; i++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
    return (crc ^ -1) >>> 0;
  }

  /** Best rotation, scale and shift (no stretching) from points "from" to points "to". */
  function similarityTransform(from, to) {
    const n = from.length, mean = (p, k) => p.reduce((s, q) => s + q[k], 0) / n;
    const fx = mean(from, 0), fy = mean(from, 1), tx = mean(to, 0), ty = mean(to, 1);
    let a = 0, b = 0, d = 0;
    for (let i = 0; i < n; i++) {
      const x = from[i][0] - fx, y = from[i][1] - fy, u = to[i][0] - tx, v = to[i][1] - ty;
      a += x * u + y * v; b += x * v - y * u; d += x * x + y * y;
    }
    a /= d; b /= d;
    return [a, b, -b, a, tx - a * fx + b * fy, ty - b * fx - a * fy];
  }

  /** Area average from 112x112 to 64x64, like OpenCV INTER_AREA. */
  function shrink(rgba) {
    const S = 112, D = 64, k = S / D, tmp = new Float64Array(D * S * 3), out = new Uint8ClampedArray(D * D * 4);
    const span = (i) => {
      const a = i * k, b = (i + 1) * k, list = [];
      for (let p = Math.floor(a); p < Math.min(S, Math.ceil(b - 1e-9)); p++) list.push([p, (Math.min(b, p + 1) - Math.max(a, p)) / k]);
      return list;
    };
    const spans = Array.from({ length: D }, (_, i) => span(i));
    for (let r = 0; r < S; r++) for (let c = 0; c < D; c++) for (const [p, w] of spans[c]) for (let ch = 0; ch < 3; ch++) tmp[(r * D + c) * 3 + ch] += w * rgba[(r * S + p) * 4 + ch];
    for (let r = 0; r < D; r++) for (let c = 0; c < D; c++) {
      const o = (r * D + c) * 4;
      for (let ch = 0; ch < 3; ch++) out[o + ch] = spans[r].reduce((s, [p, w]) => s + w * tmp[(p * D + c) * 3 + ch], 0);
      out[o + 3] = 255;
    }
    return out;
  }

  // Where eyes, nose and mouth corners sit in the 112x112 crop the model was trained on
  const FACE_POINTS = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

  const api = { parseModel, run, toInput, embed, similarity, crc32, similarityTransform, shrink, FACE_POINTS };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.TinyFace = api;
})(typeof self !== "undefined" ? self : this);
