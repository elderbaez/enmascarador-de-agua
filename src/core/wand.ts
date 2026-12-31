import { boxMean } from './refine';
import { flipSmallRegions } from './mask';

/**
 * Varita: selecciona la zona conexa parecida al punto pulsado. Además del color
 * compara la textura local, porque el agua verde y la hierba comparten color
 * pero no rugosidad.
 */
export interface WandFeatures {
  w: number;
  h: number;
  channels: Float32Array[];
}

const WEIGHTS = [0.55, 1.3, 1.3, 1.1]; // luz, azul, rojo, textura

export function wandFeatures(rgba: Uint8ClampedArray, w: number, h: number): WandFeatures {
  const n = w * h;
  const l = new Float32Array(n), cb = new Float32Array(n), cr = new Float32Array(n), l2 = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    l[i] = y;
    l2[i] = y * y;
    cb[i] = b - y;
    cr[i] = r - y;
  }
  const mean = boxMean(l, w, h, 3);
  const texture = boxMean(l2, w, h, 3);
  for (let i = 0; i < n; i++) texture[i] = Math.sqrt(Math.max(0, texture[i] - mean[i] * mean[i]));
  const channels = [boxMean(l, w, h, 2), boxMean(cb, w, h, 2), boxMean(cr, w, h, 2), boxMean(texture, w, h, 2)];
  channels.forEach((c, k) => {
    for (let i = 0; i < n; i++) c[i] *= WEIGHTS[k];
  });
  return { w, h, channels };
}

export function wandSelect(f: WandFeatures, sx: number, sy: number, tolerance: number): Uint8Array {
  const { w, h, channels } = f;
  const seed = channels.map((c) => {
    let sum = 0, n = 0;
    for (let y = Math.max(0, sy - 3); y <= Math.min(h - 1, sy + 3); y++) {
      for (let x = Math.max(0, sx - 3); x <= Math.min(w - 1, sx + 3); x++) (sum += c[y * w + x]), n++;
    }
    return sum / n;
  });
  const max = tolerance * tolerance;
  const [c0, c1, c2, c3] = channels;
  const similar = (i: number) =>
    (c0[i] - seed[0]) ** 2 + (c1[i] - seed[1]) ** 2 + (c2[i] - seed[2]) ** 2 + (c3[i] - seed[3]) ** 2 <= max;

  const out = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  let head = 0, tail = 0;
  const push = (i: number) => {
    if (!out[i] && similar(i)) (out[i] = 1), (queue[tail++] = i);
  };
  out[sy * w + sx] = 1;
  queue[tail++] = sy * w + sx;
  while (head < tail) {
    const i = queue[head++];
    const x = i % w;
    if (x > 0) push(i - 1);
    if (x < w - 1) push(i + 1);
    if (i >= w) push(i - w);
    if (i < w * (h - 1)) push(i + w);
  }
  flipSmallRegions(out, w, h, 0, Math.min(w * h * 0.0005, tail)); // destellos
  return out;
}
