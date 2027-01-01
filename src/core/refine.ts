/**
 * El modelo da la probabilidad a la mitad de la resolución a la que mira. Este
 * filtro guiado por el color de la foto (He et al., "Guided Image Filtering",
 * variante rápida) la amplía a la de trabajo pegando el borde a la orilla.
 */
const SUB = 4;
const RADIUS = 6;
const EPS = 1e-3;

export function refineProbability(
  prob: Float32Array,
  pw: number,
  ph: number,
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
): Uint8Array<ArrayBuffer> {
  const lw = Math.max(2, Math.round(w / SUB));
  const lh = Math.max(2, Math.round(h / SUB));
  const n = lw * lh;
  const [r, g, b] = downsample(rgba, w, h, lw, lh);
  const p = resize(prob, pw, ph, lw, lh);

  const box = (a: Float32Array) => boxMean(a, lw, lh, RADIUS);
  const mul = (a: Float32Array, c: Float32Array) => {
    const o = new Float32Array(n);
    for (let i = 0; i < n; i++) o[i] = a[i] * c[i];
    return o;
  };
  const mr = box(r), mg = box(g), mb = box(b), mp = box(p);
  const rr = box(mul(r, r)), rg = box(mul(r, g)), rb = box(mul(r, b));
  const gg = box(mul(g, g)), gb = box(mul(g, b)), bb = box(mul(b, b));
  const rp = box(mul(r, p)), gp = box(mul(g, p)), bp = box(mul(b, p));

  const ar = new Float32Array(n), ag = new Float32Array(n), ab = new Float32Array(n), c = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s00 = rr[i] - mr[i] * mr[i] + EPS, s01 = rg[i] - mr[i] * mg[i], s02 = rb[i] - mr[i] * mb[i];
    const s11 = gg[i] - mg[i] * mg[i] + EPS, s12 = gb[i] - mg[i] * mb[i], s22 = bb[i] - mb[i] * mb[i] + EPS;
    const v0 = rp[i] - mr[i] * mp[i], v1 = gp[i] - mg[i] * mp[i], v2 = bp[i] - mb[i] * mp[i];
    const i00 = s11 * s22 - s12 * s12, i01 = s02 * s12 - s01 * s22, i02 = s01 * s12 - s02 * s11;
    const i11 = s00 * s22 - s02 * s02, i12 = s01 * s02 - s00 * s12, i22 = s00 * s11 - s01 * s01;
    const det = s00 * i00 + s01 * i01 + s02 * i02;
    ar[i] = (i00 * v0 + i01 * v1 + i02 * v2) / det;
    ag[i] = (i01 * v0 + i11 * v1 + i12 * v2) / det;
    ab[i] = (i02 * v0 + i12 * v1 + i22 * v2) / det;
    c[i] = mp[i] - ar[i] * mr[i] - ag[i] * mg[i] - ab[i] * mb[i];
  }
  const Ar = box(ar), Ag = box(ag), Ab = box(ab), C = box(c);

  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const v = Math.min(lh - 1, Math.max(0, ((y + 0.5) * lh) / h - 0.5));
    const y0 = Math.floor(v), y1 = Math.min(lh - 1, y0 + 1), fy = v - y0;
    for (let x = 0; x < w; x++) {
      const u = Math.min(lw - 1, Math.max(0, ((x + 0.5) * lw) / w - 0.5));
      const x0 = Math.floor(u), x1 = Math.min(lw - 1, x0 + 1), fx = u - x0;
      const i00 = y0 * lw + x0, i01 = y0 * lw + x1, i10 = y1 * lw + x0, i11 = y1 * lw + x1;
      const w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
      const k = (y * w + x) * 4;
      const q =
        ((Ar[i00] * w00 + Ar[i01] * w01 + Ar[i10] * w10 + Ar[i11] * w11) * rgba[k] +
          (Ag[i00] * w00 + Ag[i01] * w01 + Ag[i10] * w10 + Ag[i11] * w11) * rgba[k + 1] +
          (Ab[i00] * w00 + Ab[i01] * w01 + Ab[i10] * w10 + Ab[i11] * w11) * rgba[k + 2]) / 255 +
        (C[i00] * w00 + C[i01] * w01 + C[i10] * w10 + C[i11] * w11);
      out[y * w + x] = q <= 0 ? 0 : q >= 1 ? 255 : Math.round(q * 255);
    }
  }
  return out;
}

/**
 * Quita del mapa la precisión que no cambia ninguna máscara: 32 niveles bastan
 * para el ajuste de sensibilidad, que va del 5 al 95 %. Así ocupa menos de la
 * mitad al comprimirlo, y un lote largo guarda cientos.
 */
export function compact(prob: Uint8Array<ArrayBuffer>): Uint8Array<ArrayBuffer> {
  for (let i = 0; i < prob.length; i++) {
    const p = prob[i];
    prob[i] = p < 13 ? 0 : p > 242 ? 255 : (p & 0xf8) | 4;
  }
  return prob;
}

/** Media por bloques de la foto, con cada canal en 0..1. */
export function downsample(rgba: Uint8ClampedArray, w: number, h: number, lw: number, lh: number): Float32Array[] {
  const n = lw * lh;
  const out = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  const count = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const ly = Math.min(lh - 1, Math.floor((y * lh) / h)) * lw;
    for (let x = 0; x < w; x++) {
      const i = ly + Math.min(lw - 1, Math.floor((x * lw) / w));
      const k = (y * w + x) * 4;
      out[0][i] += rgba[k];
      out[1][i] += rgba[k + 1];
      out[2][i] += rgba[k + 2];
      count[i]++;
    }
  }
  for (const ch of out) for (let i = 0; i < n; i++) ch[i] /= Math.max(1, count[i]) * 255;
  return out;
}

/** Interpolación bilineal. */
export function resize(src: Float32Array, sw: number, sh: number, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const v = Math.min(sh - 1, Math.max(0, ((y + 0.5) * sh) / h - 0.5));
    const y0 = Math.floor(v), y1 = Math.min(sh - 1, y0 + 1), fy = v - y0;
    for (let x = 0; x < w; x++) {
      const u = Math.min(sw - 1, Math.max(0, ((x + 0.5) * sw) / w - 0.5));
      const x0 = Math.floor(u), x1 = Math.min(sw - 1, x0 + 1), fx = u - x0;
      out[y * w + x] =
        (src[y0 * sw + x0] * (1 - fx) + src[y0 * sw + x1] * fx) * (1 - fy) +
        (src[y1 * sw + x0] * (1 - fx) + src[y1 * sw + x1] * fx) * fy;
    }
  }
  return out;
}

/** Media en ventana cuadrada (recortada en los bordes) en tiempo lineal. */
export function boxMean(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const o = y * w;
    let sum = 0;
    for (let x = 0; x < Math.min(r, w); x++) sum += src[o + x];
    for (let x = 0; x < w; x++) {
      if (x + r < w) sum += src[o + x + r];
      if (x - r - 1 >= 0) sum -= src[o + x - r - 1];
      tmp[o + x] = sum / (Math.min(w - 1, x + r) - Math.max(0, x - r) + 1);
    }
  }
  const col = new Float64Array(w);
  for (let y = 0; y < Math.min(r, h); y++) for (let x = 0; x < w; x++) col[x] += tmp[y * w + x];
  for (let y = 0; y < h; y++) {
    const inside = Math.min(h - 1, y + r) - Math.max(0, y - r) + 1;
    for (let x = 0; x < w; x++) {
      if (y + r < h) col[x] += tmp[(y + r) * w + x];
      if (y - r - 1 >= 0) col[x] -= tmp[(y - r - 1) * w + x];
      out[y * w + x] = col[x] / inside;
    }
  }
  return out;
}

/**
 * Fracción de la foto en la que el modelo no se decide. En las orillas siempre
 * hay una franja estrecha de duda; solo cuentan las zonas más anchas que eso.
 */
export function doubtful(prob: Float32Array, w: number, h: number): number {
  const CELL = 8;
  const cols = Math.floor(w / CELL), rows = Math.floor(h / CELL);
  let cells = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let n = 0;
      for (let y = r * CELL; y < (r + 1) * CELL; y++) {
        for (let i = y * w + c * CELL, end = i + CELL; i < end; i++) if (prob[i] > 0.2 && prob[i] < 0.8) n++;
      }
      if (n > CELL * CELL * 0.8) cells++;
    }
  }
  return cells / Math.max(1, cols * rows);
}
