/**
 * Construcción de la máscara a resolución de trabajo.
 *
 * Una foto guarda dos capas independientes: la probabilidad de agua que da el
 * modelo y los retoques manuales. La máscara final se calcula siempre a partir
 * de ambas, así que mover un ajuste nunca destruye lo pintado a mano.
 */

/** Lado mayor de la resolución de trabajo, en píxeles. */
export const WORK_MAX = 2016;

export const EDIT_NONE = 0;
export const EDIT_WATER = 1;
export const EDIT_LAND = 2;

export interface MaskParams {
  /** 0..1. Más alto = marca como agua zonas más dudosas. */
  sensitivity: number;
  /** Margen alrededor del agua, en píxeles de la foto original. */
  margin: number;
  /** Manchas y huecos menores que esta fracción de la foto se eliminan. */
  minArea: number;
}

export function workSize(width: number, height: number, max = WORK_MAX): { w: number; h: number } {
  const k = Math.min(1, max / Math.max(width, height));
  return { w: Math.max(1, Math.round(width * k)), h: Math.max(1, Math.round(height * k)) };
}

/** Umbral + limpieza de manchas. Sin probabilidad (foto no analizada) no hay agua. */
export function baseMask(prob: Uint8Array | null, w: number, h: number, p: MaskParams): Uint8Array {
  const out = new Uint8Array(w * h);
  if (!prob) return out;
  const threshold = Math.min(254, Math.max(0, Math.round((1 - p.sensitivity) * 255)));
  for (let i = 0; i < out.length; i++) out[i] = prob[i] > threshold ? 1 : 0;
  const min = p.minArea * w * h;
  if (min >= 1) {
    flipSmallRegions(out, w, h, 0, min); // reflejos y huecos dentro del agua
    flipSmallRegions(out, w, h, 1, min); // manchas sueltas fuera del agua
  }
  return out;
}

/** Aplica retoques y margen sobre la máscara base. Devuelve 1 = agua, 0 = terreno. */
export function composeMask(
  base: Uint8Array,
  edits: Uint8Array | null,
  w: number,
  h: number,
  marginWork: number,
): Uint8Array {
  const out = base.slice();
  if (edits) {
    for (let i = 0; i < out.length; i++) {
      if (edits[i] !== EDIT_NONE) out[i] = edits[i] === EDIT_WATER ? 1 : 0;
    }
  }
  if (marginWork < 0.5) return out;
  const grown = dilate(out, w, h, marginWork);
  // Lo que se ha marcado a mano como terreno manda también sobre el margen.
  if (edits) for (let i = 0; i < grown.length; i++) if (edits[i] === EDIT_LAND) grown[i] = 0;
  return grown;
}

export function buildMask(
  prob: Uint8Array | null,
  edits: Uint8Array | null,
  w: number,
  h: number,
  fullWidth: number,
  p: MaskParams,
): Uint8Array {
  return composeMask(baseMask(prob, w, h, p), edits, w, h, (p.margin * w) / fullWidth);
}

export function coverage(mask: Uint8Array): number {
  let n = 0;
  for (let i = 0; i < mask.length; i++) n += mask[i];
  return n / mask.length;
}

/** Invierte las regiones conexas (4-vecinos) de valor `value` con menos de `minArea` píxeles. */
export function flipSmallRegions(
  mask: Uint8Array,
  w: number,
  h: number,
  value: 0 | 1,
  minArea: number,
): void {
  const seen = new Uint8Array(mask.length);
  const queue = new Int32Array(mask.length);
  for (let start = 0; start < mask.length; start++) {
    if (seen[start] || mask[start] !== value) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    seen[start] = 1;
    while (head < tail) {
      const i = queue[head++];
      const x = i % w;
      if (x > 0 && !seen[i - 1] && mask[i - 1] === value) (seen[i - 1] = 1), (queue[tail++] = i - 1);
      if (x < w - 1 && !seen[i + 1] && mask[i + 1] === value) (seen[i + 1] = 1), (queue[tail++] = i + 1);
      if (i >= w && !seen[i - w] && mask[i - w] === value) (seen[i - w] = 1), (queue[tail++] = i - w);
      if (i < w * (h - 1) && !seen[i + w] && mask[i + w] === value) (seen[i + w] = 1), (queue[tail++] = i + w);
    }
    if (tail < minArea) for (let k = 0; k < tail; k++) mask[queue[k]] = 1 - value;
  }
}

/** Dilatación con disco de radio `r`: estampa el disco en cada píxel del contorno. */
export function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const out = mask.slice();
  const ry = Math.floor(r);
  const half = Array.from({ length: 2 * ry + 1 }, (_, k) => Math.floor(Math.sqrt(r * r - (k - ry) ** 2)));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i]) continue;
      const inner =
        (x === 0 || mask[i - 1]) &&
        (x === w - 1 || mask[i + 1]) &&
        (y === 0 || mask[i - w]) &&
        (y === h - 1 || mask[i + w]);
      if (inner) continue;
      for (let dy = -ry; dy <= ry; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        const s = half[dy + ry];
        out.fill(1, yy * w + Math.max(0, x - s), yy * w + Math.min(w, x + s + 1));
      }
    }
  }
  return out;
}

/** Compresión por tramos de la capa de retoques (valores 0..3). */
export function encodeRuns(data: Uint8Array): Uint32Array {
  const runs: number[] = [];
  let i = 0;
  while (i < data.length) {
    const v = data[i];
    let j = i + 1;
    while (j < data.length && data[j] === v) j++;
    runs.push((j - i) * 4 + v);
    i = j;
  }
  return Uint32Array.from(runs);
}

export function decodeRuns(runs: Uint32Array, length: number): Uint8Array {
  const out = new Uint8Array(length);
  let i = 0;
  for (const r of runs) {
    const n = r >>> 2;
    const v = r & 3;
    if (v) out.fill(v, i, i + n);
    i += n;
  }
  return out;
}

/**
 * Pasa la máscara de la orientación en que se ve la foto a la orientación en
 * que están guardados sus píxeles (etiqueta EXIF Orientation), que es la que
 * leen los programas de fotogrametría.
 */
export function toSensorOrientation(
  mask: Uint8Array,
  w: number,
  h: number,
  orientation: number,
): { mask: Uint8Array; w: number; h: number } {
  if (orientation <= 1 || orientation > 8) return { mask, w, h };
  const swap = orientation >= 5;
  const rw = swap ? h : w;
  const rh = swap ? w : h;
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      let ux = x;
      let uy = y;
      switch (orientation) {
        case 2: ux = w - 1 - x; break;
        case 3: ux = w - 1 - x; uy = h - 1 - y; break;
        case 4: uy = h - 1 - y; break;
        case 5: ux = y; uy = x; break;
        case 6: ux = w - 1 - y; uy = x; break;
        case 7: ux = w - 1 - y; uy = h - 1 - x; break;
        case 8: ux = y; uy = h - 1 - x; break;
      }
      out[y * rw + x] = mask[uy * w + ux];
    }
  }
  return { mask: out, w: rw, h: rh };
}

/**
 * Amplía la máscara a `W` columnas y devuelve una función que calcula la fila
 * `y` (de `H`). Interpola y vuelve a umbralizar: el contorno queda suave y el
 * resultado sigue siendo estrictamente binario.
 */
export function rowUpsampler(
  mask: Uint8Array,
  w: number,
  h: number,
  W: number,
  H: number,
): (y: number, row: Uint8Array) => void {
  const x0 = new Int32Array(W);
  const x1 = new Int32Array(W);
  const fx = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const u = Math.min(w - 1, Math.max(0, ((x + 0.5) * w) / W - 0.5));
    x0[x] = Math.floor(u);
    x1[x] = Math.min(w - 1, x0[x] + 1);
    fx[x] = u - x0[x];
  }
  return (y, row) => {
    const v = Math.min(h - 1, Math.max(0, ((y + 0.5) * h) / H - 0.5));
    const a = Math.floor(v) * w;
    const b = Math.min(h - 1, Math.floor(v) + 1) * w;
    const fy = v - Math.floor(v);
    for (let x = 0; x < W; x++) {
      const l = x0[x];
      const r = x1[x];
      const f = fx[x];
      const top = mask[a + l] * (1 - f) + mask[a + r] * f;
      const bot = mask[b + l] * (1 - f) + mask[b + r] * f;
      row[x] = top * (1 - fy) + bot * fy >= 0.5 ? 1 : 0;
    }
  };
}
