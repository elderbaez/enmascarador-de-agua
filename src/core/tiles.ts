import { downsample, resize } from './refine';

/**
 * El modelo mira la foto por teselas para no perder detalle. Aquí se reparten,
 * se preparan y se funden: cada tesela pesa más en su centro que en los bordes,
 * donde el modelo ve menos contexto, y así no se notan las uniones.
 *
 * Una tesela más lleva la foto entera encogida. De cerca, un trozo de agua
 * turbia y lisa no se distingue de un suelo; con la vista general, sí.
 */

/** Lado de la entrada del modelo, en píxeles. */
export const TILE = 504;
/** Solape mínimo entre teselas vecinas. */
const OVERLAP = 56;

/** Posiciones (pares) de las teselas que cubren `length` píxeles. */
export function tileStarts(length: number): number[] {
  if (length <= TILE) return [0];
  const n = Math.ceil((length - OVERLAP) / (TILE - OVERLAP));
  return Array.from({ length: n }, (_, i) => Math.round((i * (length - TILE)) / (n - 1) / 2) * 2);
}

/** Copia una tesela en `out` como RGB. Fuera de la foto repite el borde. */
export function cutTile(rgba: Uint8ClampedArray, w: number, h: number, x0: number, y0: number, out: Float32Array): void {
  let j = 0;
  for (let y = 0; y < TILE; y++) {
    const row = Math.min(h - 1, y0 + y) * w;
    for (let x = 0; x < TILE; x++) {
      const i = (row + Math.min(w - 1, x0 + x)) * 4;
      out[j++] = rgba[i];
      out[j++] = rgba[i + 1];
      out[j++] = rgba[i + 2];
    }
  }
}

/** La foto entera en una sola tesela, sin respetar la proporción. */
export function wholeTile(rgba: Uint8ClampedArray, w: number, h: number, out: Float32Array): void {
  downsample(rgba, w, h, TILE, TILE).forEach((channel, c) => {
    for (let i = 0; i < channel.length; i++) out[i * 3 + c] = channel[i] * 255;
  });
}

/**
 * Junta el detalle con la vista general, ambos en logits, y da la probabilidad.
 * La vista general solo puede añadir agua: encogidos, los pasos estrechos entre
 * casas desaparecen, y no debe borrarlos.
 */
export function withOverview(detail: Float32Array, w: number, h: number, whole: Float32Array, side: number): Float32Array {
  const wide = resize(whole, side, side, w, h);
  return detail.map((v, i) => 1 / (1 + Math.exp(-(v + Math.max(0, wide[i])))));
}

/** Acumula las salidas del modelo (a `1/scale` de la entrada) en un mapa de toda la foto. */
export class TileBlend {
  readonly w: number;
  readonly h: number;
  private readonly sum: Float32Array;
  private readonly weight: Float32Array;

  constructor(photoW: number, photoH: number, private readonly scale: number) {
    this.w = Math.ceil(photoW / scale);
    this.h = Math.ceil(photoH / scale);
    this.sum = new Float32Array(this.w * this.h);
    this.weight = new Float32Array(this.w * this.h);
  }

  add(tile: Float32Array, side: number, x0: number, y0: number): void {
    const ox = x0 / this.scale;
    const oy = y0 / this.scale;
    const ramp = (i: number) => 1 - Math.abs(i + 0.5 - side / 2) / (side / 2);
    for (let y = 0; y < side && oy + y < this.h; y++) {
      const wy = ramp(y);
      const o = (oy + y) * this.w + ox;
      for (let x = 0; x < side && ox + x < this.w; x++) {
        const k = Math.max(1e-3, wy * ramp(x));
        this.sum[o + x] += tile[y * side + x] * k;
        this.weight[o + x] += k;
      }
    }
  }

  result(): Float32Array {
    for (let i = 0; i < this.sum.length; i++) this.sum[i] /= this.weight[i];
    return this.sum;
  }
}
