import { describe, expect, it } from 'vitest';
import { baseMask } from '../src/core/mask';
import { compact, doubtful, refineProbability, resize } from '../src/core/refine';
import { cutTile, TILE, TileBlend, tileStarts, wholeTile, withOverview } from '../src/core/tiles';

describe('teselas', () => {
  it('cubren la foto entera con solape y en posiciones pares', () => {
    for (const n of [505, 700, 1008, 1344, 1510, 1511, 1512, 2016]) {
      const at = tileStarts(n);
      expect(at[0]).toBe(0);
      expect(at.at(-1)! + TILE).toBeGreaterThanOrEqual(n);
      expect(at.at(-1)! + TILE).toBeLessThanOrEqual(n + 1);
      for (const x of at) expect(x % 2).toBe(0);
      for (let i = 1; i < at.length; i++) expect(at[i] - at[i - 1]).toBeLessThanOrEqual(TILE - 54);
    }
    expect(tileStarts(300)).toEqual([0]);
  });

  it('fuera de la foto repite el último píxel', () => {
    const rgba = Uint8ClampedArray.from([1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255]); // 2 × 2
    const out = new Float32Array(TILE * TILE * 3);
    cutTile(rgba, 2, 2, 0, 0, out);
    const at = (x: number, y: number) => [...out.slice((y * TILE + x) * 3, (y * TILE + x) * 3 + 3)];
    expect(at(0, 0)).toEqual([1, 2, 3]);
    expect(at(1, 0)).toEqual([4, 5, 6]);
    expect(at(TILE - 1, 0)).toEqual([4, 5, 6]);
    expect(at(TILE - 1, TILE - 1)).toEqual([10, 11, 12]);
  });

  it('al fundirse no dejan costuras ni desplazan nada', () => {
    const W = 1201, H = 777;
    const field = (x: number, y: number) => Math.sin(x / 37) + Math.cos(y / 23);
    const blend = new TileBlend(W, H, 2);
    const side = TILE / 2;
    for (const y0 of tileStarts(H)) for (const x0 of tileStarts(W)) {
      const tile = new Float32Array(side * side);
      for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) tile[y * side + x] = field(x0 / 2 + x, y0 / 2 + y);
      blend.add(tile, side, x0, y0);
    }
    const out = blend.result();
    expect([blend.w, blend.h]).toEqual([601, 389]);
    let worst = 0;
    for (let y = 0; y < blend.h; y++) for (let x = 0; x < blend.w; x++) worst = Math.max(worst, Math.abs(out[y * blend.w + x] - field(x, y)));
    expect(worst).toBeLessThan(1e-4);
  });
});

describe('vista general', () => {
  it('encoge la foto entera a una tesela', () => {
    const w = TILE * 2, h = TILE;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) rgba.set([(i % w) < TILE ? 40 : 200, Math.floor(i / w) < TILE / 2 ? 10 : 90, 7, 255], i * 4);
    const out = new Float32Array(TILE * TILE * 3);
    wholeTile(rgba, w, h, out);
    const at = (x: number, y: number) => [...out.slice((y * TILE + x) * 3, (y * TILE + x) * 3 + 3)].map(Math.round);
    expect(at(0, 0)).toEqual([40, 10, 7]);
    expect(at(TILE - 1, 0)).toEqual([200, 10, 7]);
    expect(at(0, TILE - 1)).toEqual([40, 90, 7]);
  });

  it('añade agua donde el detalle duda, pero nunca la quita', () => {
    const detail = Float32Array.from([0, -8, 3]);
    const [unsure, land] = withOverview(detail, 3, 1, new Float32Array(16).fill(4), 4);
    expect(unsure).toBeGreaterThan(0.9);
    expect(land).toBeLessThan(0.05);
    const alley = withOverview(detail, 3, 1, new Float32Array(16).fill(-9), 4)[2];
    expect(alley).toBeCloseTo(1 / (1 + Math.exp(-3)), 5);
  });
});

describe('refinado', () => {
  it('ampliar no desplaza el contenido', () => {
    const src = Float32Array.from([0, 0, 1, 1]);
    expect([...resize(src, 4, 1, 8, 1)]).toEqual([0, 0, 0, 0.25, 0.75, 1, 1, 1]);
  });

  it('una foto lisa conserva la probabilidad', () => {
    const w = 64, h = 48;
    const rgba = new Uint8ClampedArray(w * h * 4).fill(120);
    const out = refineProbability(new Float32Array(32 * 24).fill(0.6), 32, 24, rgba, w, h);
    expect(new Set(out)).toEqual(new Set([153]));
  });

  it('al compactar el mapa la máscara apenas cambia, con cualquier sensibilidad', () => {
    const levels = Uint8Array.from({ length: 256 }, (_, i) => i);
    const packed = compact(levels.slice());
    expect(new Set(packed).size).toBeLessThanOrEqual(32);
    for (let s = 5; s <= 95; s++) {
      const params = { sensitivity: s / 100, margin: 0, minArea: 0 };
      const water = (m: Uint8Array) => baseMask(m, 256, 1, params).reduce((a, b) => a + b, 0);
      expect(Math.abs(water(packed) - water(levels))).toBeLessThanOrEqual(4);
    }
  });

  it('señala las zonas dudosas, pero no las orillas', () => {
    const w = 80, h = 80;
    const edge = new Float32Array(w * h).map((_, i) => ((i % w) < 37 ? 0 : (i % w) < 41 ? 0.5 : 1));
    expect(doubtful(edge, w, h)).toBe(0);
    const patch = new Float32Array(w * h).map((_, i) => ((i % w) < 40 && i < w * 40 ? 0.5 : 0));
    expect(doubtful(patch, w, h)).toBe(0.25);
  });
});
