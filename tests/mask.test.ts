import { describe, expect, it } from 'vitest';
import {
  baseMask, buildMask, composeMask, coverage, decodeRuns, dilate, encodeRuns,
  flipSmallRegions, rowUpsampler, toSensorOrientation, workSize,
} from '../src/core/mask';

const grid = (s: string) => {
  const rows = s.trim().split('\n').map((r) => r.trim());
  return { w: rows[0].length, h: rows.length, m: Uint8Array.from(rows.join(''), Number) };
};
const show = (m: Uint8Array, w: number) => Array.from({ length: m.length / w }, (_, y) => m.slice(y * w, y * w + w).join('')).join('\n');

describe('máscara', () => {
  it('reduce a la resolución de trabajo sin ampliar fotos pequeñas', () => {
    expect(workSize(5280, 3956)).toEqual({ w: 2016, h: 1510 });
    expect(workSize(800, 600)).toEqual({ w: 800, h: 600 });
  });

  it('una foto sin analizar no tiene agua, ni siquiera con sensibilidad máxima', () => {
    expect(coverage(baseMask(null, 4, 4, { sensitivity: 1, margin: 0, minArea: 0 }))).toBe(0);
  });

  it('más sensibilidad marca más agua', () => {
    const prob = Uint8Array.from([0, 60, 130, 250]);
    const at = (sensitivity: number) => [...baseMask(prob, 4, 1, { sensitivity, margin: 0, minArea: 0 })];
    expect(at(0.1)).toEqual([0, 0, 0, 1]);
    expect(at(0.5)).toEqual([0, 0, 1, 1]);
    expect(at(0.9)).toEqual([0, 1, 1, 1]);
  });

  it('rellena huecos y quita manchas pequeñas', () => {
    const { w, h, m } = grid(`
      1111100
      1011100
      1111100
      0000001
      0000000`);
    flipSmallRegions(m, w, h, 0, 3);
    flipSmallRegions(m, w, h, 1, 3);
    expect(show(m, w)).toBe('1111100\n1111100\n1111100\n0000000\n0000000');
  });

  it('dilata con un disco, igual que la definición por distancia', () => {
    const w = 31, h = 23, r = 4.5;
    const m = new Uint8Array(w * h);
    for (const i of [0, 5 * w + 7, 5 * w + 8, 6 * w + 7, 22 * w + 30, 12 * w + 20]) m[i] = 1;
    const out = dilate(m, w, h, r);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let near = 0;
      for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) if (m[v * w + u] && (u - x) ** 2 + (v - y) ** 2 <= r * r) near = 1;
      expect(out[y * w + x]).toBe(near);
    }
  });

  it('los retoques mandan sobre la detección y sobre el margen', () => {
    const base = Uint8Array.from([0, 0, 0, 1, 1, 0, 0]);
    const edits = Uint8Array.from([1, 0, 0, 0, 2, 2, 0]);
    expect([...composeMask(base, edits, 7, 1, 1)]).toEqual([1, 1, 1, 1, 0, 0, 0]);
  });

  it('el margen se expresa en píxeles de la foto original', () => {
    const prob = new Uint8Array(100 * 3);
    prob[150] = 255;
    const m = buildMask(prob, null, 100, 3, 1000, { sensitivity: 0.5, margin: 20, minArea: 0 });
    expect([...m.slice(100, 200)].reduce((a, b) => a + b)).toBe(5); // 20 px originales = 2 de trabajo
  });

  it('comprime y recupera los retoques', () => {
    const d = Uint8Array.from({ length: 5000 }, (_, i) => (i > 900 && i < 2000 ? 1 : i % 97 === 0 ? 2 : 0));
    expect(decodeRuns(encodeRuns(d), d.length)).toEqual(d);
  });
});

describe('orientación EXIF', () => {
  // La F tal como debe verse, y cómo está guardada en el sensor para cada etiqueta.
  const upright = grid('111\n100\n110\n100');
  const stored: Record<number, string> = {
    1: '111\n100\n110\n100',
    2: '111\n001\n011\n001',
    3: '001\n011\n001\n111',
    4: '100\n110\n100\n111',
    5: '1111\n1010\n1000',
    6: '1000\n1010\n1111',
    7: '0001\n0101\n1111',
    8: '1111\n0101\n0001',
  };
  for (const [o, expected] of Object.entries(stored)) {
    it(`orientación ${o}`, () => {
      const r = toSensorOrientation(upright.m, upright.w, upright.h, Number(o));
      expect(show(r.mask, r.w)).toBe(expected);
    });
  }
});

describe('ampliación', () => {
  it('es binaria, conserva la proporción y no desplaza el borde', () => {
    const w = 40, h = 30, W = 533, H = 399;
    const m = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) m.fill(1, y * w, y * w + 20);
    const row = new Uint8Array(W);
    const fill = rowUpsampler(m, w, h, W, H);
    for (const y of [0, 200, H - 1]) {
      fill(y, row);
      const n = row.reduce((a, b) => a + b);
      expect(Math.abs(n - W / 2)).toBeLessThanOrEqual(1);
      expect(row.every((v) => v === 0 || v === 1)).toBe(true);
    }
  });
});
