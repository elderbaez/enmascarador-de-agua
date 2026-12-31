import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web/wasm';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { readOnnx } from '../src/core/onnx';
import { MODEL } from '../src/detector';
import { pack, testError, testImage } from '../src/engine-gpu';
import { GpuTrial } from '../src/trial';

const file = new Uint8Array(readFileSync(new URL(`../public/models/${MODEL}`, import.meta.url)));

describe('modelo para la gráfica', () => {
  it('lee los pesos por su nombre', () => {
    const { weights, metadata } = readOnnx(file);
    expect(weights.get('vit.blocks.11.qkv.weight_q')?.dims).toEqual([384, 1152]);
    expect(weights.get('vit.blocks.11.qkv.weight_q')?.data.length).toBe(384 * 1152);
    expect(weights.get('vit.positions')?.data).toBeInstanceOf(Float32Array);
    expect(weights.get('out.bias')?.data.length).toBe(1);
    expect(metadata.get('prueba')?.split(' ')).toHaveLength(256);
  });

  it('avisa si el archivo está cortado', () => {
    expect(() => readOnnx(file.subarray(0, 1_000_000))).toThrow('incompleto');
  });

  it('ordena los pesos en bloques de 4 entradas por 4 salidas', () => {
    // 5 entradas y 2 salidas: el peso que va de la entrada i a la salida o vale 10i + o.
    const linear = pack({ dims: [5, 2], data: Float32Array.from({ length: 10 }, (_, k) => 10 * Math.floor(k / 2) + (k % 2)) });
    expect([...linear.blocks.slice(0, 8)]).toEqual([0, 1, 0, 0, 10, 11, 0, 0]);
    expect([...linear.blocks.slice(16, 20)]).toEqual([40, 41, 0, 0]);
    expect([...linear.sums]).toEqual([100, 105]);
    // Convolución de 1 entrada, 1 salida y núcleo de 3 × 3
    const conv = pack({ dims: [1, 1, 3, 3], data: Int8Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]) });
    expect(conv.blocks).toBeInstanceOf(Int8Array);
    expect([...conv.blocks].filter((_, k) => k % 16 === 0)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  });

  it('la imagen de prueba da la respuesta guardada en el modelo', async () => {
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(file, { extra: { session: { disable_quant_qdq: '1' } } });
    const { water } = await session.run({ image: new ort.Tensor('float32', testImage(), [1, 504, 504, 3]) });
    const logits = water.data as Float32Array;
    const answer = readOnnx(file).metadata.get('prueba')!;
    expect(testError(logits, answer)).toBeLessThan(0.002);
    expect(testError(logits.map((v) => v * 1.05), answer)).toBeGreaterThan(0.05); // y nota un resultado algo torcido
  }, 60_000);
});

describe('prueba de la gráfica', () => {
  let store: Record<string, string>;
  let listeners: Record<string, () => void>;
  beforeEach(() => {
    store = {};
    listeners = {};
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store[k] ?? null,
      setItem: (k: string, v: string) => { store[k] = v; },
      removeItem: (k: string) => { delete store[k]; },
    });
    vi.stubGlobal('addEventListener', (type: string, f: () => void) => { listeners[type] = f; });
    vi.stubGlobal('document', { hidden: false, addEventListener: (type: string, f: () => void) => { listeners[type] = f; } });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('si la página se cierra sola a mitad, evita la gráfica una semana', () => {
    vi.useFakeTimers();
    const first = new GpuTrial();
    expect(first.avoid).toBe(false);
    first.start(); // y aquí se cierra la página
    expect(new GpuTrial().avoid).toBe(true);
    vi.advanceTimersByTime(6 * 86_400_000);
    expect(new GpuTrial().avoid).toBe(true);
    vi.advanceTimersByTime(2 * 86_400_000);
    expect(new GpuTrial().avoid).toBe(false);
  });

  it('si funciona, no queda rastro', () => {
    const trial = new GpuTrial();
    trial.start();
    trial.end();
    expect(new GpuTrial().avoid).toBe(false);
  });

  it('cerrar la página o cambiar de aplicación no cuenta como fallo', () => {
    new GpuTrial().start();
    listeners.pagehide();
    expect(new GpuTrial().avoid).toBe(false);
    new GpuTrial().start();
    Object.assign(document, { hidden: true });
    listeners.visibilitychange();
    expect(new GpuTrial().avoid).toBe(false);
  });

  it('sin almacenamiento también funciona', () => {
    vi.stubGlobal('localStorage', undefined);
    const trial = new GpuTrial();
    trial.start();
    trial.end();
    expect(trial.avoid).toBe(false);
  });
});
