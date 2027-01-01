import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DetectRequest, DetectResponse } from '../src/core/messages';
import { DetectError, Detector } from '../src/detector';

type Reply = DetectResponse extends infer R ? (R extends { id: number } ? Omit<R, 'id'> : never) : never;

const done: Reply = { type: 'done', prob: new Blob(), w: 4, h: 3, fullW: 8, fullH: 6, doubt: 0, saved: false };
const lost: Reply = { type: 'lost' };
const photo = {} as File;

/** Procesos arrancados y peticiones recibidas; `script` decide qué responde a cada una. */
let workers = 0;
let requests: DetectRequest[] = [];
let script: (n: number) => Reply[] = () => [done];

class FakeWorker {
  onmessage: ((e: { data: DetectResponse }) => void) | null = null;
  onerror: (() => void) | null = null;
  constructor() { workers++; }
  terminate(): void {}
  postMessage(request: DetectRequest): void {
    requests.push(request);
    const replies = script(requests.length);
    queueMicrotask(() => replies.forEach((r) => this.onmessage?.({ data: { ...r, id: request.id } as DetectResponse })));
  }
}

const trial = { avoid: false, start: vi.fn(), end: vi.fn() };
const create = (t = trial) => new Detector({ download() {}, ready() {}, tile() {} }, t);

describe('vigilancia del detector', () => {
  beforeEach(() => {
    workers = 0;
    requests = [];
    vi.useFakeTimers();
    vi.stubGlobal('Worker', FakeWorker);
    vi.stubGlobal('document', { baseURI: 'https://ejemplo.test/app/' });
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('aprovecha el mismo proceso de una foto a otra', async () => {
    script = () => [done];
    const detector = create();
    await detector.run(photo, 2016);
    await detector.run(photo, 2016);
    expect(workers).toBe(1);
    expect(requests[0].modelUrl).toMatch(/^https:\/\/ejemplo\.test\/app\/models\/.+\.onnx$/);
  });

  it('si falla la gráfica repite la foto en un proceso nuevo', async () => {
    script = (n) => [n === 1 ? lost : done];
    expect((await create().run(photo, 2016)).w).toBe(4);
    expect(workers).toBe(2);
  });

  it('tras tres fallos sigue por CPU', async () => {
    script = (n) => [n <= 3 ? lost : done];
    await create().run(photo, 2016);
    expect(requests.map((r) => r.cpu)).toEqual([false, false, false, true]);
  });

  it('se rinde con una foto imposible sin detener el lote', async () => {
    script = () => [lost];
    const detector = create();
    const error = await detector.run(photo, 2016).catch((e) => e);
    expect(error).toBeInstanceOf(DetectError);
    expect(error.fatal).toBe(false);
    script = () => [done];
    expect((await detector.run(photo, 2016)).w).toBe(4);
  });

  it('reinicia un proceso que deja de contestar', async () => {
    script = (n) => (n === 1 ? [{ type: 'ready', backend: 'webgpu' }] : [done]);
    const result = create().run(photo, 2016);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(workers).toBe(1);
    await vi.advanceTimersByTimeAsync(70_000);
    expect((await result).w).toBe(4);
    expect(workers).toBe(2);
  });

  it('reinicia también un proceso que se atasca al prepararse', async () => {
    script = (n) => (n === 1 ? [] : [done]);
    const result = create().run(photo, 2016);
    await vi.advanceTimersByTimeAsync(260_000);
    expect((await result).w).toBe(4);
    expect(workers).toBe(2);
  });

  it('la prueba de la gráfica dura hasta la primera foto terminada', async () => {
    trial.start.mockClear();
    trial.end.mockClear();
    script = (n) => (n === 1 ? [{ ...done, saved: true } as Reply] : [{ type: 'ready', backend: 'webgpu' }, done]);
    const detector = create();
    await detector.run(photo, 2016); // recuperada: todavía no se ha usado la gráfica
    expect(trial.start).toHaveBeenCalledTimes(1);
    expect(trial.end).not.toHaveBeenCalled();
    await detector.run(photo, 2016);
    expect(trial.end).toHaveBeenCalledTimes(1);
    await detector.run(photo, 2016);
    expect(trial.start).toHaveBeenCalledTimes(2);
  });

  it('si la gráfica cerró la página la última vez, va por CPU desde el principio', async () => {
    script = () => [done];
    await create({ ...trial, avoid: true }).run(photo, 2016);
    expect(requests[0].cpu).toBe(true);
  });

  it('un error del modelo detiene el lote y uno de la foto no', async () => {
    script = () => [{ type: 'error', message: 'HTTP 404', fatal: true }];
    expect(await create().run(photo, 2016).catch((e) => e.fatal)).toBe(true);
    script = () => [{ type: 'error', message: 'archivo dañado', fatal: false }];
    expect(await create().run(photo, 2016).catch((e) => e.fatal)).toBe(false);
  });
});
