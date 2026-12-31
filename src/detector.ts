import type { DetectRequest, DetectResponse, Detection } from './core/messages';

/** El modelo cambia de nombre con cada versión: así no se mezcla con copias guardadas. */
export const MODEL = 'agua-2.onnx';

/** Fallos seguidos de la gráfica antes de seguir con la CPU, que es mucho más lenta. */
const GPU_ATTEMPTS = 3;
/** Segundos sin noticias, con la página en marcha, para darlo por bloqueado. */
const STALLED = { webgpu: 120, wasm: 900 };

export class DetectError extends Error {
  constructor(message: string, /** Afecta a todas las fotos, no solo a esta. */ readonly fatal: boolean) {
    super(message);
  }
}

type Outcome = Extract<DetectResponse, { type: 'done' | 'lost' | 'error' }>;

/**
 * Vigila el proceso que ejecuta el modelo. En un lote de horas la gráfica puede
 * fallar (falta de memoria, el sistema la reclama…): entonces se arranca un
 * proceso nuevo y se repite la foto, sin que el lote se detenga.
 */
export class Detector {
  backend: 'webgpu' | 'wasm' | null = null;
  private worker: Worker | null = null;
  private failures = 0;
  private nextId = 1;

  constructor(private readonly on: {
    download(loaded: number, total: number): void;
    ready(): void;
    tile(fraction: number): void;
  }) {}

  async run(file: File, side: number): Promise<Detection> {
    for (;;) {
      const r = await this.attempt(file, side);
      if (r.type === 'done') {
        if (!r.saved) this.failures = 0;
        return r;
      }
      if (r.type === 'error') throw new DetectError(r.message, r.fatal);
      this.worker?.terminate();
      this.worker = null;
      if (++this.failures > GPU_ATTEMPTS + 1) {
        this.failures = 0;
        throw new DetectError('El navegador se ha quedado sin memoria al analizar esta foto.', false);
      }
    }
  }

  private attempt(file: File, side: number): Promise<Outcome> {
    const worker = (this.worker ??= new Worker(new URL('./detect.worker.ts', import.meta.url), { type: 'module' }));
    const id = this.nextId++;
    return new Promise((resolve) => {
      // Cuenta latidos y no horas: si el sistema pausa la página, el reloj también se para.
      let quiet = 0;
      const watch = setInterval(() => {
        quiet += 5;
        if (quiet >= STALLED[this.backend ?? 'wasm']) finish({ id, type: 'lost' });
      }, 5000);
      const finish = (r: Outcome) => {
        clearInterval(watch);
        worker.onmessage = worker.onerror = null;
        resolve(r);
      };
      worker.onmessage = (e: MessageEvent<DetectResponse>) => {
        const m = e.data;
        if (m.id !== id) return;
        quiet = 0;
        switch (m.type) {
          case 'download': return this.on.download(m.loaded, m.total);
          case 'ready': this.backend = m.backend; return this.on.ready();
          case 'tile': return this.on.tile(m.done / m.total);
          default: finish(m);
        }
      };
      worker.onerror = () => finish({ id, type: 'lost' });
      const request: DetectRequest = {
        id, file, side,
        modelUrl: new URL(`models/${MODEL}`, document.baseURI).href,
        cpu: this.failures >= GPU_ATTEMPTS,
      };
      worker.postMessage(request);
    });
  }
}
