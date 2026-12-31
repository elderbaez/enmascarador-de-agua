import * as ort from 'onnxruntime-web/webgpu';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import mjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import { hasGpu } from './core/gpu';
import { context, decodeWork, deflate } from './core/pixels';
import { refineProbability } from './core/refine';
import type { DetectRequest, DetectResponse } from './core/messages';

/** Lado mayor de la entrada del modelo; es el tamaño con el que se entrenó. */
const INPUT = 513;

// El .mjs va aparte porque cada hilo de cálculo lo carga por su cuenta; si se
// dejara dentro de este worker, los hilos lo arrancarían de nuevo y se bloquearía.
ort.env.wasm.wasmPaths = {
  wasm: new URL(wasmUrl, self.location.href).href,
  mjs: new URL(mjsUrl, self.location.href).href,
};
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = 'error';

type Backend = 'webgpu' | 'wasm';
let loaded: { url: string; model: Uint8Array; session: ort.InferenceSession; backend: Backend } | null = null;

const post = (m: DetectResponse) => self.postMessage(m);

async function download(id: number, url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`No se pudo descargar el modelo (HTTP ${res.status}).`);
  const total = Number(res.headers.get('content-length')) || 0;
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let size = 0;
  for (const reader = res.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    size += value.length;
    post({ id, type: 'download', loaded: size, total });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

const createSession = (model: Uint8Array, backend: Backend) =>
  ort.InferenceSession.create(model, {
    executionProviders: [backend],
    // Los pesos van en 8 bits: que los expanda una sola vez al cargar, no en cada foto.
    extra: { session: { disable_quant_qdq: '1' } },
  });

async function load(id: number, url: string) {
  if (loaded?.url === url) return loaded;
  await loaded?.session.release();
  loaded = null;
  const model = await download(id, url);
  let backend: Backend = (await hasGpu()) ? 'webgpu' : 'wasm';
  let session: ort.InferenceSession;
  try {
    session = await createSession(model, backend);
  } catch (e) {
    if (backend === 'wasm') throw e;
    backend = 'wasm';
    session = await createSession(model, backend);
  }
  loaded = { url, model, session, backend };
  post({ id, type: 'ready', backend });
  return loaded;
}

async function infer(id: number, rgba: Uint8ClampedArray, w: number, h: number) {
  const k = INPUT / Math.max(w, h);
  const iw = Math.max(1, Math.round((w * k) / 8)) * 8 + 1;
  const ih = Math.max(1, Math.round((h * k) / 8)) * 8 + 1;
  const full = context(w, h);
  full.putImageData(new ImageData(rgba as Uint8ClampedArray<ArrayBuffer>, w, h), 0, 0);
  const small = context(iw, ih);
  small.drawImage(full.canvas, 0, 0, iw, ih);
  const px = small.getImageData(0, 0, iw, ih).data;
  const input = new Float32Array(iw * ih * 3);
  for (let i = 0, j = 0; i < px.length; i += 4) {
    input[j++] = px[i];
    input[j++] = px[i + 1];
    input[j++] = px[i + 2];
  }
  const run = async () => {
    const out = (await loaded!.session.run({ image: new ort.Tensor('float32', input.slice(), [1, ih, iw, 3]) })).water;
    return { data: (await out.getData()) as Float32Array, w: out.dims[2], h: out.dims[1] };
  };
  try {
    const r = await run();
    if (r.data.every(Number.isFinite)) return r;
    throw new Error('Resultado no válido del modelo.');
  } catch (e) {
    if (loaded!.backend !== 'webgpu') throw e;
    // La GPU ha fallado (controlador, memoria…): seguimos con la CPU.
    loaded!.session = await createSession(loaded!.model, 'wasm');
    loaded!.backend = 'wasm';
    post({ id, type: 'ready', backend: 'wasm' });
    return run();
  }
}

async function detect({ id, file, modelUrl }: DetectRequest): Promise<void> {
  try {
    await load(id, modelUrl);
  } catch (e) {
    post({ id, type: 'error', message: e instanceof Error ? e.message : String(e), fatal: true });
    return;
  }
  try {
    const { rgba, w, h, fullW, fullH } = await decodeWork(file);
    const p = await infer(id, rgba, w, h);
    const prob = refineProbability(p.data, p.w, p.h, rgba, w, h) as Uint8Array<ArrayBuffer>;
    post({ id, type: 'done', prob: await deflate(prob), w, h, fullW, fullH });
  } catch (e) {
    post({ id, type: 'error', message: e instanceof Error ? e.message : String(e), fatal: false });
  }
}

// Una sesión de ONNX no admite ejecuciones simultáneas: las peticiones van en fila.
let queue = Promise.resolve();
self.onmessage = (e: MessageEvent<DetectRequest>) => {
  queue = queue.then(() => detect(e.data));
};
