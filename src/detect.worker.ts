import * as ort from 'onnxruntime-web/webgpu';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import mjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import { hasGpu } from './core/gpu';
import { decodeWork, deflate } from './core/pixels';
import { compact, doubtful, refineProbability } from './core/refine';
import { cutTile, TILE, TileBlend, tileStarts, wholeTile, withOverview } from './core/tiles';
import { photoKey, recall, remember } from './store';
import type { DetectRequest, DetectResponse, Detection } from './core/messages';

// El .mjs va aparte porque cada hilo de cálculo lo carga por su cuenta; si se
// dejara dentro de este worker, los hilos lo arrancarían de nuevo y se bloquearía.
ort.env.wasm.wasmPaths = {
  wasm: new URL(wasmUrl, self.location.href).href,
  mjs: new URL(mjsUrl, self.location.href).href,
};
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = 'error';

type Backend = 'webgpu' | 'wasm';
let session: ort.InferenceSession | null = null;
let backend: Backend = 'wasm';

/** La gráfica ha fallado; el proceso principal arrancará otro worker desde cero. */
class GpuLost extends Error {}

const post = (m: DetectResponse) => self.postMessage(m);

/** Descarga el modelo una sola vez: las siguientes se lee de la copia guardada. */
async function fetchModel(id: number, url: string): Promise<Uint8Array> {
  const cache = await self.caches?.open('modelos').catch(() => null);
  const saved = await cache?.match(url);
  if (saved) return new Uint8Array(await saved.arrayBuffer());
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
  const blob = new Blob(parts);
  if (cache) {
    for (const old of await cache.keys()) await cache.delete(old);
    await cache.put(url, new Response(blob)).catch(() => {}); // sin espacio: se volverá a descargar
  }
  return new Uint8Array(await blob.arrayBuffer());
}

const createSession = (model: Uint8Array, provider: Backend) =>
  ort.InferenceSession.create(model, {
    // Las entradas miden siempre lo mismo: reutilizar los búferes exactos ocupa menos memoria gráfica.
    executionProviders: [provider === 'webgpu' ? { name: provider, storageBufferCacheMode: 'simple' } : provider],
    // Los pesos van en 8 bits: que los expanda una sola vez al cargar, no en cada foto.
    extra: { session: { disable_quant_qdq: '1' } },
  });

async function load({ id, modelUrl, cpu }: DetectRequest): Promise<ort.InferenceSession> {
  if (session) return session;
  const model = await fetchModel(id, modelUrl);
  backend = !cpu && (await hasGpu()) ? 'webgpu' : 'wasm';
  try {
    session = await createSession(model, backend);
  } catch (e) {
    if (backend === 'wasm') throw e;
    backend = 'wasm';
    session = await createSession(model, backend);
  }
  post({ id, type: 'ready', backend });
  return session;
}

async function infer(model: ort.InferenceSession, input: Float32Array): Promise<{ data: Float32Array; side: number }> {
  try {
    const { water } = await model.run({ image: new ort.Tensor('float32', input, [1, TILE, TILE, 3]) });
    const data = (await water.getData()) as Float32Array;
    water.dispose();
    if (!data.every(Number.isFinite)) throw new Error('Resultado no válido del modelo.');
    return { data, side: water.dims[1] };
  } catch (e) {
    if (backend === 'webgpu') throw new GpuLost();
    throw e;
  }
}

async function analyse(request: DetectRequest, model: ort.InferenceSession): Promise<Omit<Detection, 'saved'>> {
  const { rgba, w, h, fullW, fullH, view } = await decodeWork(request.file, request.side);
  const xs = tileStarts(view.w);
  const ys = tileStarts(view.h);
  const blend = new TileBlend(view.w, view.h, 2);
  const total = xs.length * ys.length + 1;
  let done = 0;
  const look = async (fill: (input: Float32Array) => void) => {
    // Un tensor nuevo por tesela: la gráfica puede seguir leyendo el anterior.
    const input = new Float32Array(TILE * TILE * 3);
    fill(input);
    const output = await infer(model, input);
    post({ id: request.id, type: 'tile', done: ++done, total });
    return output;
  };
  const whole = await look((input) => wholeTile(view.rgba, view.w, view.h, input));
  for (const y of ys) {
    for (const x of xs) {
      const { data, side } = await look((input) => cutTile(view.rgba, view.w, view.h, x, y, input));
      blend.add(data, side, x, y);
    }
  }
  const water = withOverview(blend.result(), blend.w, blend.h, whole.data, whole.side);
  const prob = compact(refineProbability(water, blend.w, blend.h, rgba, w, h));
  return { prob: await deflate(prob), w, h, fullW, fullH, doubt: doubtful(water, blend.w, blend.h) };
}

async function detect(request: DetectRequest): Promise<void> {
  const { id, file, modelUrl, side } = request;
  try {
    const key = await photoKey(file, `${modelUrl.split('/').pop()}/${side}`);
    const saved = await recall(key);
    if (saved) return post({ id, type: 'done', ...saved, prob: new Blob([saved.prob]), saved: true });
    let model: ort.InferenceSession;
    try {
      model = await load(request);
    } catch (e) {
      return post({ id, type: 'error', message: e instanceof Error ? e.message : String(e), fatal: true });
    }
    const result = await analyse(request, model);
    post({ id, type: 'done', ...result, saved: false });
    await remember(key, { ...result, prob: await result.prob.arrayBuffer() });
  } catch (e) {
    if (e instanceof GpuLost) return post({ id, type: 'lost' });
    post({ id, type: 'error', message: e instanceof Error ? e.message : String(e), fatal: false });
  }
}

self.onmessage = (e: MessageEvent<DetectRequest>) => void detect(e.data);
