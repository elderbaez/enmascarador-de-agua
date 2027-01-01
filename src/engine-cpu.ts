import * as ort from 'onnxruntime-web/wasm';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import mjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import { TILE } from './core/tiles';
import type { Engine } from './core/messages';

// La compilación «asyncify» de ONNX Runtime, la única que sabe usar WebGPU, hace que
// Safari gaste varios GB al preparar el modelo y cierre la página (fallo 304810 de
// WebKit). Por eso aquí se usa la normal, y la gráfica va por su cuenta.
//
// El .mjs va aparte porque cada hilo de cálculo lo carga por separado; si se
// dejara dentro del worker, los hilos lo arrancarían de nuevo y se bloquearía.
ort.env.wasm.wasmPaths = {
  wasm: new URL(wasmUrl, self.location.href).href,
  mjs: new URL(mjsUrl, self.location.href).href,
};
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = 'error';

export async function cpuEngine(model: Uint8Array): Promise<Engine> {
  const session = await ort.InferenceSession.create(model, {
    executionProviders: ['wasm'],
    // Los pesos van en 8 bits: que los expanda una sola vez al cargar, no en cada foto.
    extra: { session: { disable_quant_qdq: '1' } },
  });
  return {
    backend: 'wasm',
    async run(input) {
      const { water } = await session.run({ image: new ort.Tensor('float32', input, [1, TILE, TILE, 3]) });
      return water.data as Float32Array;
    },
  };
}
