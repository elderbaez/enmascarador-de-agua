import type { MaskParams } from './mask';

export type Backend = 'webgpu' | 'wasm';

/** El modelo listo para usarse, en la gráfica o en la CPU. */
export interface Engine {
  backend: Backend;
  /** Recibe una tesela de TILE × TILE × 3 (0..255) y devuelve los logits a la mitad de resolución. */
  run(input: Float32Array): Promise<Float32Array>;
}

export interface DetectRequest {
  id: number;
  file: File;
  modelUrl: string;
  /** Lado mayor, en píxeles, con el que el modelo ve la foto. */
  side: number;
  /** Renunciar a la gráfica, porque ya ha fallado varias veces. */
  cpu: boolean;
}

export interface Detection {
  /** Probabilidad de agua a la resolución de trabajo, comprimida. */
  prob: Blob;
  w: number;
  h: number;
  fullW: number;
  fullH: number;
  /** Fracción de la foto en la que el modelo no lo tiene claro. */
  doubt: number;
  /** Ya estaba calculada de una sesión anterior. */
  saved: boolean;
}

export type DetectResponse =
  | { id: number; type: 'download'; loaded: number; total: number }
  | { id: number; type: 'ready'; backend: Backend }
  | { id: number; type: 'tile'; done: number; total: number }
  | ({ id: number; type: 'done' } & Detection)
  /** La gráfica ha dejado de responder: hay que empezar de nuevo con otro proceso. */
  | { id: number; type: 'lost' }
  | { id: number; type: 'error'; message: string; fatal: boolean };

/** Todo lo necesario para calcular la máscara de una foto fuera del hilo principal. */
export interface MaskSource {
  prob: Blob | null;
  edits: Uint32Array | null;
  w: number;
  h: number;
  /** Dimensiones de la foto vista derecha. */
  fullW: number;
  fullH: number;
  params: MaskParams;
}

export type MediaTask =
  | { kind: 'thumb'; file: File }
  | { kind: 'preview'; source: MaskSource; width: number; height: number }
  | { kind: 'mask'; file: File; source: MaskSource; invert: boolean }
  | { kind: 'painted'; file: File; source: MaskSource };

export interface MediaResults {
  thumb: { thumb: ImageBitmap; fullW: number; fullH: number };
  preview: { mask: Uint8Array; coverage: number };
  mask: { blob: Blob };
  painted: { blob: Blob };
}
export type MediaResponse = { id: number; ok: true; result: MediaResults[keyof MediaResults] } | { id: number; ok: false; message: string };
