import type { MaskParams } from './mask';

export interface DetectRequest {
  id: number;
  file: File;
  modelUrl: string;
}
export type DetectResponse =
  | { id: number; type: 'download'; loaded: number; total: number }
  | { id: number; type: 'ready'; backend: 'webgpu' | 'wasm' }
  | { id: number; type: 'done'; prob: Blob; w: number; h: number; fullW: number; fullH: number }
  | { id: number; type: 'error'; message: string; fatal: boolean };

/** Todo lo necesario para calcular la máscara de una foto fuera del hilo principal. */
export interface MaskSource {
  prob: Blob | null;
  edits: Uint32Array | null;
  w: number;
  h: number;
  fullW: number;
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
