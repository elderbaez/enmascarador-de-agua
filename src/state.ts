import type { MaskParams } from './core/mask';
import type { MaskSource } from './core/messages';

export type Status = 'new' | 'queued' | 'running' | 'done' | 'error';

export interface Photo {
  id: number;
  file: File;
  name: string;
  dir: string;
  status: Status;
  error: string | null;
  /** Dimensiones de la foto vista derecha; 0 hasta que se decodifica. */
  fullW: number;
  fullH: number;
  /** Resolución de trabajo de `prob` y `edits`. */
  w: number;
  h: number;
  prob: Blob | null;
  /** Nivel de detalle con el que se calculó `prob`. */
  side: number;
  /** El modelo no lo tenía claro en una parte de la foto: conviene mirarla. */
  doubtful: boolean;
  edits: Uint32Array | null;
  /** Fracción de agua; null mientras no se ha calculado. */
  coverage: number | null;
  thumb: ImageBitmap | null;
}

export const DEFAULT_PARAMS: MaskParams = { sensitivity: 0.5, margin: 2, minArea: 0.0004 };

/** Tiene máscara que exportar: la ha analizado el modelo o se ha retocado a mano. */
export const hasMask = (p: Photo): boolean => p.fullW > 0 && (p.prob !== null || p.edits !== null);

export const sourceOf = (p: Photo, params: MaskParams): MaskSource => ({
  prob: p.prob,
  edits: p.edits,
  w: p.w,
  h: p.h,
  fullW: p.fullW,
  fullH: p.fullH,
  params: { ...params },
});
