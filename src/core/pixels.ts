import { WORK_MAX, workSize } from './mask';

export interface Picture {
  rgba: Uint8ClampedArray;
  w: number;
  h: number;
}

/**
 * Decodifica la foto (ya enderezada según EXIF) y la reduce a la resolución de
 * trabajo y, si es distinta, a la que verá el modelo (`side` píxeles de lado mayor).
 */
export async function decodeWork(file: Blob, side: number): Promise<Picture & { fullW: number; fullH: number; view: Picture }> {
  const bitmap = await createImageBitmap(file);
  const { width: fullW, height: fullH } = bitmap;
  const reduce = (max: number): Picture => {
    const { w, h } = workSize(fullW, fullH, max);
    const ctx = context(w, h);
    ctx.drawImage(bitmap, 0, 0, w, h);
    return { rgba: ctx.getImageData(0, 0, w, h).data, w, h };
  };
  const work = reduce(WORK_MAX);
  const view = side === WORK_MAX ? work : reduce(side);
  bitmap.close();
  return { ...work, fullW, fullH, view };
}

export function context(w: number, h: number): OffscreenCanvasRenderingContext2D {
  const ctx = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('El navegador no permite procesar la imagen.');
  ctx.imageSmoothingQuality = 'high';
  return ctx;
}

/**
 * Los navegadores limitan el tamaño de un lienzo (iPadOS, sobre todo) y al
 * superarlo no avisan: lo dejan vacío. Mejor un error que una foto en negro.
 */
export function largeContext(w: number, h: number): OffscreenCanvasRenderingContext2D {
  const ctx = context(w, h);
  let works = false;
  try {
    ctx.fillRect(w - 1, h - 1, 1, 1);
    works = ctx.getImageData(w - 1, h - 1, 1, 1).data[3] === 255;
    ctx.clearRect(w - 1, h - 1, 1, 1);
  } catch { /* algunos navegadores lanzan un error en vez de dejarlo vacío */ }
  if (!works) {
    const mp = Math.round((w * h) / 1e6);
    throw new Error(`este dispositivo no puede generar fotos de ${mp} megapíxeles. Exporta las máscaras o usa un ordenador.`);
  }
  return ctx;
}

/**
 * Los mapas de probabilidad ocupan ~3 MB por foto; comprimidos, unos cientos de
 * KB. Se evita meterlos antes en un Blob: el navegador tarda en soltarlo, y en
 * un lote de cientos de fotos se acumularía cerca de un giga.
 */
export async function deflate(data: Uint8Array<ArrayBuffer>): Promise<Blob> {
  const raw = new ReadableStream<Uint8Array<ArrayBuffer>>({
    start(ctrl) {
      ctrl.enqueue(data);
      ctrl.close();
    },
  });
  return new Response(raw.pipeThrough(new CompressionStream('deflate'))).blob();
}

export async function inflate(blob: Blob): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(blob.stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
}
