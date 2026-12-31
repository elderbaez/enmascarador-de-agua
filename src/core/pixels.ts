import { workSize } from './mask';

/** Decodifica la foto (ya enderezada según EXIF) y la reduce a la resolución de trabajo. */
export async function decodeWork(file: Blob): Promise<{ rgba: Uint8ClampedArray; w: number; h: number; fullW: number; fullH: number }> {
  const bitmap = await createImageBitmap(file);
  const { width: fullW, height: fullH } = bitmap;
  const { w, h } = workSize(fullW, fullH);
  const ctx = context(w, h);
  ctx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close();
  return { rgba: ctx.getImageData(0, 0, w, h).data, w, h, fullW, fullH };
}

export function context(w: number, h: number): OffscreenCanvasRenderingContext2D {
  const ctx = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('El navegador no permite procesar la imagen.');
  ctx.imageSmoothingQuality = 'high';
  return ctx;
}

/** Los mapas de probabilidad ocupan ~2 MB por foto; comprimidos, unas decenas de KB. */
export async function deflate(data: Uint8Array<ArrayBuffer>): Promise<Blob> {
  return new Response(new Blob([data]).stream().pipeThrough(new CompressionStream('deflate'))).blob();
}

export async function inflate(blob: Blob): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(blob.stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
}
