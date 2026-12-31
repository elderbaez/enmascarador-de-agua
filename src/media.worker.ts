import { buildMask, coverage, decodeRuns, rowUpsampler, toSensorOrientation } from './core/mask';
import { context, inflate, largeContext } from './core/pixels';
import { encodeGrayPng } from './core/png';
import { parseJpeg, readHeader, withMetadata, withoutRotation } from './core/jpeg';
import type { MaskSource, MediaResponse, MediaResults, MediaTask } from './core/messages';

const THUMB = 240;

async function maskOf(s: MaskSource): Promise<Uint8Array> {
  const prob = s.prob ? await inflate(s.prob) : null;
  const edits = s.edits ? decodeRuns(s.edits, s.w * s.h) : null;
  return buildMask(prob, edits, s.w, s.h, s.fullW, s.params);
}

async function thumb(file: File): Promise<MediaResults['thumb']> {
  const bitmap = await createImageBitmap(file);
  const { width: fullW, height: fullH } = bitmap;
  const k = Math.min(1, THUMB / Math.max(fullW, fullH));
  const ctx = context(Math.max(1, Math.round(fullW * k)), Math.max(1, Math.round(fullH * k)));
  ctx.drawImage(bitmap, 0, 0, ctx.canvas.width, ctx.canvas.height);
  bitmap.close();
  return { thumb: ctx.canvas.transferToImageBitmap(), fullW, fullH };
}

async function preview(s: MaskSource, width: number, height: number): Promise<MediaResults['preview']> {
  const mask = await maskOf(s);
  const small = new Uint8Array(width * height);
  const row = new Uint8Array(width);
  const fill = rowUpsampler(mask, s.w, s.h, width, height);
  for (let y = 0; y < height; y++) {
    fill(y, row);
    small.set(row, y * width);
  }
  return { mask: small, coverage: coverage(mask) };
}

/** Máscara con las mismas dimensiones y orientación que los píxeles guardados en la foto. */
async function sensorMask(file: File, s: MaskSource) {
  const header = await readHeader(file);
  const info = parseJpeg(header);
  const m = toSensorOrientation(await maskOf(s), s.w, s.h, info?.orientation ?? 1);
  return { header, info, m };
}

async function exportMask(file: File, s: MaskSource, invert: boolean): Promise<MediaResults['mask']> {
  const { header, info, m } = await sensorMask(file, s);
  const bitmap = await createImageBitmap(info ? withoutRotation(file, header, info) : file);
  const { width, height } = bitmap;
  bitmap.close();
  const fill = rowUpsampler(m.mask, m.w, m.h, width, height);
  const water = invert ? 255 : 0;
  const blob = await encodeGrayPng(width, height, (y, row) => {
    fill(y, row);
    for (let x = 0; x < width; x++) row[x] = row[x] ? water : 255 - water;
  });
  return { blob };
}

async function exportPainted(file: File, s: MaskSource): Promise<MediaResults['painted']> {
  const { header, info, m } = await sensorMask(file, s);
  const bitmap = await createImageBitmap(info ? withoutRotation(file, header, info) : file);
  const { width, height } = bitmap;
  const ctx = largeContext(width, height);
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const fill = rowUpsampler(m.mask, m.w, m.h, width, height);
  const row = new Uint8Array(width);
  const STRIP = 256;
  for (let y0 = 0; y0 < height; y0 += STRIP) {
    const strip = ctx.getImageData(0, y0, width, Math.min(STRIP, height - y0));
    const px = new Uint32Array(strip.data.buffer);
    const black = 0xff000000; // RGBA opaco en little-endian
    for (let k = 0; k < strip.height; k++) {
      fill(y0 + k, row);
      for (let x = 0; x < width; x++) if (row[x]) px[k * width + x] = black;
    }
    ctx.putImageData(strip, 0, y0);
  }
  if (!info) return { blob: await ctx.canvas.convertToBlob({ type: 'image/png' }) };
  const jpeg = await ctx.canvas.convertToBlob({ type: 'image/jpeg', quality: 0.95 });
  return { blob: withMetadata(new Uint8Array(await jpeg.arrayBuffer()), info.app1) };
}

function run(t: MediaTask): Promise<MediaResults[keyof MediaResults]> {
  switch (t.kind) {
    case 'thumb': return thumb(t.file);
    case 'preview': return preview(t.source, t.width, t.height);
    case 'mask': return exportMask(t.file, t.source, t.invert);
    case 'painted': return exportPainted(t.file, t.source);
  }
}

self.onmessage = async (e: MessageEvent<{ id: number; task: MediaTask }>) => {
  const { id, task } = e.data;
  let reply: MediaResponse;
  const transfer: Transferable[] = [];
  try {
    const result = await run(task);
    if ('thumb' in result) transfer.push(result.thumb);
    reply = { id, ok: true, result };
  } catch (err) {
    reply = { id, ok: false, message: err instanceof Error ? err.message : String(err) };
  }
  self.postMessage(reply, { transfer });
};
