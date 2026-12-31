import { inflateSync, crc32 } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import { encodeGrayPng } from '../src/core/png';
import { parseJpeg, withMetadata, withoutRotation } from '../src/core/jpeg';
import { applyTemplate, looksLikeMask, outputDirs, PRESETS, templateError } from '../src/core/names';

describe('PNG', () => {
  it('escribe un PNG gris de 8 bits válido con los píxeles exactos', async () => {
    const W = 301, H = 197;
    const px = (x: number, y: number) => ((x * 7 + y * y) % 5 === 0 ? 255 : 0);
    const blob = await encodeGrayPng(W, H, (y, row) => { for (let x = 0; x < W; x++) row[x] = px(x, y); });
    const b = Buffer.from(await blob.arrayBuffer());
    expect(b.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
    const chunks: Record<string, Buffer> = {};
    for (let p = 8; p < b.length; ) {
      const n = b.readUInt32BE(p);
      expect(b.readUInt32BE(p + 8 + n)).toBe(crc32(b.subarray(p + 4, p + 8 + n)));
      chunks[b.toString('latin1', p + 4, p + 8)] = b.subarray(p + 8, p + 8 + n);
      p += 12 + n;
    }
    expect([chunks.IHDR.readUInt32BE(0), chunks.IHDR.readUInt32BE(4), ...chunks.IHDR.subarray(8)]).toEqual([W, H, 8, 0, 0, 0, 0]);
    const raw = inflateSync(chunks.IDAT);
    expect(raw.length).toBe(H * (W + 1));
    const prev = new Uint8Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      prev[x] = prev[x] + raw[y * (W + 1) + 1 + x];
      if (prev[x] !== px(x, y)) throw new Error(`píxel ${x},${y}`);
    }
  });
});

function fakeJpeg(orientation: number, le: boolean): Uint8Array<ArrayBuffer> {
  const tiff = new DataView(new ArrayBuffer(26));
  tiff.setUint16(0, le ? 0x4949 : 0x4d4d);
  tiff.setUint16(2, 42, le);
  tiff.setUint32(4, 8, le);
  tiff.setUint16(8, 1, le);
  tiff.setUint16(10, 0x0112, le);
  tiff.setUint16(12, 3, le);
  tiff.setUint32(14, 1, le);
  tiff.setUint16(18, orientation, le);
  const exif = [0x45, 0x78, 0x69, 0x66, 0, 0, ...new Uint8Array(tiff.buffer)];
  const xmp = [...new TextEncoder().encode('http://ns.adobe.com/xap/1.0/\0<x/>')];
  const seg = (m: number, d: number[]) => [0xff, m, (d.length + 2) >> 8, (d.length + 2) & 255, ...d];
  return Uint8Array.from([0xff, 0xd8, ...seg(0xe1, exif), ...seg(0xe1, xmp), ...seg(0xdb, [1, 2, 3]), 0xff, 0xda, 0, 2, 9, 9, 0xff, 0xd9]);
}

describe('JPEG', () => {
  for (const le of [true, false]) {
    it(`lee y neutraliza la orientación (${le ? 'II' : 'MM'})`, async () => {
      const bytes = fakeJpeg(6, le);
      const info = parseJpeg(bytes)!;
      expect(info.orientation).toBe(6);
      expect(info.app1).toHaveLength(2);
      const fixed = new Uint8Array(await withoutRotation(new Blob([bytes]), bytes, info).arrayBuffer());
      expect(fixed.length).toBe(bytes.length);
      expect(parseJpeg(fixed)!.orientation).toBe(1);
    });
  }

  it('trasplanta EXIF y XMP al JPEG nuevo', async () => {
    const src = parseJpeg(fakeJpeg(8, true))!;
    const encoded = Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0, 4, 1, 1, 0xff, 0xdb, 0, 3, 7, 0xff, 0xda, 0, 2, 5, 0xff, 0xd9]);
    const out = new Uint8Array(await withMetadata(encoded, src.app1).arrayBuffer());
    const info = parseJpeg(out)!;
    expect(info.orientation).toBe(8);
    expect(info.app1).toEqual(src.app1);
    expect([...out.slice(-12)]).toEqual([0xff, 0xdb, 0, 3, 7, 0xff, 0xda, 0, 2, 5, 0xff, 0xd9]);
  });

  it('no confunde otros formatos con JPEG', () => expect(parseJpeg(new Uint8Array([137, 80, 78, 71]))).toBeNull());
});

describe('nombres', () => {
  const name = (id: string) => applyTemplate(PRESETS.find((p) => p.id === id)!.template, 'DJI_0018.JPG');
  it('sigue la convención de cada programa', () => {
    expect(name('metashape')).toBe('DJI_0018_mask.png');
    expect(name('realityscan')).toBe('DJI_0018.JPG.mask.png');
    expect(name('odm')).toBe('DJI_0018_mask.png');
    expect(name('colmap')).toBe('DJI_0018.JPG.png');
  });
  it('reconoce todas sus propias máscaras para no cargarlas como fotos', () => {
    for (const p of PRESETS) expect(looksLikeMask(applyTemplate(p.template, 'DJI_0018.JPG'))).toBe(true);
    for (const n of ['DJI_0018.JPG', 'mask_maker.png', 'unmasked.jpg', 'IMG.2024.jpg']) expect(looksLikeMask(n)).toBe(false);
  });
  it('valida la plantilla', () => {
    expect(templateError('{nombre}_mask.png')).toBeNull();
    for (const t of ['mask.png', '{nombre}', 'a/{nombre}.png']) expect(templateError(t)).toBeTruthy();
  });
  it('quita la carpeta común y evita choques de nombre', () => {
    const p = (dir: string, n: string) => ({ dir, name: n });
    expect(outputDirs([p('vuelo', 'a.jpg'), p('vuelo', 'b.jpg')])).toEqual(['', '']);
    expect(outputDirs([p('v/100MEDIA', 'a.jpg'), p('v/101MEDIA', 'a.jpg')])).toEqual(['100MEDIA', '101MEDIA']);
    expect(outputDirs([p('', 'a.jpg'), p('', 'A.png'), p('', 'a.jpg')])).toEqual(['', 'repetidas_2', 'repetidas_3']);
  });
});
