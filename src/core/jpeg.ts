/** Lectura y trasplante de metadatos JPEG (EXIF/GPS y XMP del dron). */

export interface JpegInfo {
  /** Etiqueta EXIF Orientation, 1 si no existe. */
  orientation: number;
  /** Posición del valor de Orientation dentro del archivo, o -1. */
  orientationOffset: number;
  littleEndian: boolean;
  /** Segmentos APP1 completos (EXIF y XMP), con su marcador. */
  app1: Uint8Array<ArrayBuffer>[];
}

const HEADER_BYTES = 4 * 1024 * 1024;

export async function readHeader(file: Blob): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await file.slice(0, HEADER_BYTES).arrayBuffer());
}

export function parseJpeg(bytes: Uint8Array<ArrayBuffer>): JpegInfo | null {
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  const info: JpegInfo = { orientation: 1, orientationOffset: -1, littleEndian: false, app1: [] };
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let p = 2;
  while (p + 4 <= bytes.length && bytes[p] === 0xff) {
    const marker = bytes[p + 1];
    if (marker === 0xff) { p++; continue; } // relleno
    if (marker === 0xda || marker === 0xd9) break;
    const size = view.getUint16(p + 2);
    const end = p + 2 + size;
    if (size < 2 || end > bytes.length) break;
    if (marker === 0xe1) {
      info.app1.push(bytes.slice(p, end));
      if (info.orientationOffset < 0) readOrientation(view, p + 4, end, info);
    }
    p = end;
  }
  return info;
}

function readOrientation(view: DataView, start: number, end: number, info: JpegInfo): void {
  if (end - start < 14 || view.getUint32(start) !== 0x45786966 /* "Exif" */) return;
  const tiff = start + 6;
  const order = view.getUint16(tiff);
  if (order !== 0x4949 && order !== 0x4d4d) return;
  const le = order === 0x4949;
  const ifd = tiff + view.getUint32(tiff + 4, le);
  if (ifd + 2 > end) return;
  const count = view.getUint16(ifd, le);
  for (let i = 0; i < count; i++) {
    const e = ifd + 2 + i * 12;
    if (e + 12 > end) return;
    if (view.getUint16(e, le) === 0x0112) {
      const v = view.getUint16(e + 8, le);
      info.orientation = v >= 1 && v <= 8 ? v : 1;
      info.orientationOffset = e + 8;
      info.littleEndian = le;
      return;
    }
  }
}

/** Copia del archivo con Orientation = 1, para decodificar los píxeles tal como están guardados. */
export function withoutRotation(file: Blob, header: Uint8Array<ArrayBuffer>, info: JpegInfo): Blob {
  if (info.orientation === 1) return file;
  const patched = header.slice();
  new DataView(patched.buffer).setUint16(info.orientationOffset, 1, info.littleEndian);
  return new Blob([patched, file.slice(header.length)], { type: file.type });
}

/** Sustituye los APP0/APP1 de un JPEG recién codificado por los segmentos originales. */
export function withMetadata(encoded: Uint8Array<ArrayBuffer>, app1: Uint8Array<ArrayBuffer>[]): Blob {
  let p = 2;
  while (encoded[p] === 0xff && (encoded[p + 1] === 0xe0 || encoded[p + 1] === 0xe1)) {
    p += 2 + ((encoded[p + 2] << 8) | encoded[p + 3]);
  }
  return new Blob([encoded.slice(0, 2), ...app1, encoded.slice(p)], { type: 'image/jpeg' });
}
