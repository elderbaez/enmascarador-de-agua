/**
 * Codificador PNG de 8 bits en escala de grises, fila a fila. Evita pasar la
 * máscara por un <canvas>: no hay límite de tamaño, ni cuatro canales que los
 * programas de fotogrametría puedan malinterpretar, ni suavizado de valores.
 */
const CRC = new Uint32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c;
});

function chunk(type: string, data: Uint8Array): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  let c = 0xffffffff;
  for (let i = 4; i < 8 + data.length; i++) c = CRC[(c ^ out[i]) & 255] ^ (c >>> 8);
  view.setUint32(8 + data.length, (c ^ 0xffffffff) >>> 0);
  return out;
}

/** `fillRow` escribe los valores de gris (0..255) de la fila `y`. */
export async function encodeGrayPng(
  width: number,
  height: number,
  fillRow: (y: number, row: Uint8Array) => void,
): Promise<Blob> {
  let y = 0;
  let prev = new Uint8Array(width);
  let row = new Uint8Array(width);
  const ROWS = 64;
  const raw = new ReadableStream<Uint8Array<ArrayBuffer>>({
    pull(ctrl) {
      const rows = Math.min(ROWS, height - y);
      const buf = new Uint8Array(rows * (width + 1));
      for (let k = 0; k < rows; k++, y++) {
        fillRow(y, row);
        const o = k * (width + 1);
        buf[o] = 2; // filtro "Up": las filas iguales quedan a cero
        for (let x = 0; x < width; x++) buf[o + 1 + x] = row[x] - prev[x];
        [prev, row] = [row, prev];
      }
      ctrl.enqueue(buf);
      if (y >= height) ctrl.close();
    },
  });
  const idat = new Uint8Array(await new Response(raw.pipeThrough(new CompressionStream('deflate'))).arrayBuffer());

  const ihdr = new Uint8Array(13);
  const view = new DataView(ihdr.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  ihdr[8] = 8; // bits por muestra; el resto a cero = gris, sin entrelazado
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  return new Blob([signature, chunk('IHDR', ihdr), chunk('IDAT', idat), chunk('IEND', new Uint8Array(0))], {
    type: 'image/png',
  });
}
