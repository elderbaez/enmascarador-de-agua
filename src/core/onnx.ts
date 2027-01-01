/**
 * Lector mínimo de archivos ONNX: saca los pesos por su nombre y los metadatos,
 * sin interpretar el grafo. El formato es protobuf; los números de campo son los
 * de onnx.proto.
 */
export interface Weights {
  dims: number[];
  data: Float32Array | Int8Array;
}

const MODEL = { graph: 7, metadata: 14 };
const GRAPH = { initializer: 5 };
const TENSOR = { dims: 1, type: 2, name: 8, raw: 9 };
const FLOAT = 1, INT8 = 3;

interface Field {
  id: number;
  /** Valor de los campos numéricos. */
  value: number;
  /** Contenido de los campos con longitud. */
  bytes: Uint8Array;
}

function* fields(bytes: Uint8Array): Generator<Field> {
  const none = bytes.subarray(0, 0);
  let at = 0;
  const varint = () => {
    let value = 0, scale = 1;
    for (;;) {
      const b = bytes[at++];
      value += (b & 127) * scale;
      if (b < 128) return value;
      scale *= 128;
    }
  };
  while (at < bytes.length) {
    const tag = varint();
    const id = Math.floor(tag / 8);
    const wire = tag % 8;
    if (wire === 0) yield { id, value: varint(), bytes: none };
    else if (wire === 2) {
      const size = varint();
      if (at + size > bytes.length) throw new Error('El modelo está incompleto.');
      yield { id, value: 0, bytes: bytes.subarray(at, (at += size)) };
    } else if (wire === 1 || wire === 5) {
      at += wire === 1 ? 8 : 4;
      yield { id, value: 0, bytes: none };
    } else throw new Error('El modelo no se puede leer.');
  }
}

export function readOnnx(file: Uint8Array): { weights: Map<string, Weights>; metadata: Map<string, string> } {
  const text = (b: Uint8Array) => new TextDecoder().decode(b);
  const weights = new Map<string, Weights>();
  const metadata = new Map<string, string>();
  for (const part of fields(file)) {
    if (part.id === MODEL.metadata) {
      const [key, value] = [...fields(part.bytes)];
      metadata.set(text(key.bytes), text(value.bytes));
    }
    if (part.id !== MODEL.graph) continue;
    for (const { id, bytes } of fields(part.bytes)) {
      if (id !== GRAPH.initializer) continue;
      const dims: number[] = [];
      let type = 0, name = '', raw = bytes.subarray(0, 0);
      for (const f of fields(bytes)) {
        if (f.id === TENSOR.dims) dims.push(f.value);
        else if (f.id === TENSOR.type) type = f.value;
        else if (f.id === TENSOR.name) name = text(f.bytes);
        else if (f.id === TENSOR.raw) raw = f.bytes;
      }
      if (type === INT8) weights.set(name, { dims, data: new Int8Array(raw.buffer, raw.byteOffset, raw.length) });
      if (type === FLOAT) weights.set(name, { dims, data: new Float32Array(raw.slice().buffer) });
    }
  }
  return { weights, metadata };
}
