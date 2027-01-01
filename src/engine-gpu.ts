/**
 * El detector en la gráfica, con WebGPU y sin pasar por ONNX Runtime: su versión
 * para WebGPU hace que Safari se quede sin memoria (ver engine-cpu.ts). La red es
 * la de scripts/modelo/red.py; aquí se repite capa a capa.
 */
import type { Engine } from './core/messages';
import { readOnnx, type Weights } from './core/onnx';
import * as wgsl from './core/shaders';
import { TILE } from './core/tiles';

const OUT = TILE / 2;
const PATCH = 14;
const GRID = TILE / PATCH;
const HEADS = 6;
/** Ancho del transformer, en bloques de 4 canales. */
const WIDTH = 96;
const DEPTH = 12;
/** Capas cuyas salidas usa el decodificador. */
const TAPS = [3, 6, 9, 12];
const TOKENS = GRID * GRID + 2;
const ROWS = Math.ceil(TOKENS / 4) * 4;

type Layer = Omit<wgsl.Conv, 'float' | 'residual'> & {
  input: GPUBuffer;
  /** Dónde dejar el resultado; por defecto, en un búfer nuevo. */
  output?: GPUBuffer;
  residual?: GPUBuffer;
  /** Multiplica cada canal de salida. */
  gain?: ArrayLike<number>;
  /** La red espera la entrada en 0..1 y aquí va en −1..1. */
  shifted?: boolean;
};

/** Lista de pasos que se graba una vez y se repite con cada tesela. */
class Program {
  private readonly steps: { pipeline: GPUComputePipeline; group: GPUBindGroup; size: number[] }[] = [];
  /** Las 12 capas del transformer comparten programas: cada uno se compila una vez. */
  private readonly pipelines = new Map<string, GPUComputePipeline>();

  constructor(private readonly device: GPUDevice, private readonly weights: Map<string, Weights>) {}

  buffer(blocks: number, extra = 0): GPUBuffer {
    return this.device.createBuffer({ size: blocks * 16, usage: GPUBufferUsage.STORAGE | extra });
  }

  fill(data: Float32Array<ArrayBuffer> | Int8Array<ArrayBuffer>): GPUBuffer {
    const buffer = this.buffer(Math.ceil(data.byteLength / 16), GPUBufferUsage.COPY_DST);
    this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  step(code: string, buffers: GPUBuffer[], ...size: number[]): void {
    let pipeline = this.pipelines.get(code);
    if (!pipeline) {
      const module = this.device.createShaderModule({ code });
      pipeline = this.device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      this.pipelines.set(code, pipeline);
    }
    const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }));
    const group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    this.steps.push({ pipeline, group, size });
  }

  weight(name: string): Weights {
    const w = this.weights.get(name);
    if (!w) throw new Error(`Falta ${name} en el modelo.`);
    return w;
  }

  layer(name: string, { input, output, residual, gain, shifted, ...conv }: Layer): GPUBuffer {
    const packed = this.weights.has(`${name}.weight_q`);
    const w = this.weight(packed ? `${name}.weight_q` : `${name}.weight`);
    const scale = packed ? this.weight(`${name}.weight_escala`).data : null;
    const { blocks, sums } = pack(w);
    const bias = this.weight(`${name}.bias`).data;
    const s = new Float32Array(conv.outputs * 8);
    for (let i = 0; i < bias.length; i++) {
      const at = (i >> 2) * 8 + (i & 3);
      const g = (gain?.[i] ?? 1) * (shifted ? 0.5 : 1);
      const unit = scale ? scale[i] : 1;
      s[at] = g * unit * (packed ? 127 : 1); // los pesos de 8 bits llegan al programa divididos entre 127
      s[at + 4] = (gain?.[i] ?? 1) * bias[i] + (shifted ? g * unit * sums[i] : 0);
    }
    const target = output ?? this.buffer(Math.ceil(conv.rows / 4) * 4 * conv.outputs);
    this.step(
      wgsl.conv({ ...conv, float: !packed, residual: !!residual }),
      [input, this.fill(blocks), this.fill(s), target, ...(residual ? [residual] : [])],
      conv.outputs / 8, conv.rows / 32,
    );
    return target;
  }

  /** Convolución de 3 × 3 con ReLU, de lado `from` a lado `to`. */
  conv3(name: string, input: GPUBuffer, inputs: number, outputs: number, from: number, to: number, residual?: GPUBuffer): GPUBuffer {
    return this.layer(name, { input, residual, inputs, outputs, from, to, rows: to * to, kernel: 3, stride: from / to, pad: 1, act: 'relu' });
  }

  residual(name: string, x: GPUBuffer, width: number, side: number): GPUBuffer {
    return this.conv3(`${name}.b.0`, this.conv3(`${name}.a.0`, x, width, width, side, side), width, width, side, side, x);
  }

  /** Sube de resolución: reduce canales, amplía `x` y le junta el detalle de `skip`. */
  rise(name: string, x: GPUBuffer, inputs: number, from: number, skip: GPUBuffer, width: number, to: number): GPUBuffer {
    const small = this.layer(name, { input: x, inputs, outputs: width, rows: from * from });
    const joined = this.buffer(Math.ceil((to * to) / 4) * 4 * 2 * width);
    this.step(wgsl.upsample(from, to, width), [small, skip, joined], to / 8, to / 8);
    return joined;
  }

  norm(name: string, input: GPUBuffer, output: GPUBuffer, rows = ROWS, out?: Parameters<typeof wgsl.norm>[2]): void {
    const { data: scale } = this.weight(`${name}.weight`);
    const { data: bias } = this.weight(`${name}.bias`);
    const s = new Float32Array(scale.length * 2);
    for (let i = 0; i < scale.length; i++) {
      s[(i >> 2) * 8 + (i & 3)] = scale[i];
      s[(i >> 2) * 8 + 4 + (i & 3)] = bias[i];
    }
    this.step(wgsl.norm(WIDTH, rows, out), [input, this.fill(s), output], rows / 32);
  }

  run(output: GPUBuffer, target: GPUBuffer): void {
    // En varios envíos, para no acaparar la gráfica: el sistema corta los trabajos muy largos.
    const PER_BATCH = 27;
    for (let i = 0; i < this.steps.length; i += PER_BATCH) {
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (const { pipeline, group, size: [x, y = 1, z = 1] } of this.steps.slice(i, i + PER_BATCH)) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(x), Math.ceil(y), z);
      }
      pass.end();
      if (i + PER_BATCH >= this.steps.length) encoder.copyBufferToBuffer(output, 0, target, 0, target.size);
      this.device.queue.submit([encoder.finish()]);
    }
  }
}

/**
 * Reordena los pesos en bloques de 4 entradas × 4 salidas, como los lee el
 * programa. También devuelve la suma de los de cada salida.
 */
export function pack({ dims, data }: Weights): { blocks: Float32Array<ArrayBuffer> | Int8Array<ArrayBuffer>; sums: Float64Array } {
  const linear = dims.length === 2;
  const [outputs, inputs] = linear ? [dims[1], dims[0]] : dims;
  const area = linear ? 1 : dims[2] * dims[3];
  const width = Math.ceil(inputs / 4);
  const size = Math.ceil(outputs / 4) * area * width * 16;
  const blocks = data instanceof Int8Array ? new Int8Array(size) : new Float32Array(size);
  const sums = new Float64Array(outputs);
  for (let o = 0; o < outputs; o++) {
    for (let i = 0; i < inputs; i++) {
      for (let n = 0; n < area; n++) {
        const v = data[linear ? i * outputs + o : (o * inputs + i) * area + n];
        blocks[(((o >> 2) * area + n) * width + (i >> 2)) * 16 + (i & 3) * 4 + (o & 3)] = v;
        sums[o] += v;
      }
    }
  }
  return { blocks, sums };
}

/** Graba la red entera. Los comentarios de tamaños están en canales. */
function build(p: Program, image: GPUBuffer): GPUBuffer {
  // Codificador: transformer de 1 + 1 + 36 × 36 símbolos de 384 canales
  const patches = p.layer('vit.patch', {
    input: image, inputs: 1, outputs: WIDTH, rows: GRID * GRID, kernel: PATCH, stride: PATCH, from: TILE, to: GRID, shifted: true,
  });
  const places = new Float32Array(ROWS * WIDTH * 4);
  places.set(p.weight('vit.start').data);
  places.set(p.weight('vit.reg').data, WIDTH * 4);
  places.set(p.weight('vit.positions').data, WIDTH * 8);
  const x = p.buffer(ROWS * WIDTH);
  p.step(wgsl.tokens(WIDTH, GRID * GRID), [patches, p.fill(places), x], WIDTH / 8, TOKENS / 8);

  const attention: wgsl.Attention = { heads: HEADS, size: WIDTH / HEADS, count: TOKENS };
  const quads = ROWS / 4;
  const mid = p.buffer(ROWS * WIDTH);
  const normed = p.buffer(ROWS * WIDTH);
  const qkv = p.buffer(ROWS * WIDTH * 3);
  const affinity = p.buffer(HEADS * ROWS * quads);
  const mixed = p.buffer(ROWS * WIDTH);
  const hidden = p.buffer(ROWS * WIDTH * 4);
  const features = p.buffer(GRID * GRID * WIDTH * TAPS.length);
  for (let i = 0; i < DEPTH; i++) {
    const name = `vit.blocks.${i}`;
    p.norm(`${name}.norm1`, x, normed);
    p.layer(`${name}.qkv`, { input: normed, output: qkv, inputs: WIDTH, outputs: WIDTH * 3, rows: ROWS });
    p.step(wgsl.scores(attention), [qkv, affinity], quads / 8, quads / 8, HEADS);
    p.step(wgsl.softmax(attention), [affinity], ROWS / 64, HEADS);
    p.step(wgsl.attend(attention), [qkv, affinity, mixed], WIDTH / 8, quads / 8);
    p.layer(`${name}.proj`, {
      input: mixed, output: mid, residual: x, gain: p.weight(`${name}.g1`).data, inputs: WIDTH, outputs: WIDTH, rows: ROWS,
    });
    p.norm(`${name}.norm2`, mid, normed);
    p.layer(`${name}.fc1`, { input: normed, output: hidden, inputs: WIDTH, outputs: WIDTH * 4, rows: ROWS, act: 'gelu' });
    p.layer(`${name}.fc2`, {
      input: hidden, output: x, residual: mid, gain: p.weight(`${name}.g2`).data, inputs: WIDTH * 4, outputs: WIDTH, rows: ROWS,
    });
    const tap = TAPS.indexOf(i + 1);
    if (tap >= 0) p.norm('vit.norm', x, features, GRID * GRID, { skip: 2, stride: WIDTH * TAPS.length, offset: tap * WIDTH });
  }

  // Rama de detalle: 24 canales a 1/2, 48 a 1/4 y 96 a 1/8
  const half = p.conv3('s1.1.0', p.conv3('s1.0.0', image, 1, 6, TILE, 252), 6, 6, 252, 252);
  const quarter = p.conv3('s2.1.0', p.conv3('s2.0.0', half, 6, 12, 252, 126), 12, 12, 126, 126);
  const eighth = p.conv3('s3.1.0', p.conv3('s3.0.0', quarter, 12, 24, 126, 63), 24, 24, 63, 63);

  // Decodificador: de 160 canales a 1
  const top = p.layer('red', { input: features, inputs: WIDTH * TAPS.length, outputs: 40, rows: GRID * GRID });
  let z = p.rise('l8', p.residual('top', top, 40, GRID), 40, GRID, eighth, 24, 63);
  z = p.residual('f8.1', p.conv3('f8.0.0', z, 48, 24, 63, 63), 24, 63);
  z = p.rise('l4', z, 24, 63, quarter, 12, 126);
  z = p.residual('f4.1', p.conv3('f4.0.0', z, 24, 12, 126, 126), 12, 126);
  z = p.rise('l2', z, 12, 126, half, 6, 252);
  z = p.conv3('f2.1.0', p.conv3('f2.0.0', z, 12, 6, 252, 252), 6, 6, 252, 252);
  return p.layer('out', { input: z, output: p.buffer(OUT * OUT, GPUBufferUsage.COPY_SRC), inputs: 6, outputs: 1, rows: OUT * OUT });
}

/** La misma imagen que genera scripts/modelo/exportar.py: agua a la izquierda y tejados a la derecha. */
export function testImage(): Float32Array {
  const image = new Float32Array(TILE * TILE * 3);
  for (let y = 0, i = 0; y < TILE; y++) {
    for (let x = 0; x < TILE; x++) {
      const wave = 6 * Math.sin(x / 9 + y / 23);
      const roof = ((Math.floor(x / 42) + Math.floor(y / 36)) % 2) * 110;
      const grain = (x * 7 + y * 13) % 29;
      const water = x < 230 + 30 * Math.sin(y / 50);
      image[i++] = water ? 44 + wave : 96 + roof + grain;
      image[i++] = water ? 58 + wave : 84 + roof * 0.6 + grain;
      image[i++] = water ? 62 + wave : 60 + roof * 0.5 + grain;
    }
  }
  return image;
}

/** Diferencia media, en logits, entre un resultado y la respuesta correcta guardada en el modelo. */
export function testError(logits: Float32Array, answer: string): number {
  const expected = answer.split(' ').map(Number);
  const side = Math.sqrt(expected.length);
  let sum = 0;
  expected.forEach((v, i) => { sum += Math.abs(v - logits[(7 + 16 * Math.floor(i / side)) * OUT + 7 + 16 * (i % side)]); });
  return sum / expected.length;
}

/** Devuelve null si no hay WebGPU o si la gráfica no da el resultado correcto. */
export async function gpuEngine(model: Uint8Array): Promise<Engine | null> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
  if (!adapter) return null;
  const device = await adapter.requestDevice();
  const { weights, metadata } = readOnnx(model);
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  const program = new Program(device, weights);
  const image = program.buffer(TILE * TILE, GPUBufferUsage.COPY_DST);
  const output = build(program, image);
  const target = device.createBuffer({ size: output.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  const run = async (input: Float32Array): Promise<Float32Array> => {
    const pixels = new Float32Array(TILE * TILE * 4);
    for (let i = 0, j = 0; i < input.length; j++) {
      for (let c = 0; c < 3; c++) pixels[j * 4 + c] = input[i++] / 127.5 - 1;
    }
    device.queue.writeBuffer(image, 0, pixels);
    program.run(output, target);
    await target.mapAsync(GPUMapMode.READ);
    const blocks = new Float32Array(target.getMappedRange());
    const logits = new Float32Array(OUT * OUT).map((_, i) => blocks[i * 4]);
    target.unmap();
    return logits;
  };

  const logits = await run(testImage());
  const errors = [await device.popErrorScope(), await device.popErrorScope()];
  const error = testError(logits, metadata.get('prueba') ?? '');
  if (errors.some(Boolean) || !(error < 0.05)) {
    console.warn('La gráfica no da el resultado esperado; se usará la CPU.', error, ...errors.map((e) => e?.message));
    device.destroy();
    return null;
  }
  return { backend: 'webgpu', run };
}
