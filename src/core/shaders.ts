/**
 * Programas WGSL del detector. Los tamaños van escritos en el propio código, así
 * que cada capa tiene su versión y el compilador de la gráfica puede afinarla.
 *
 * Los datos van en filas (una por símbolo del transformer o por píxel) y los
 * canales, de cuatro en cuatro. Todas las medidas de canales son en bloques de 4.
 * Los números llevan siempre su tipo (1u, 1.0): es lo que mejor entienden todos.
 */

const read = (binding: number, name: string, type = 'vec4f') =>
  `@group(0) @binding(${binding}) var<storage, read> ${name}: array<${type}>;\n`;
const write = (binding: number, name: string) =>
  `@group(0) @binding(${binding}) var<storage, read_write> ${name}: array<vec4f>;\n`;
const main = (size: string) => `@compute @workgroup_size(${size}) fn main(@builtin(global_invocation_id) g: vec3u)`;
const each = (n: number, line: (i: number) => string) => Array.from({ length: n }, (_, i) => line(i)).join('\n');

/**
 * Bucle de `count` vueltas, hechas de varias en varias. Safari vigila cada una
 * con un contador en memoria que no se puede optimizar, así que conviene dar pocas.
 */
function loop(count: number, body: (i: string) => string): string {
  const step = [4, 5, 3, 2].find((n) => count % n === 0) ?? 1;
  return `for (var i = 0u; i < ${count}u; i += ${step}u) {\n${each(step, (n) => `{ ${body(n ? `i + ${n}u` : 'i')} }`)}\n}`;
}

export interface Conv {
  inputs: number;
  outputs: number;
  /** Filas de salida. */
  rows: number;
  /** Lado del núcleo; 1 en las capas lineales. */
  kernel?: number;
  stride?: number;
  /** Lado de la imagen (cuadrada) de entrada y de salida, si `kernel` > 1. */
  from?: number;
  to?: number;
  pad?: number;
  /** Pesos en coma flotante, sin comprimir a 8 bits. */
  float?: boolean;
  /** Suma la entrada `r` antes de la activación. */
  residual?: boolean;
  act?: 'relu' | 'gelu';
}

/**
 * Convolución o capa lineal: cada invocación calcula 4 filas × 4 canales.
 * Entradas: a (datos), w (pesos), s (escala y sesgo de cada canal), r (residuo).
 */
export function conv(c: Conv): string {
  const { inputs, outputs, rows, kernel = 1, stride = 1, from = 0, to = 0, pad = 0 } = c;
  const spatial = kernel > 1;
  return `${read(0, 'a')}${read(1, 'w', c.float ? 'mat4x4f' : 'vec4u')}${read(2, 's')}${write(3, 'o')}${c.residual ? read(4, 'r') : ''}
fn gelu(x: vec4f) -> vec4f {
  let z = abs(x) * 0.7071067811865476;
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return 0.5 * (x + abs(x) * (1.0 - e));
}
struct Place { at: u32, inside: f32 }
fn place(row: u32, d: vec2i) -> Place {
  let p = vec2i(vec2u(row % ${to || 1}u, row / ${to || 1}u) * ${stride}u) + d;
  let ok = p.x >= 0 && p.y >= 0 && p.x < ${from} && p.y < ${from};
  return Place(select(0u, u32(p.y * ${from} + p.x) * ${inputs}u, ok), select(0.0, 1.0, ok));
}
${main('8, 8')} {
  let row = g.y * 4u;
  if (g.x >= ${outputs}u || row >= ${rows}u) { return; }
  ${each(4, (i) => `var y${i} = vec4f();`)}
  ${spatial ? `for (var n = 0u; n < ${kernel * kernel}u; n++) {
  let d = vec2i(vec2u(n % ${kernel}u, n / ${kernel}u)) - ${pad};
  ${each(4, (i) => `let p${i} = place(row + ${i}u, d);`)}` : `let n = 0u;\n${each(4, (i) => `let b${i} = (row + ${i}u) * ${inputs}u;`)}`}
  let k = (g.x * ${kernel * kernel}u + n) * ${inputs}u;
  ${loop(inputs, (at) => `${c.float ? `let m = w[k + ${at}];` : `let q = w[k + ${at}];
    let m = mat4x4f(unpack4x8snorm(q.x), unpack4x8snorm(q.y), unpack4x8snorm(q.z), unpack4x8snorm(q.w));`}
    ${each(4, (i) => (spatial ? `y${i} += m * (a[p${i}.at + ${at}] * p${i}.inside);` : `y${i} += m * a[b${i} + ${at}];`))}`)}
  ${spatial ? '}' : ''}
  let scale = s[g.x * 2u];
  let bias = s[g.x * 2u + 1u];
  ${each(4, (i) => {
    const out = `(row + ${i}u) * ${outputs}u + g.x`;
    const value = `y${i} * scale + bias${c.residual ? ` + r[${out}]` : ''}`;
    return `o[${out}] = ${c.act === 'relu' ? `max(${value}, vec4f())` : c.act === 'gelu' ? `gelu(${value})` : value};`;
  })}
}`;
}

/** Normalización de cada fila. Puede saltarse las primeras y dejar hueco entre bloques en la salida. */
export function norm(width: number, rows: number, out = { skip: 0, stride: width, offset: 0 }): string {
  return `${read(0, 'a')}${read(1, 's')}${write(2, 'o')}
${main('32')} {
  if (g.x >= ${rows}u) { return; }
  let b = (g.x + ${out.skip}u) * ${width}u;
  var mean = 0.0;
  ${loop(width, (i) => `mean += dot(a[b + ${i}], vec4f(1.0));`)}
  mean /= ${width * 4}.0;
  var v = 0.0;
  ${loop(width, (i) => `let d = a[b + ${i}] - mean; v += dot(d, d);`)}
  v = inverseSqrt(v / ${width * 4}.0 + 1e-6);
  let c = g.x * ${out.stride}u + ${out.offset}u;
  ${loop(width, (i) => `let j = ${i}; o[c + j] = (a[b + j] - mean) * v * s[j * 2u] + s[j * 2u + 1u];`)}
}`;
}

/** Añade la posición a cada tesela, y delante los dos símbolos especiales. */
export function tokens(width: number, tiles: number): string {
  return `${read(0, 'a')}${read(1, 's')}${write(2, 'o')}
${main('8, 8')} {
  if (g.x >= ${width}u || g.y >= ${tiles + 2}u) { return; }
  let i = g.y * ${width}u + g.x;
  o[i] = s[i] + select(vec4f(), a[max(i, ${2 * width}u) - ${2 * width}u], g.y >= 2u);
}`;
}

export interface Attention {
  heads: number;
  /** Bloques de cada cabeza. */
  size: number;
  /** Símbolos reales; las filas se completan hasta un múltiplo de 4. */
  count: number;
}

const attention = ({ heads, size, count }: Attention) => {
  const quads = Math.ceil(count / 4);
  return { quads, rows: quads * 4, width: heads * size, row: heads * size * 3 };
};

/** Afinidad de cada símbolo con todos los demás: q · k / √d. */
export function scores(t: Attention): string {
  const { quads, rows, width, row } = attention(t);
  return `${read(0, 'a')}${write(1, 'o')}
${main('8, 8')} {
  if (g.x >= ${quads}u || g.y >= ${quads}u) { return; }
  let q = g.y * ${4 * row}u + g.z * ${t.size}u;
  let k = g.x * ${4 * row}u + g.z * ${t.size}u + ${width}u;
  ${each(4, (i) => `var y${i} = vec4f();`)}
  ${loop(t.size, (at) => `let m = mat4x4f(${[0, 1, 2, 3].map((j) => `a[k + ${at} + ${j * row}u]`).join(', ')});
    ${each(4, (i) => `y${i} += a[q + ${at} + ${i * row}u] * m;`)}`)}
  let b = (g.z * ${rows}u + g.y * 4u) * ${quads}u + g.x;
  ${each(4, (i) => `o[b + ${i * quads}u] = y${i} * ${1 / Math.sqrt(t.size * 4)};`)}
}`;
}

/** Softmax de cada fila, sin contar los símbolos de relleno. */
export function softmax(t: Attention): string {
  const { quads, rows } = attention(t);
  const real = [0, 1, 2, 3].map((i) => (t.count % 4 === 0 || i < t.count % 4 ? 'true' : 'false'));
  return `${write(0, 'o')}
${main('64')} {
  if (g.x >= ${rows}u) { return; }
  let b = (g.y * ${rows}u + g.x) * ${quads}u;
  let last = b + ${quads - 1}u;
  o[last] = select(vec4f(-1e9), o[last], vec4<bool>(${real.join(', ')}));
  var top = o[b];
  ${loop(quads, (i) => `top = max(top, o[b + ${i}]);`)}
  let peak = max(max(top.x, top.y), max(top.z, top.w));
  var sum = 0.0;
  ${loop(quads, (i) => `let j = b + ${i}; let e = exp(max(o[j] - peak, vec4f(-80.0))); o[j] = e; sum += dot(e, vec4f(1.0));`)}
  ${loop(quads, (i) => `o[b + ${i}] /= sum;`)}
}`;
}

/** Media de los valores de todos los símbolos, según la afinidad. */
export function attend(t: Attention): string {
  const { quads, rows, width, row } = attention(t);
  return `${read(0, 'a')}${read(1, 'p')}${write(2, 'o')}
${main('8, 8')} {
  if (g.x >= ${width}u || g.y >= ${quads}u) { return; }
  let s = (g.x / ${t.size}u * ${rows}u + g.y * 4u) * ${quads}u;
  ${each(4, (i) => `var y${i} = vec4f();`)}
  ${loop(quads, (at) => `let v = (${at}) * ${4 * row}u + ${2 * width}u + g.x;
    let m = mat4x4f(${[0, 1, 2, 3].map((j) => `a[v + ${j * row}u]`).join(', ')});
    ${each(4, (i) => `y${i} += m * p[s + ${at} + ${i * quads}u];`)}`)}
  let b = g.y * ${4 * width}u + g.x;
  ${each(4, (i) => `o[b + ${i * width}u] = y${i};`)}
}`;
}

/** Amplía el mapa `a` al tamaño del `b` (bilineal) y junta los canales de ambos. */
export function upsample(from: number, to: number, width: number): string {
  return `${read(0, 'a')}${read(1, 'b')}${write(2, 'o')}
${main('8, 8')} {
  if (g.x >= ${to}u || g.y >= ${to}u) { return; }
  let p = clamp((vec2f(g.xy) + 0.5) * ${from / to} - 0.5, vec2f(), vec2f(${from - 1}.0));
  let p0 = vec2u(p);
  let p1 = min(p0 + 1u, vec2u(${from - 1}u));
  let f = p - vec2f(p0);
  let i = g.y * ${to}u + g.x;
  for (var c = 0u; c < ${width}u; c++) {
    let top = mix(a[(p0.y * ${from}u + p0.x) * ${width}u + c], a[(p0.y * ${from}u + p1.x) * ${width}u + c], f.x);
    let low = mix(a[(p1.y * ${from}u + p0.x) * ${width}u + c], a[(p1.y * ${from}u + p1.x) * ${width}u + c], f.x);
    o[i * ${2 * width}u + c] = mix(top, low, f.y);
    o[i * ${2 * width}u + ${width}u + c] = b[i * ${width}u + c];
  }
}`;
}
