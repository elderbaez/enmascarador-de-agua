import { EDIT_LAND, EDIT_NONE, EDIT_WATER, workSize, type MaskParams } from './core/mask';
import { hasGpu } from './core/gpu';
import type { DetectRequest, DetectResponse } from './core/messages';
import { MediaPool } from './pool';
import { DEFAULT_PARAMS, hasMask, sourceOf, type Photo } from './state';
import { $, onPress, plural, press, toast } from './ui/dom';
import { Editor, type Tool, type View } from './ui/editor';
import { setupExport } from './ui/export';
import { fromDrop, fromInput, sortIncoming, type Incoming } from './ui/files';
import { formatPercent, PhotoList } from './ui/list';

type Quality = 'preciso' | 'rapido';

const photos: Photo[] = [];
const params: MaskParams = { ...DEFAULT_PARAMS };
const pool = new MediaPool();
let quality: Quality = 'preciso';
let nextId = 1;
let unsaved = false;

// ------------------------------------------------------------------ editor

const editor = new Editor($<HTMLCanvasElement>('canvas'), {
  edited(p) {
    unsaved = true;
    list.update(p);
    refreshPreview(p);
    refreshButtons();
  },
  updated(p, coverage) {
    p.coverage = coverage;
    $('readout').textContent = `${p.fullW} × ${p.fullH} · ${hasMask(p) ? `${formatPercent(coverage)} agua` : 'sin analizar'}`;
    list.update(p);
  },
  history(canUndo, canRedo) {
    $<HTMLButtonElement>('undo').disabled = !canUndo;
    $<HTMLButtonElement>('redo').disabled = !canRedo;
  },
  busy(on) {
    $('busy').hidden = !on;
  },
  failed(p, message) {
    fail(p, message);
    $('failure').textContent = message;
    $('failure').hidden = false;
  },
});

const list = new PhotoList($('photos'), (p) => void show(p), remove);

async function show(p: Photo | null): Promise<void> {
  if (p && p === editor.photo) return;
  $('failure').hidden = true;
  $('readout').textContent = '';
  list.select(p);
  const opening = editor.open(p);
  refreshButtons();
  await opening;
  refreshButtons();
}

function step(delta: number): void {
  const i = photos.indexOf(editor.photo!);
  const next = photos[i + delta];
  if (next) void show(next);
}

// ------------------------------------------------------------------- fotos

function add(incoming: Incoming[]): void {
  const { photos: found, masks, unsupported } = sortIncoming(incoming);
  const signature = (f: File, dir: string) => `${dir}/${f.name}/${f.size}/${f.lastModified}`;
  const known = new Set(photos.map((p) => signature(p.file, p.dir)));
  const fresh = found.filter((i) => !known.has(signature(i.file, i.dir)));
  for (const { file, dir } of fresh) {
    const p: Photo = {
      id: nextId++, file, name: file.name, dir, status: 'new', error: null,
      fullW: 0, fullH: 0, w: 0, h: 0, prob: null, edits: null, coverage: null, thumb: null,
    };
    photos.push(p);
    list.add(p);
    pool.run({ kind: 'thumb', file }).then(
      ({ thumb, fullW, fullH }) => {
        if (!photos.includes(p)) return thumb.close();
        Object.assign(p, { thumb, fullW, fullH }, workSize(fullW, fullH));
        list.setThumb(p);
        if (hasMask(p)) refreshPreview(p);
      },
      () => fail(p, 'El navegador no puede abrir este archivo.'),
    );
  }
  const notes: string[] = [];
  if (unsupported) notes.push(`${plural(unsupported, 'archivo TIFF o RAW omitido', 'archivos TIFF o RAW omitidos')}: conviértelos antes a JPG.`);
  if (masks) notes.push(`${plural(masks, 'máscara omitida', 'máscaras omitidas')}.`);
  if (found.length > fresh.length) notes.push(`${plural(found.length - fresh.length, 'foto ya estaba', 'fotos ya estaban')} en la lista.`);
  if (!incoming.length || (!found.length && !notes.length)) notes.push('No hay fotos en lo que has elegido.');
  if (notes.length) toast(notes.join(' '));
  if (!editor.photo && photos.length) {
    delete $('layout').dataset.empty;
    void show(photos[0]);
  }
  refreshButtons();
}

function fail(p: Photo, message: string): void {
  p.status = 'error';
  p.error = message;
  list.update(p);
  refreshButtons();
}

function remove(p: Photo): void {
  const i = photos.indexOf(p);
  if (i < 0 || (p.edits && !confirm(`¿Quitar ${p.name}? Se perderán sus retoques.`))) return;
  photos.splice(i, 1);
  list.remove(p);
  p.thumb?.close();
  if (editor.photo === p) void show(photos[i] ?? photos[i - 1] ?? null);
  if (!photos.length) {
    $('layout').dataset.empty = '';
    unsaved = false;
  }
  refreshButtons();
}

// -------------------------------------------------- miniaturas con máscara

/** Versión de la última vista previa pedida para cada foto; las anteriores se descartan. */
const previewVersion = new Map<number, number>();

function refreshPreview(p: Photo): void {
  const version = (previewVersion.get(p.id) ?? 0) + 1;
  previewVersion.set(p.id, version);
  if (!hasMask(p)) return list.setMask(p, null);
  if (!p.thumb) return;
  const { width, height } = p.thumb;
  pool.run({ kind: 'preview', source: sourceOf(p, params), width, height }).then(({ mask, coverage }) => {
    if (previewVersion.get(p.id) !== version || !photos.includes(p)) return;
    p.coverage = coverage;
    list.setMask(p, mask);
    list.update(p);
  }, () => {});
}

let previewTimer = 0;
function paramsChanged(): void {
  if (photos.some(hasMask)) unsaved = true;
  showParams();
  editor.setParams(params);
  clearTimeout(previewTimer);
  previewTimer = window.setTimeout(() => photos.filter(hasMask).forEach(refreshPreview), 250);
}

// --------------------------------------------------------------- detección

const detector = new Worker(new URL('./detect.worker.ts', import.meta.url), { type: 'module' });
const queue: Photo[] = [];
let running: Photo | null = null;
let batch = { total: 0, done: 0, failed: 0, started: 0 };
let backend: 'webgpu' | 'wasm' | null = null;

function enqueue(targets: Photo[]): void {
  if (!targets.length) return;
  $('detect-error').hidden = true;
  if (!running) batch = { total: 0, done: 0, failed: 0, started: 0 };
  for (const p of targets) {
    p.status = 'queued';
    p.error = null;
    queue.push(p);
    list.update(p);
  }
  batch.total += targets.length;
  $('progress').hidden = false;
  $('progress-text').textContent = 'Preparando…';
  $<HTMLProgressElement>('progress-bar').value = 0;
  next();
}

function next(): void {
  if (running) return;
  let p = queue.shift();
  while (p && !photos.includes(p)) {
    batch.total--;
    p = queue.shift();
  }
  if (!p) {
    $('progress').hidden = true;
    if (batch.done && batch.total > 1) {
      toast(`${plural(batch.done, 'foto analizada', 'fotos analizadas')}${batch.failed ? `, ${batch.failed} con error` : ''}. Revisa las miniaturas antes de exportar.`);
    }
    return refreshButtons();
  }
  running = p;
  p.status = 'running';
  list.update(p);
  const request: DetectRequest = { id: p.id, file: p.file, modelUrl: new URL(`models/agua-${quality}.onnx`, document.baseURI).href };
  detector.postMessage(request);
  refreshButtons();
}

function stopQueue(): void {
  for (const p of queue.splice(0)) {
    p.status = p.prob ? 'done' : 'new';
    list.update(p);
  }
}

function showProgress(): void {
  const finished = batch.done + batch.failed;
  $<HTMLProgressElement>('progress-bar').value = finished / batch.total;
  let text = `${finished} de ${batch.total}`;
  // La primera foto incluye la preparación del modelo, así que no cuenta para estimar.
  if (finished > 1) {
    const seconds = ((performance.now() - batch.started) / (finished - 1)) * (batch.total - finished) / 1000;
    if (seconds > 5) text += seconds < 90 ? ` · quedan ${Math.round(seconds)} s` : ` · quedan ${Math.round(seconds / 60)} min`;
  } else batch.started = performance.now();
  $('progress-text').textContent = text;
}

detector.onmessage = (e: MessageEvent<DetectResponse>) => {
  const m = e.data;
  const p = running;
  if (!p || m.id !== p.id) return;
  switch (m.type) {
    case 'download': {
      const mb = (n: number) => Math.round(n / 1e6);
      $<HTMLProgressElement>('progress-bar').value = m.total ? m.loaded / m.total : 0;
      $('progress-text').textContent = `Descargando modelo: ${mb(m.loaded)}${m.total ? ` de ${mb(m.total)}` : ''} MB`;
      return;
    }
    case 'ready':
      backend = m.backend;
      showQuality();
      $('progress-text').textContent = 'Analizando la primera foto…';
      return;
    case 'done':
      Object.assign(p, { prob: m.prob, fullW: m.fullW, fullH: m.fullH, w: m.w, h: m.h, status: 'done', coverage: null });
      batch.done++;
      unsaved = true;
      if (editor.photo === p) void editor.reloadDetection();
      refreshPreview(p);
      break;
    case 'error':
      if (m.fatal) {
        p.status = p.prob ? 'done' : 'new';
        stopQueue();
        detectorFailed(m.message);
      } else {
        batch.failed++;
        p.status = 'error';
        p.error = m.message;
      }
  }
  running = null;
  list.update(p);
  if (batch.total) showProgress();
  next();
};
detector.onerror = (e) => {
  if (running) running.status = running.prob ? 'done' : 'new';
  if (running) list.update(running);
  running = null;
  stopQueue();
  detectorFailed(e.message);
  next();
};

function detectorFailed(message: string): void {
  $('detect-error').hidden = false;
  $('detect-error').textContent = `No se ha podido iniciar la detección. ${message || ''} Puedes marcar el agua a mano con la varita.`;
}

// ---------------------------------------------------------------- controles

function refreshButtons(): void {
  const usable = photos.filter((p) => p.status !== 'error');
  const pending = usable.filter((p) => p.status === 'new');
  const detect = $<HTMLButtonElement>('detect');
  detect.disabled = !!running || !usable.length;
  detect.classList.toggle('primary', pending.length > 0);
  detect.textContent = pending.length
    ? `Detectar agua en ${plural(pending.length, 'foto', 'fotos')}`
    : `Repetir en ${plural(usable.length, 'foto', 'fotos')}`;
  const p = editor.photo;
  const openable = !!p && p.fullW > 0;
  $<HTMLButtonElement>('detect-one').disabled = !openable || p.status === 'queued' || p.status === 'running';
  $<HTMLButtonElement>('no-water').disabled = !openable;
  $<HTMLButtonElement>('clear-edits').disabled = !p?.edits;
  $<HTMLButtonElement>('open-export').disabled = !photos.some(hasMask);
}

function showQuality(): void {
  press('quality', quality);
  const speed = backend === 'wasm' && quality === 'preciso' ? ' Este navegador no usa la gráfica, así que tardará varios segundos por foto.' : '';
  $('quality-note').textContent =
    (quality === 'preciso'
      ? 'Recomendada. La primera vez descarga un modelo de 42 MB.'
      : 'Más ligera (3 MB), pero falla más con agua turbia o poco contrastada.') + speed;
}

const areaFraction = (step: number) => (step / 20) ** 2 * 0.05;

function showParams(): void {
  $('out-sensitivity').textContent = `${Math.round(params.sensitivity * 100)} %`;
  $('out-margin').textContent = `${params.margin} px`;
  $('out-area').textContent = params.minArea ? `${(params.minArea * 100).toLocaleString('es', { maximumSignificantDigits: 2 })} % de la foto` : 'nada';
}

const TOOL_NOTES: Record<Tool, string> = {
  wand: 'Pulsa sobre una zona para marcar todo lo parecido que la rodea.',
  brush: 'Pinta encima. Al acercar la foto, el trazo es más fino.',
  polygon: 'Pulsa para poner vértices; doble clic o Intro para cerrar.',
  pan: 'Arrastra para mover la foto y usa la rueda para acercarla.',
};

function setTool(tool: Tool): void {
  if (tool !== 'polygon') editor.cancelPolygon();
  editor.tool = tool;
  press('tool', tool);
  $('tool-note').textContent = TOOL_NOTES[tool];
  $('field-tolerance').hidden = tool !== 'wand';
  $('field-brush').hidden = tool !== 'brush';
  $('close-polygon').hidden = tool !== 'polygon';
  editor.setCursor();
  editor.draw();
}

function setMode(mode: string): void {
  editor.mode = mode === 'land' ? EDIT_LAND : EDIT_WATER;
  press('mode', mode);
  editor.draw();
}

function setView(view: View): void {
  editor.view = view;
  press('view', view);
  editor.draw();
}

function slider(id: string, value: number, set: (v: number) => void): void {
  const el = $<HTMLInputElement>(id);
  el.value = String(value);
  el.oninput = () => set(el.valueAsNumber);
}

slider('sensitivity', params.sensitivity * 100, (v) => { params.sensitivity = v / 100; paramsChanged(); });
slider('margin', params.margin, (v) => { params.margin = v; paramsChanged(); });
slider('area', Math.sqrt(params.minArea / 0.05) * 20, (v) => { params.minArea = areaFraction(v); paramsChanged(); });
const setTolerance = (v: number) => { editor.tolerance = v; $('out-tolerance').textContent = String(v); };
const setBrush = (v: number) => { editor.brush = v; $('out-brush').textContent = `${v} px`; editor.draw(); };
slider('tolerance', editor.tolerance, setTolerance);
slider('brush', editor.brush, setBrush);
setTolerance(editor.tolerance);
setBrush(editor.brush);

function nudge(sign: number): void {
  const id = editor.tool === 'brush' ? 'brush' : 'tolerance';
  const el = $<HTMLInputElement>(id);
  el.valueAsNumber += sign * (id === 'brush' ? 8 : 4);
  (id === 'brush' ? setBrush : setTolerance)(el.valueAsNumber);
}

onPress('quality', (q) => { quality = q as Quality; showQuality(); });
onPress('mode', setMode);
onPress('tool', (t) => setTool(t as Tool));
onPress('view', (v) => setView(v as View));
$('detect').onclick = () => {
  const usable = photos.filter((p) => p.status !== 'error');
  const pending = usable.filter((p) => p.status === 'new');
  enqueue(pending.length ? pending : usable);
};
$('detect-one').onclick = () => editor.photo && enqueue([editor.photo]);
$('cancel').onclick = () => {
  batch.total -= queue.length;
  stopQueue();
  $('progress-text').textContent = 'Terminando la foto en curso…';
  refreshButtons();
};
$('undo').onclick = () => editor.undo();
$('redo').onclick = () => editor.redo();
$('no-water').onclick = () => editor.fillEdits(EDIT_LAND);
$('clear-edits').onclick = () => editor.fillEdits(EDIT_NONE);
$('close-polygon').onclick = () => editor.closePolygon();
$('zoom-in').onclick = () => editor.zoomAt(1.4);
$('zoom-out').onclick = () => editor.zoomAt(1 / 1.4);
$('zoom-fit').onclick = () => editor.fit();
$('open-export').onclick = setupExport({ pool, photos: () => photos, params: () => params, done: () => (unsaved = false) });

// ------------------------------------------------------------------ entrada

for (const [button, input] of [['add-files', 'input-files'], ['add-folder', 'input-folder'], ['empty-files', 'input-files'], ['empty-folder', 'input-folder']]) {
  $(button).onclick = () => $<HTMLInputElement>(input).click();
}
for (const id of ['input-files', 'input-folder']) {
  const input = $<HTMLInputElement>(id);
  input.onchange = () => {
    if (input.files?.length) add(fromInput(input.files));
    input.value = '';
  };
}

const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes('Files');
window.addEventListener('dragover', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  $('drop').hidden = false;
});
window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) $('drop').hidden = true; });
window.addEventListener('drop', async (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  $('drop').hidden = true;
  add(await fromDrop(e.dataTransfer!));
});

window.addEventListener('keydown', (e) => {
  const target = e.target as HTMLElement;
  if (!photos.length || $<HTMLDialogElement>('export').open || target.matches('input[type="text"], select')) return;
  const key = e.key.toLowerCase();
  if (e.ctrlKey || e.metaKey) {
    if (key === 'z') { e.preventDefault(); e.shiftKey ? editor.redo() : editor.undo(); }
    if (key === 'y') { e.preventDefault(); editor.redo(); }
    return;
  }
  if (e.altKey) return;
  const onControl = target.matches('button, summary, input');
  switch (key) {
    case 'arrowleft': if (!target.matches('input')) { e.preventDefault(); step(-1); } break;
    case 'arrowright': if (!target.matches('input')) { e.preventDefault(); step(1); } break;
    case 'v': setTool('wand'); break;
    case 'b': setTool('brush'); break;
    case 'p': setTool('polygon'); break;
    case 'h': setTool('pan'); break;
    case 'x': setMode(editor.mode === EDIT_WATER ? 'land' : 'water'); break;
    case '[': nudge(-1); break;
    case ']': nudge(1); break;
    case 'q': editor.peek = true; editor.draw(); break;
    case 'delete': if (editor.photo && !target.matches('input')) remove(editor.photo); break;
    case 'escape': editor.cancelPolygon(); break;
    case 'enter': if (editor.drawingPolygon) { e.preventDefault(); editor.closePolygon(); } break;
    case ' ': if (!onControl) { e.preventDefault(); editor.setSpace(true); } break;
  }
});
window.addEventListener('keyup', (e) => {
  if (e.key.toLowerCase() === 'q') { editor.peek = false; editor.draw(); }
  if (e.key === ' ') editor.setSpace(false);
});
window.addEventListener('blur', () => { editor.peek = false; editor.setSpace(false); });
window.addEventListener('beforeunload', (e) => { if (unsaved) e.preventDefault(); });

/**
 * Sin WebGPU la detección va por CPU, y solo puede usar varios hilos si la
 * página está aislada. Se consigue con un service worker y una recarga.
 */
async function enableThreads(): Promise<void> {
  if (!import.meta.env.PROD || crossOriginIsolated || !navigator.serviceWorker || (await hasGpu())) return;
  await navigator.serviceWorker.register(new URL('sw.js', document.baseURI));
  await navigator.serviceWorker.ready;
  // Una sola recarga por sesión, y nunca si ya se han añadido fotos.
  if (photos.length || sessionStorage.getItem('recargada')) return;
  sessionStorage.setItem('recargada', '1');
  location.reload();
}
enableThreads().catch(() => {}); // sin hilos funciona igual, solo que más despacio

setTool('wand');
showParams();
showQuality();
refreshButtons();
editor.setParams(params);
