import { EDIT_LAND, EDIT_NONE, EDIT_WATER, workSize, type MaskParams } from './core/mask';
import { DetectError, Detector } from './detector';
import { MaskFiles } from './masks';
import { MediaPool } from './pool';
import { DEFAULT_PARAMS, hasMask, sourceOf, type Photo } from './state';
import { $, onPress, plural, press, toast } from './ui/dom';
import { Editor, type Tool, type View } from './ui/editor';
import { setupExport } from './ui/export';
import { fromDrop, fromInput, sortIncoming, type Incoming } from './ui/files';
import { formatPercent, PhotoList } from './ui/list';
import { canKeepAwake, keepAwake } from './wake';

/**
 * Lado mayor con el que el modelo ve la foto: a más detalle, más teselas que
 * analizar (13 y 7 en una foto 4:3). Por encima de 1848 ya casi no mejora.
 */
const DETAIL = { maximo: 1848, rapido: 1260 };

const photos: Photo[] = [];
const params: MaskParams = { ...DEFAULT_PARAMS };
const pool = new MediaPool();
const files = new MaskFiles(pool);
let detail: keyof typeof DETAIL = 'maximo';
let nextId = 1;
let unsaved = false;
/** Fotos a las que se aplicará el botón de detectar. */
let pending: Photo[] = [];

const TITLE = document.title;
/** Fracción de la foto sin una respuesta clara a partir de la cual se avisa. */
const MAX_DOUBT = 0.015;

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
  const added: Photo[] = [];
  for (const { file, dir } of fresh) {
    const p: Photo = {
      id: nextId++, file, name: file.name, dir, status: 'new', error: null,
      fullW: 0, fullH: 0, w: 0, h: 0, prob: null, side: 0, doubtful: false, edits: null, coverage: null, thumb: null,
    };
    added.push(p);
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
  enqueue(added);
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
  files.drop(p);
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

/** Genera ya el archivo de la máscara, para que la descarga final sea inmediata. */
function prepareFile(p: Photo): void {
  files.get(p, params, exporter.inverted()).catch(() => {}); // si falla, se verá al exportar
}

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

const queue: Photo[] = [];
let running: Photo | null = null;
const batch = { done: 0, failed: 0, /** Segundos por foto, media móvil. */ pace: 0, timed: 0 };

const detector = new Detector({
  download(loaded, total) {
    if (total && loaded >= total) return progress(0, 'Preparando el detector…');
    const mb = (n: number) => Math.round(n / 1e6);
    progress(total ? loaded / total : 0, `Descargando el modelo: ${mb(loaded)}${total ? ` de ${mb(total)}` : ''} MB`);
  },
  ready() {
    showDetail();
    showBatch(0);
  },
  tile: showBatch,
});

function enqueue(targets: Photo[]): void {
  $('detect-error').hidden = true;
  for (const p of targets) {
    p.status = 'queued';
    p.error = null;
    queue.push(p);
    list.update(p);
  }
  if (!running && queue.length) void work();
  refreshButtons();
}

/** Analiza la cola foto a foto. Se le pueden añadir fotos mientras trabaja. */
async function work(): Promise<void> {
  Object.assign(batch, { done: 0, failed: 0, pace: 0, timed: 0 });
  keepAwake(true);
  progress(0, 'Preparando el detector…');
  for (let p = queue.shift(); p; p = queue.shift()) {
    // Mientras esperaba se ha quitado de la lista, o no se ha podido abrir.
    if (!photos.includes(p) || p.status !== 'queued') continue;
    running = p;
    p.status = 'running';
    list.update(p);
    refreshButtons();
    showBatch(0);
    const side = DETAIL[detail];
    const start = performance.now();
    try {
      const { saved, doubt, prob, w, h, fullW, fullH } = await detector.run(p.file, side);
      Object.assign(p, { prob, w, h, fullW, fullH, side, status: 'done', doubtful: doubt > MAX_DOUBT, coverage: null });
      batch.done++;
      unsaved = true;
      if (!saved) {
        const seconds = (performance.now() - start) / 1000;
        // La primera incluye la preparación del modelo: se olvida en cuanto hay otra.
        batch.pace = ++batch.timed > 2 ? batch.pace * 0.8 + seconds * 0.2 : seconds;
      }
      if (photos.includes(p)) {
        if (editor.photo === p) void editor.reloadDetection();
        refreshPreview(p);
        prepareFile(p);
      }
    } catch (e) {
      const { message, fatal } = e as DetectError;
      if (fatal) {
        p.status = p.prob ? 'done' : 'new';
        stopQueue();
        $('detect-error').hidden = false;
        $('detect-error').textContent = `No se ha podido iniciar la detección. ${message} Comprueba la conexión y vuelve a intentarlo.`;
      } else {
        batch.failed++;
        p.status = 'error';
        p.error = message;
      }
    }
    list.update(p);
  }
  running = null;
  keepAwake(false);
  document.title = TITLE;
  $('progress').hidden = true;
  refreshButtons();
  const failed = photos.filter((p) => p.status === 'error').length;
  if (batch.done > 1) toast(`${plural(batch.done, 'foto analizada', 'fotos analizadas')}${failed ? `, ${failed} con error` : ''}.`);
}

function stopQueue(): void {
  for (const p of queue.splice(0)) {
    if (p.status !== 'queued') continue;
    p.status = p.prob ? 'done' : 'new';
    list.update(p);
  }
}

/** Avance del lote; `part` es la fracción ya analizada de la foto en curso. */
function showBatch(part: number): void {
  if (!running) return;
  const finished = batch.done + batch.failed;
  const total = finished + 1 + queue.length;
  let text = total > 1 ? `Foto ${finished + 1} de ${total}` : 'Analizando la foto';
  const seconds = batch.pace * (total - finished - part);
  if (finished && seconds > 5) text += ` · ${duration(seconds)}`;
  progress((finished + part) / total, text);
  document.title = `${finished}/${total} · ${TITLE}`;
}

function duration(seconds: number): string {
  if (seconds < 90) return `quedan ${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  return minutes < 90 ? `quedan ${minutes} min` : `quedan ${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

function progress(value: number, text: string): void {
  $('progress').hidden = false;
  $<HTMLProgressElement>('progress-bar').value = value;
  $('progress-text').textContent = text;
}

// ---------------------------------------------------------------- controles

function refreshButtons(): void {
  const isNew = photos.filter((p) => p.status === 'new');
  const failed = photos.filter((p) => p.status === 'error');
  const other = photos.filter((p) => p.status === 'done' && p.side !== DETAIL[detail]);
  const ready = photos.filter(hasMask);
  const doubtful = ready.filter((p) => p.doubtful && !p.edits);

  pending = isNew.length ? isNew : other.length ? other : failed;
  const detect = $<HTMLButtonElement>('detect');
  detect.hidden = !!running || !pending.length;
  detect.classList.toggle('primary', pending === isNew);
  detect.textContent =
    pending === isNew ? `Detectar agua en ${plural(isNew.length, 'foto', 'fotos')}`
    : pending === other ? `Repetir con ${detail === 'maximo' ? 'el máximo detalle' : 'el modo rápido'}`
    : `Reintentar ${plural(failed.length, 'foto con error', 'fotos con error')}`;

  $('finish').hidden = !!running || !ready.length || isNew.length > 0;
  $('finish').textContent = `Descargar ${plural(ready.length, 'máscara', 'máscaras')}…`;
  $('job-note').textContent = running
    ? `Puedes dejarlo trabajando: no hace falta hacer nada más. ${canKeepAwake() ? 'La pantalla no se apagará, pero m' : 'Evita que se apague la pantalla y m'}antén esta página a la vista, porque al cambiar de aplicación se pausa.`
    : doubtful.length ? `${plural(doubtful.length, 'foto tiene zonas dudosas', 'fotos tienen zonas dudosas')}. Están señaladas en la lista por si quieres mirarlas.`
    : '';

  const p = editor.photo;
  const openable = !!p && p.fullW > 0;
  $<HTMLButtonElement>('no-water').disabled = !openable;
  $<HTMLButtonElement>('clear-edits').disabled = !p?.edits;
  $<HTMLButtonElement>('open-export').disabled = !ready.length;
}

function showDetail(): void {
  press('detail', detail);
  $('detail-note').textContent =
    detector.backend === 'wasm'
      ? 'El cálculo va por el procesador, sin la gráfica, y tardará bastante más. Con el modo rápido se reduce casi a la mitad.'
      : detail === 'maximo'
        ? 'Recomendado. Distingue pasos estrechos entre casas y orillas complicadas.'
        : 'Tarda casi la mitad y pierde algo de precisión en los detalles más finos.';
}

const areaFraction = (step: number) => (step / 20) ** 3 * 0.05;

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
slider('area', Math.cbrt(params.minArea / 0.05) * 20, (v) => { params.minArea = areaFraction(v); paramsChanged(); });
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

onPress('detail', (d) => { detail = d as typeof detail; showDetail(); refreshButtons(); });
onPress('mode', setMode);
onPress('tool', (t) => setTool(t as Tool));
onPress('view', (v) => setView(v as View));
$('detect').onclick = () => enqueue(pending);
$('cancel').onclick = () => {
  stopQueue();
  showBatch(0);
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

const exporter = setupExport({ pool, files, photos: () => photos, params: () => params, done: () => (unsaved = false) });
$('open-export').onclick = $('finish').onclick = exporter.open;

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
 * Cuando la detección va por el procesador, solo puede usar varios hilos si la
 * página está aislada. Se consigue con un service worker y una recarga. Se hace
 * siempre, porque hasta que se prueba no se sabe si la gráfica va a servir.
 */
async function enableThreads(): Promise<void> {
  if (!import.meta.env.PROD || crossOriginIsolated || !navigator.serviceWorker) return;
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
showDetail();
refreshButtons();
editor.setParams(params);
