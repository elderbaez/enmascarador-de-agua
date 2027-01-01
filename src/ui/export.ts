import { makeZip } from 'client-zip';
import type { MaskParams } from '../core/mask';
import { applyTemplate, outputDirs, PRESETS, templateError } from '../core/names';
import type { MaskFiles } from '../masks';
import type { MediaPool } from '../pool';
import { hasMask, sourceOf, type Photo } from '../state';
import { $, plural, toast } from './dom';

type DirectoryPicker = (o: { mode: 'readwrite'; id: string }) => Promise<FileSystemDirectoryHandle>;
const picker = () => (window as unknown as { showDirectoryPicker?: DirectoryPicker }).showDirectoryPicker;

/** Fotos en curso a la vez: suficiente para ocupar los workers sin llenar la memoria. */
const PARALLEL = 4;
const PAINTED_DIR = 'fotos_sin_agua';

interface Deps {
  pool: MediaPool;
  files: MaskFiles;
  photos: () => Photo[];
  params: () => MaskParams;
  done: () => void;
}

interface Exporter {
  open(): void;
  /** El programa elegido espera el agua en blanco. */
  inverted(): boolean;
}

export function setupExport({ pool, files: masks, photos, params, done }: Deps): Exporter {
  const dialog = $<HTMLDialogElement>('export');
  const preset = $<HTMLSelectElement>('preset');
  const template = $<HTMLInputElement>('template');
  const invert = $<HTMLInputElement>('invert');
  let running: { cancelled: boolean } | null = null;

  for (const p of PRESETS) preset.add(new Option(p.label, p.id));
  try {
    const saved = localStorage.getItem('programa');
    if (saved && PRESETS.some((p) => p.id === saved)) preset.value = saved;
  } catch { /* sin almacenamiento: se usa el primero */ }

  const current = () => PRESETS.find((p) => p.id === preset.value)!;
  const painted = () => dialog.querySelector<HTMLInputElement>('input[name="what"]:checked')!.value === 'painted';
  const inverted = () => preset.value === 'custom' && invert.checked;
  const currentTemplate = () => (preset.value === 'custom' ? template.value.trim() : current().template);

  function problem(): string | null {
    if (painted()) return null;
    const bad = templateError(currentTemplate());
    if (bad) return bad;
    const names = new Set(photos().map((p) => p.name.toLowerCase()));
    const clash = photos().find((p) => names.has(applyTemplate(currentTemplate(), p.name).toLowerCase()));
    return clash ? `Con ese nombre, la máscara de ${clash.name} se confundiría con una foto original.` : null;
  }

  function refresh(): void {
    const all = photos();
    const ready = all.filter(hasMask);
    const missing = all.length - ready.length;
    $('mask-options').hidden = painted();
    $('custom').hidden = preset.value !== 'custom';
    const sample = ready[0]?.name ?? 'DJI_0001.JPG';
    $('sample-from').textContent = sample;
    $('sample-to').textContent = applyTemplate(currentTemplate(), sample);
    $('steps').textContent = current().steps;
    const warning = $('export-warning');
    warning.hidden = missing === 0;
    warning.textContent = `${plural(missing, 'foto no tiene máscara y no se exportará', 'fotos no tienen máscara y no se exportarán')}.`;
    const error = problem();
    $('export-error').hidden = !error;
    $('export-error').textContent = error ?? '';
    $('export-title').textContent = `Exportar ${plural(ready.length, 'foto', 'fotos')}`;
    const off = !!running || !!error || !ready.length;
    $<HTMLButtonElement>('export-zip').disabled = off;
    $<HTMLButtonElement>('export-folder').disabled = off;
    $('export-folder').hidden = !picker();
    $('export-close').textContent = running ? 'Cancelar' : 'Cerrar';
  }

  /** Genera los archivos en orden, con varios en marcha a la vez. */
  async function* files(job: { cancelled: boolean }) {
    const ready = photos().filter(hasMask);
    const dirs = outputDirs(ready);
    const isPainted = painted();
    const tpl = currentTemplate();
    const white = inverted();
    const settings = { ...params() };
    const pending: Promise<Blob>[] = [];
    let started = 0;
    const start = () => {
      const p = ready[started++];
      const task = isPainted
        ? pool.run({ kind: 'painted', file: p.file, source: sourceOf(p, settings) }).then((r) => r.blob)
        : masks.get(p, settings, white);
      const named = task.catch((e: Error) => { throw new Error(`${p.name}: ${e.message}`); });
      named.catch(() => {}); // el error se recoge al llegarle el turno
      pending.push(named);
    };
    while (started < Math.min(PARALLEL, ready.length)) start();
    for (let i = 0; i < ready.length; i++) {
      const blob = await pending.shift()!;
      if (job.cancelled) return;
      if (started < ready.length) start();
      const file = isPainted ? ready[i].name : applyTemplate(tpl, ready[i].name);
      const path = [isPainted ? PAINTED_DIR : '', dirs[i], file].filter(Boolean).join('/');
      yield { path, blob };
      $<HTMLProgressElement>('export-bar').value = (i + 1) / ready.length;
      $('export-text').textContent = `${i + 1} de ${ready.length}`;
    }
  }

  /** `save` devuelve el aviso final, o nada si aún falta que el usuario guarde el archivo. */
  async function run(save: (job: { cancelled: boolean }) => Promise<string | null>): Promise<void> {
    const job = (running = { cancelled: false });
    forgetZip();
    refresh();
    $('export-progress').hidden = false;
    $<HTMLProgressElement>('export-bar').value = 0;
    $('export-text').textContent = 'Preparando…';
    try {
      const message = await save(job);
      if (!job.cancelled && message) {
        done();
        dialog.close();
        toast(message);
      }
    } catch (e) {
      running = null;
      refresh();
      $('export-error').hidden = false;
      $('export-error').textContent = `La exportación se ha detenido. ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      running = null;
      $('export-progress').hidden = true;
      if (!$('export-error').textContent) refresh();
      else $('export-close').textContent = 'Cerrar';
    }
  }

  const link = $<HTMLAnchorElement>('export-link');
  function forgetZip(): void {
    if (link.href) URL.revokeObjectURL(link.href);
    link.removeAttribute('href');
    $('export-ready').hidden = true;
  }

  $('export-zip').onclick = () => {
    const tapped = performance.now();
    return run(async (job) => {
      let count = 0;
      let failure: unknown;
      async function* entries() {
        try {
          for await (const f of files(job)) {
            count++;
            yield { name: f.path, input: f.blob, lastModified: new Date() };
          }
        } catch (e) {
          failure = e;
          throw e;
        }
      }
      // Si falla una foto, el navegador da un «Failed to fetch» genérico: se recupera la causa.
      const blob = await new Response(makeZip(entries())).blob().catch((e) => { throw failure ?? e; });
      if (job.cancelled) return null;
      link.href = URL.createObjectURL(blob);
      link.download = painted() ? `${PAINTED_DIR}.zip` : 'mascaras_agua.zip';
      // Pasados unos segundos desde la pulsación, el navegador puede bloquear la descarga sin avisar.
      const allowed = navigator.userActivation?.isActive ?? performance.now() - tapped < 1000;
      if (!allowed) {
        $('export-size').textContent = `${plural(count, 'archivo', 'archivos')}, ${(blob.size / 1e6).toLocaleString('es', { maximumFractionDigits: 1 })} MB`;
        $('export-ready').hidden = false;
        return null;
      }
      link.click();
      return `ZIP descargado con ${plural(count, 'archivo', 'archivos')}.`;
    });
  };
  link.onclick = () => {
    done();
    // Se cierra después de que el navegador haya recogido el archivo, salvo que ya se esté exportando otra cosa.
    const saved = link.href;
    if (!$('export-ready').hidden) setTimeout(() => { if (link.href === saved) dialog.close(); }, 500);
  };

  $('export-folder').onclick = async () => {
    let root: FileSystemDirectoryHandle;
    try {
      root = await picker()!({ mode: 'readwrite', id: 'mascaras' });
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return; // ha cerrado el selector
      $('export-error').hidden = false;
      $('export-error').textContent = 'El navegador no permite guardar en esa carpeta. Prueba con otra o descarga el ZIP.';
      return;
    }
    await run(async (job) => {
      let count = 0;
      for await (const f of files(job)) {
        const parts = f.path.split('/');
        const name = parts.pop()!;
        let dir = root;
        for (const part of parts) dir = await dir.getDirectoryHandle(part, { create: true });
        const out = await (await dir.getFileHandle(name, { create: true })).createWritable();
        await out.write(f.blob);
        await out.close();
        count++;
      }
      return `${plural(count, 'archivo guardado', 'archivos guardados')} en «${root.name}».`;
    });
  };

  dialog.addEventListener('close', () => { if (running) running.cancelled = true; });
  dialog.addEventListener('input', () => { if (!running) forgetZip(); refresh(); });
  preset.addEventListener('change', () => {
    if (preset.value === 'custom' && !template.value) template.value = current().template;
    try { localStorage.setItem('programa', preset.value); } catch { /* no es imprescindible */ }
    refresh();
  });
  // Intro en un campo de texto no debe cerrar el diálogo.
  dialog.querySelector('form')!.addEventListener('submit', (e) => {
    if ((e as SubmitEvent).submitter?.id !== 'export-close') e.preventDefault();
  });

  return {
    inverted,
    open() {
      if (preset.value === 'custom' && !template.value) template.value = current().template;
      forgetZip();
      refresh();
      dialog.showModal();
    },
  };
}
