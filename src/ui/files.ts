import { looksLikeMask } from '../core/names';

export interface Incoming {
  file: File;
  dir: string;
}

const PHOTO = /\.(jpe?g|png|webp|avif|heic|heif)$/i;
/** Formatos habituales en fotogrametría que ningún navegador sabe abrir. */
const UNSUPPORTED = /\.(tiff?|dng|cr2|cr3|nef|arw|raf|rw2|orf)$/i;

export function sortIncoming(items: Incoming[]): { photos: Incoming[]; masks: number; unsupported: number } {
  const photos: Incoming[] = [];
  let masks = 0;
  let unsupported = 0;
  for (const it of items) {
    if (it.file.name.startsWith('.')) continue;
    if (UNSUPPORTED.test(it.file.name)) unsupported++;
    else if (!PHOTO.test(it.file.name)) continue;
    else if (looksLikeMask(it.file.name)) masks++;
    else photos.push(it);
  }
  const key = (i: Incoming) => `${i.dir}/${i.file.name}`;
  photos.sort((a, b) => key(a).localeCompare(key(b), 'es', { numeric: true }));
  return { photos, masks, unsupported };
}

export function fromInput(files: FileList): Incoming[] {
  return [...files].map((file) => ({ file, dir: file.webkitRelativePath.split('/').slice(0, -1).join('/') }));
}

/** Archivos soltados, entrando en las carpetas. */
export async function fromDrop(data: DataTransfer): Promise<Incoming[]> {
  // Las entradas dejan de ser accesibles en cuanto termina el evento: se leen ya todas.
  const entries = [...data.items].map((i) => i.webkitGetAsEntry()).filter((e): e is FileSystemEntry => e !== null);
  if (!entries.length) return [...data.files].map((file) => ({ file, dir: '' }));
  const out: Incoming[] = [];
  const walk = async (entry: FileSystemEntry, dir: string): Promise<void> => {
    if (entry.isFile) {
      const file = await new Promise<File>((ok, ko) => (entry as FileSystemFileEntry).file(ok, ko));
      out.push({ file, dir });
      return;
    }
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    const path = dir ? `${dir}/${entry.name}` : entry.name;
    for (;;) {
      // readEntries devuelve los resultados por tandas de 100
      const batch = await new Promise<FileSystemEntry[]>((ok, ko) => reader.readEntries(ok, ko));
      if (!batch.length) break;
      for (const e of batch) await walk(e, path);
    }
  };
  for (const e of entries) await walk(e, '');
  return out;
}
