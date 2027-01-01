/**
 * Resultados ya calculados, guardados en el navegador. Si la página se cierra o
 * el sistema la descarga a mitad de un lote largo, basta con volver a elegir
 * las mismas fotos para seguir donde se quedó. Las fotos no se guardan.
 */
export interface Saved {
  prob: ArrayBuffer;
  w: number;
  h: number;
  fullW: number;
  fullH: number;
  doubt: number;
}

const DB = 'enmascarador';
const STORE = 'detecciones';
const KEEP_DAYS = 30;

const done = <T>(r: IDBRequest<T>) =>
  new Promise<T>((ok, ko) => {
    r.onsuccess = () => ok(r.result);
    r.onerror = () => ko(r.error);
  });

let opening: Promise<IDBDatabase> | null = null;

function open(): Promise<IDBDatabase> {
  opening ??= (async () => {
    const request = indexedDB.open(DB, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE).createIndex('at', 'at');
    const db = await done(request);
    // Lo antiguo se borra solo, para no ocupar espacio indefinidamente.
    const limit = IDBKeyRange.upperBound(Date.now() - KEEP_DAYS * 86_400_000);
    const old = db.transaction(STORE, 'readwrite').objectStore(STORE).index('at').openCursor(limit);
    old.onsuccess = () => { old.result?.delete(); old.result?.continue(); };
    return db;
  })();
  return opening;
}

/**
 * Identifica una foto por su contenido: iPadOS cambia la fecha del archivo cada
 * vez que se elige, y los drones repiten nombres en cada vuelo.
 */
export async function photoKey(file: File, variant: string): Promise<string> {
  const EDGE = 128 * 1024;
  const sample = new Blob([file.slice(0, EDGE), file.slice(Math.max(EDGE, file.size - EDGE))]);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', await sample.arrayBuffer()));
  return `${variant}/${file.size}/${Array.from(hash.slice(0, 12), (b) => b.toString(16).padStart(2, '0')).join('')}`;
}

/** Sin almacenamiento (navegación privada, disco lleno) la app funciona igual, solo que no recuerda nada. */
export async function recall(key: string): Promise<Saved | null> {
  try {
    return (await done((await open()).transaction(STORE).objectStore(STORE).get(key))) ?? null;
  } catch {
    return null;
  }
}

export async function remember(key: string, value: Saved): Promise<void> {
  try {
    await done((await open()).transaction(STORE, 'readwrite').objectStore(STORE).put({ ...value, at: Date.now() }, key));
  } catch { /* no es imprescindible */ }
}
