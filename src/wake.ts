/**
 * Mantiene la pantalla encendida mientras se analiza un lote: si se apaga, el
 * navegador pausa la página. El bloqueo se pierde al cambiar de pestaña o de
 * aplicación, así que se vuelve a pedir al regresar.
 */
let wanted = false;
let lock: WakeLockSentinel | null = null;

async function request(): Promise<void> {
  if (!wanted || document.visibilityState !== 'visible' || (lock && !lock.released)) return;
  try {
    lock = await navigator.wakeLock.request('screen');
    if (!wanted) await lock.release();
  } catch { /* sin permiso o con poca batería: se sigue sin bloqueo */ }
}

export const canKeepAwake = (): boolean => 'wakeLock' in navigator;

export function keepAwake(on: boolean): void {
  wanted = on;
  if (on) void request();
  else void lock?.release().catch(() => {});
}

document.addEventListener('visibilitychange', () => void request());
