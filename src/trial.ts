/**
 * Un fallo grave de la gráfica puede cerrar la página entera sin dar ningún
 * aviso (pasa en iPad si falta memoria). Por eso se deja una marca mientras se
 * prueba por primera vez: si al volver a abrir sigue ahí, durante unos días se
 * calcula con el procesador, que es más lento pero seguro.
 */
const KEY = 'grafica';
const TESTING = 'probando';
const WAIT = 7 * 86_400_000;

function mark(value: string | null): void {
  try {
    if (value === null) localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, value);
  } catch { /* sin almacenamiento no hay marca, y ya está */ }
}

export class GpuTrial {
  /** La página se cerró sola la última vez que se probó. */
  readonly avoid: boolean;
  private testing = false;

  constructor() {
    let last: string | null = null;
    try { last = localStorage.getItem(KEY); } catch { /* ídem */ }
    if (last === TESTING) mark(String(Date.now()));
    this.avoid = last === TESTING || Date.now() - Number(last) < WAIT;
    // En segundo plano, o al salir, el sistema puede cerrar la página sin que la gráfica tenga la culpa.
    addEventListener('pagehide', () => this.testing && mark(null));
    document.addEventListener('visibilitychange', () => this.testing && mark(document.hidden ? null : TESTING));
  }

  start(): void {
    this.testing = true;
    mark(TESTING);
  }

  /** Ha funcionado, o no se está usando. */
  end(): void {
    if (this.testing) mark(null);
    this.testing = false;
  }
}
