/** Nombres de archivo que espera cada programa. En todos ellos, negro = zona ignorada. */
export interface Preset {
  id: string;
  label: string;
  template: string;
  steps: string;
}

export const PRESETS: Preset[] = [
  {
    id: 'metashape',
    label: 'Agisoft Metashape',
    template: '{nombre}_mask.png',
    steps:
      'Con las fotos ya cargadas: Archivo › Importar › Importar máscaras, método «Desde archivo», plantilla {filename}_mask.png, y elige la carpeta de las máscaras. Al orientar las fotos, activa aplicar las máscaras a los puntos clave («Apply mask to: Key points»).',
  },
  {
    id: 'realityscan',
    label: 'RealityScan / RealityCapture',
    template: '{archivo}.mask.png',
    steps:
      'Guarda las máscaras en la misma carpeta que las fotos e importa todo a la vez: el programa asocia cada máscara a su foto por el nombre.',
  },
  {
    id: 'odm',
    label: 'WebODM / OpenDroneMap',
    template: '{nombre}_mask.png',
    steps: 'Sube las máscaras junto con las fotos al crear la tarea. No hace falta activar ninguna opción.',
  },
  {
    id: 'colmap',
    label: 'COLMAP',
    template: '{archivo}.png',
    steps:
      'Indica la carpeta de las máscaras en la extracción de puntos: --ImageReader.mask_path (en la interfaz, «mask_path»).',
  },
  {
    id: 'custom',
    label: 'Otro programa',
    template: '{nombre}_mask.png',
    steps: 'Escribe el nombre que espera tu programa: {nombre} es la foto sin extensión y {archivo}, con ella.',
  },
];

export function applyTemplate(template: string, fileName: string): string {
  const dot = fileName.lastIndexOf('.');
  const base = dot > 0 ? fileName.slice(0, dot) : fileName;
  return template.replaceAll('{nombre}', base).replaceAll('{archivo}', fileName);
}

export function templateError(template: string): string | null {
  if (!/\{(nombre|archivo)\}/.test(template)) return 'Incluye {nombre} o {archivo} para que cada máscara tenga un nombre distinto.';
  if (!/\.png$/i.test(template)) return 'El nombre debe terminar en .png.';
  if (/[\\/:*?"<>|]/.test(template)) return 'El nombre contiene caracteres no válidos.';
  return null;
}

/** ¿Es una máscara exportada antes, y no una foto? */
export function looksLikeMask(name: string): boolean {
  return /[._]mask\.\w+$/i.test(name) || /\.(jpe?g|png|tiff?|webp)\.png$/i.test(name);
}

/**
 * Carpeta de salida de cada foto: relativa a la carpeta común a todas y sin
 * choques. Los drones repiten nombres (DJI_0001) en cada carpeta de vuelo.
 */
export function outputDirs(photos: { dir: string; name: string }[]): string[] {
  const split = photos.map((p) => p.dir.split('/').filter(Boolean));
  let common = split.length ? split[0].length : 0;
  for (const parts of split) {
    let k = 0;
    while (k < common && k < parts.length && parts[k] === split[0][k]) k++;
    common = k;
  }
  const used = new Set<string>();
  return photos.map((p, i) => {
    const dir = split[i].slice(common).join('/');
    const stem = applyTemplate('{nombre}', p.name).toLowerCase();
    let candidate = dir;
    for (let n = 2; used.has(`${candidate}/${stem}`.toLowerCase()); n++) candidate = `${dir ? dir + '/' : ''}repetidas_${n}`;
    used.add(`${candidate}/${stem}`.toLowerCase());
    return candidate;
  });
}
