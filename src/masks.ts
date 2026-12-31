import type { MaskParams } from './core/mask';
import type { MediaPool } from './pool';
import { sourceOf, type Photo } from './state';

interface Item {
  prob: Blob | null;
  edits: Uint32Array | null;
  settings: string;
  png: Promise<Blob>;
}

/**
 * Máscaras PNG ya generadas. Se preparan según se analiza cada foto, y al
 * terminar un lote de cientos la descarga es inmediata. Si cambia un ajuste o
 * se retoca la foto, la guardada deja de valer y se genera otra al exportar.
 */
export class MaskFiles {
  private readonly items = new Map<number, Item>();

  constructor(private readonly pool: MediaPool) {}

  get(p: Photo, params: MaskParams, invert: boolean): Promise<Blob> {
    const settings = JSON.stringify([params, invert]);
    const ready = this.items.get(p.id);
    if (ready && ready.prob === p.prob && ready.edits === p.edits && ready.settings === settings) return ready.png;
    const png = this.pool.run({ kind: 'mask', file: p.file, source: sourceOf(p, params), invert }).then((r) => r.blob);
    this.items.set(p.id, { prob: p.prob, edits: p.edits, settings, png });
    png.catch(() => this.items.delete(p.id));
    return png;
  }

  drop(p: Photo): void {
    this.items.delete(p.id);
  }
}
