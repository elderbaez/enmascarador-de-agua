import type { Photo } from '../state';

interface Item {
  li: HTMLLIElement;
  open: HTMLButtonElement;
  canvas: HTMLCanvasElement;
  status: HTMLElement;
  mask: Uint8Array | null;
}

/** Tira de miniaturas, con el agua marcada para poder revisar el lote de un vistazo. */
export class PhotoList {
  private items = new Map<number, Item>();

  constructor(
    private readonly root: HTMLElement,
    private readonly onOpen: (p: Photo) => void,
    private readonly onRemove: (p: Photo) => void,
  ) {}

  add(p: Photo): void {
    const li = document.createElement('li');
    li.className = 'photo';
    const open = document.createElement('button');
    open.className = 'open';
    open.title = p.dir ? `${p.dir}/${p.name}` : p.name;
    const canvas = document.createElement('canvas');
    canvas.width = 160;
    canvas.height = 120;
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = p.name;
    const status = document.createElement('span');
    status.className = 'status';
    open.append(canvas, name, status);
    open.onclick = () => this.onOpen(p);
    const remove = document.createElement('button');
    remove.className = 'remove';
    remove.textContent = '×';
    remove.setAttribute('aria-label', `Quitar ${p.name}`);
    remove.onclick = () => this.onRemove(p);
    li.append(open, remove);
    this.root.append(li);
    this.items.set(p.id, { li, open, canvas, status, mask: null });
    this.update(p);
  }

  remove(p: Photo): void {
    this.items.get(p.id)?.li.remove();
    this.items.delete(p.id);
  }

  select(p: Photo | null): void {
    for (const [id, item] of this.items) item.open.setAttribute('aria-current', String(id === p?.id));
    if (p) this.items.get(p.id)?.li.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  update(p: Photo): void {
    const item = this.items.get(p.id);
    if (!item) return;
    item.li.dataset.status = p.status;
    item.li.toggleAttribute('data-doubtful', isDoubtful(p));
    item.status.textContent = statusText(p);
    if (p.error) item.status.title = p.error;
  }

  /** Tamaño de la miniatura, que es también el de la máscara que se le superpone. */
  setThumb(p: Photo): void {
    const item = this.items.get(p.id);
    if (!item || !p.thumb) return;
    item.canvas.width = p.thumb.width;
    item.canvas.height = p.thumb.height;
    this.paint(p, item);
  }

  setMask(p: Photo, mask: Uint8Array | null): void {
    const item = this.items.get(p.id);
    if (!item) return;
    item.mask = mask;
    this.paint(p, item);
  }

  private paint(p: Photo, item: Item): void {
    if (!p.thumb) return;
    const { width, height } = item.canvas;
    const ctx = item.canvas.getContext('2d')!;
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(p.thumb, 0, 0);
    if (!item.mask || item.mask.length !== width * height) return;
    const image = ctx.getImageData(0, 0, width, height);
    const px = image.data;
    for (let i = 0; i < item.mask.length; i++) {
      if (!item.mask[i]) continue;
      px[i * 4] = (px[i * 4] + 255) >> 1;
      px[i * 4 + 1] = (px[i * 4 + 1] + 45) >> 1;
      px[i * 4 + 2] = (px[i * 4 + 2] + 135) >> 1;
    }
    ctx.putImageData(image, 0, 0);
  }
}

const isDoubtful = (p: Photo): boolean => p.status === 'done' && p.doubtful && !p.edits;

function statusText(p: Photo): string {
  if (p.status === 'error') return 'No se pudo procesar';
  if (p.status === 'running') return 'Analizando…';
  if (p.status === 'queued') return 'En cola';
  const edited = p.edits ? ' · retocada' : isDoubtful(p) ? ' · dudosa' : '';
  if (p.prob || p.edits) {
    if (p.coverage === null) return 'Analizada';
    return (p.coverage < 0.0005 ? 'Sin agua' : `${formatPercent(p.coverage)} agua`) + edited;
  }
  return 'Sin analizar';
}

export function formatPercent(f: number): string {
  const v = f * 100;
  return `${v.toLocaleString('es', { maximumFractionDigits: v < 10 ? 1 : 0 })} %`;
}

