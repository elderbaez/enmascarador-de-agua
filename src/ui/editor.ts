import {
  baseMask, composeMask, coverage, decodeRuns, EDIT_LAND, EDIT_NONE, EDIT_WATER, encodeRuns, workSize,
  type MaskParams,
} from '../core/mask';
import { inflate } from '../core/pixels';
import { wandFeatures, wandSelect, type WandFeatures } from '../core/wand';
import { DEFAULT_PARAMS, type Photo } from '../state';

export type Tool = 'wand' | 'brush' | 'polygon' | 'pan';
export type View = 'overlay' | 'mask' | 'photo';
type EditValue = typeof EDIT_WATER | typeof EDIT_LAND;
interface Point { x: number; y: number }

/** Color del agua marcada: magenta, que casi no aparece en paisajes. ABGR para ImageData. */
const TINT = [255, 45, 135] as const;
const TINT_ABGR = (0xff << 24) | (TINT[2] << 16) | (TINT[1] << 8) | TINT[0];
const MAX_UNDO = 60;
const MAX_DISPLAY = 8192;

export interface EditorEvents {
  /** Los retoques de la foto abierta han cambiado. */
  edited(photo: Photo): void;
  /** La máscara visible se ha recalculado. */
  updated(photo: Photo, coverage: number): void;
  /** Han cambiado las posibilidades de deshacer/rehacer. */
  history(canUndo: boolean, canRedo: boolean): void;
  busy(on: boolean): void;
  failed(photo: Photo, message: string): void;
}

export class Editor {
  tool: Tool = 'wand';
  mode: EditValue = EDIT_WATER;
  view: View = 'overlay';
  /** Diámetro del pincel en píxeles de pantalla: al acercarse, pinta más fino. */
  brush = 40;
  tolerance = 38;
  peek = false;

  photo: Photo | null = null;
  private params: MaskParams = { ...DEFAULT_PARAMS };
  private bitmap: ImageBitmap | null = null;
  private prob: Uint8Array | null = null;
  private edits: Uint8Array = new Uint8Array(0);
  private base: Uint8Array | null = null;
  private features: WandFeatures | null = null;
  private undoStack: Uint32Array[] = [];
  private redoStack: Uint32Array[] = [];
  private token = 0;

  private readonly ctx: CanvasRenderingContext2D;
  private readonly overlay = document.createElement('canvas');
  private readonly octx: CanvasRenderingContext2D;
  private scale = 1;
  private tx = 0;
  private ty = 0;
  private fitted = true;
  private frame = 0;
  private maskFrame = 0;

  private pointers = new Map<number, Point>();
  private gesture: 'none' | 'pan' | 'pinch' | 'paint' = 'none';
  private last: Point = { x: 0, y: 0 };
  private hover: Point | null = null;
  private polygon: Point[] = [];
  private spaceDown = false;

  constructor(private readonly canvas: HTMLCanvasElement, private readonly on: EditorEvents) {
    this.ctx = canvas.getContext('2d')!;
    this.octx = this.overlay.getContext('2d')!;
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener('pointerdown', (e) => this.down(e));
    canvas.addEventListener('pointermove', (e) => this.move(e));
    canvas.addEventListener('pointerup', (e) => this.up(e));
    canvas.addEventListener('pointercancel', (e) => this.up(e));
    canvas.addEventListener('pointerleave', () => { this.hover = null; this.draw(); });
    canvas.addEventListener('dblclick', () => this.closePolygon());
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.zoomAt(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), this.local(e));
    }, { passive: false });
  }

  // ---------------------------------------------------------------- foto

  async open(photo: Photo | null): Promise<void> {
    const token = ++this.token;
    this.photo = photo;
    this.bitmap?.close();
    this.bitmap = null;
    this.prob = this.base = this.features = null;
    this.edits = new Uint8Array(0);
    this.undoStack = [];
    this.redoStack = [];
    this.polygon = [];
    this.gesture = 'none';
    this.emitHistory();
    this.draw();
    if (!photo) return;
    this.on.busy(true);
    try {
      let bitmap = await createImageBitmap(photo.file);
      const fullW = bitmap.width, fullH = bitmap.height;
      const k = MAX_DISPLAY / Math.max(fullW, fullH);
      if (k < 1) {
        const reduced = await createImageBitmap(bitmap, { resizeWidth: Math.round(fullW * k), resizeHeight: Math.round(fullH * k) });
        bitmap.close();
        bitmap = reduced;
      }
      if (token !== this.token) return bitmap.close();
      Object.assign(photo, { fullW, fullH }, workSize(fullW, fullH));
      this.bitmap = bitmap;
      this.overlay.width = photo.w;
      this.overlay.height = photo.h;
      this.edits = photo.edits ? decodeRuns(photo.edits, photo.w * photo.h) : new Uint8Array(photo.w * photo.h);
      this.fit();
      await this.reloadDetection();
    } catch {
      if (token === this.token) this.on.failed(photo, 'El navegador no puede abrir este archivo.');
    } finally {
      if (token === this.token) this.on.busy(false);
    }
  }

  /** Vuelve a leer la detección de la foto abierta (acaba de analizarse). */
  async reloadDetection(): Promise<void> {
    const token = this.token;
    const photo = this.photo;
    if (!photo || !this.bitmap) return;
    const prob = photo.prob ? await inflate(photo.prob) : null;
    if (token !== this.token) return;
    this.prob = prob;
    this.base = null;
    this.recompute();
  }

  setParams(params: MaskParams): void {
    if (params.sensitivity !== this.params.sensitivity || params.minArea !== this.params.minArea) this.base = null;
    this.params = { ...params };
    if (!this.maskFrame) {
      this.maskFrame = requestAnimationFrame(() => {
        this.maskFrame = 0;
        this.recompute();
      });
    }
  }

  private recompute(): void {
    const p = this.photo;
    if (!p || !this.bitmap) return;
    this.base ??= baseMask(this.prob, p.w, p.h, this.params);
    const mask = composeMask(this.base, this.edits, p.w, p.h, (this.params.margin * p.w) / p.fullW);
    const image = this.octx.createImageData(p.w, p.h);
    const px = new Uint32Array(image.data.buffer);
    for (let i = 0; i < px.length; i++) if (mask[i]) px[i] = TINT_ABGR;
    this.octx.putImageData(image, 0, 0);
    this.on.updated(p, coverage(mask));
    this.draw();
  }

  // ------------------------------------------------------------- retoques

  private snapshot(): void {
    this.undoStack.push(encodeRuns(this.edits));
    if (this.undoStack.length > MAX_UNDO) this.undoStack.shift();
    this.redoStack = [];
  }

  private commit(): void {
    const p = this.photo!;
    p.edits = this.edits.some((v) => v !== EDIT_NONE) ? encodeRuns(this.edits) : null;
    this.recompute();
    this.emitHistory();
    this.on.edited(p);
  }

  private emitHistory(): void {
    this.on.history(this.undoStack.length > 0, this.redoStack.length > 0);
  }

  private step(from: Uint32Array[], to: Uint32Array[]): void {
    const state = from.pop();
    if (!state || this.gesture === 'paint') return;
    to.push(encodeRuns(this.edits));
    this.edits = decodeRuns(state, this.edits.length);
    this.commit();
  }

  undo(): void {
    if (this.polygon.length) {
      this.polygon.pop();
      this.draw();
    } else this.step(this.undoStack, this.redoStack);
  }

  redo(): void {
    this.step(this.redoStack, this.undoStack);
  }

  /** Rellena toda la capa de retoques: EDIT_NONE los borra, EDIT_LAND deja la foto sin agua. */
  fillEdits(value: number): void {
    if (!this.bitmap) return;
    this.snapshot();
    this.edits.fill(value);
    this.commit();
  }

  private wand(at: Point): void {
    const p = this.photo!;
    const x = Math.floor(at.x), y = Math.floor(at.y);
    if (x < 0 || y < 0 || x >= p.w || y >= p.h) return;
    if (!this.features) {
      const c = new OffscreenCanvas(p.w, p.h).getContext('2d', { willReadFrequently: true })!;
      c.imageSmoothingQuality = 'high';
      c.drawImage(this.bitmap!, 0, 0, p.w, p.h);
      this.features = wandFeatures(c.getImageData(0, 0, p.w, p.h).data, p.w, p.h);
    }
    const sel = wandSelect(this.features, x, y, this.tolerance);
    this.snapshot();
    for (let i = 0; i < sel.length; i++) if (sel[i]) this.edits[i] = this.mode;
    this.commit();
  }

  private stroke(a: Point, b: Point): void {
    const p = this.photo!;
    const r = Math.max(0.5, this.brush / 2 / this.workScale());
    const steps = Math.max(1, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) / Math.max(0.5, r / 4)));
    for (let k = 0; k <= steps; k++) {
      const cx = a.x + ((b.x - a.x) * k) / steps;
      const cy = a.y + ((b.y - a.y) * k) / steps;
      for (let y = Math.max(0, Math.ceil(cy - r - 0.5)); y <= Math.min(p.h - 1, cy + r - 0.5); y++) {
        const s = Math.sqrt(Math.max(0, r * r - (y + 0.5 - cy) ** 2));
        const x0 = Math.max(0, Math.ceil(cx - s - 0.5));
        const x1 = Math.min(p.w - 1, Math.floor(cx + s - 0.5));
        if (x1 >= x0) this.edits.fill(this.mode, y * p.w + x0, y * p.w + x1 + 1);
      }
    }
    // Vista previa inmediata; al soltar se recalcula la máscara completa.
    const o = this.octx;
    o.globalCompositeOperation = this.mode === EDIT_WATER ? 'source-over' : 'destination-out';
    o.strokeStyle = `rgb(${TINT.join(' ')})`;
    o.lineWidth = r * 2;
    o.lineCap = 'round';
    o.beginPath();
    o.moveTo(a.x, a.y);
    o.lineTo(b.x + 0.01, b.y);
    o.stroke();
    o.globalCompositeOperation = 'source-over';
    this.draw();
  }

  closePolygon(): void {
    const pts = this.polygon;
    this.polygon = [];
    if (pts.length < 3) return this.draw();
    const p = this.photo!;
    const c = new OffscreenCanvas(p.w, p.h).getContext('2d', { willReadFrequently: true })!;
    c.beginPath();
    pts.forEach((q, i) => (i ? c.lineTo(q.x, q.y) : c.moveTo(q.x, q.y)));
    c.fill();
    const data = c.getImageData(0, 0, p.w, p.h).data;
    this.snapshot();
    for (let i = 0; i < this.edits.length; i++) if (data[i * 4 + 3] > 127) this.edits[i] = this.mode;
    this.commit();
  }

  cancelPolygon(): void {
    this.polygon = [];
    this.draw();
  }

  get drawingPolygon(): boolean {
    return this.polygon.length > 0;
  }

  // --------------------------------------------------------------- puntero

  private local(e: MouseEvent): Point {
    const r = this.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  /** Píxeles de pantalla por píxel de trabajo. */
  private workScale(): number {
    return (this.scale * this.photo!.fullW) / this.photo!.w;
  }

  private toWork(q: Point): Point {
    const k = this.workScale();
    return { x: (q.x - this.tx) / k, y: (q.y - this.ty) / k };
  }

  private down(e: PointerEvent): void {
    if (!this.bitmap) return;
    this.canvas.setPointerCapture(e.pointerId);
    const q = this.local(e);
    this.pointers.set(e.pointerId, q);
    if (this.pointers.size === 2) {
      // Segundo dedo: era un gesto de zoom, no un trazo.
      if (this.gesture === 'paint') this.abortStroke();
      this.gesture = 'pinch';
      return;
    }
    if (this.pointers.size > 2) return;
    this.last = q;
    if (this.tool === 'pan' || this.spaceDown || e.button === 1 || e.button === 2) {
      this.gesture = 'pan';
      this.setCursor();
      return;
    }
    if (e.button !== 0) return;
    const at = this.toWork(q);
    if (this.tool === 'brush') {
      this.gesture = 'paint';
      this.snapshot();
      this.stroke(at, at);
    }
  }

  private move(e: PointerEvent): void {
    const q = this.local(e);
    this.hover = e.pointerType === 'touch' ? null : q;
    const before = this.pointers.get(e.pointerId);
    if (before && this.gesture === 'pinch') {
      const other = [...this.pointers].find(([id]) => id !== e.pointerId)?.[1];
      if (other) {
        const d0 = Math.hypot(before.x - other.x, before.y - other.y);
        const d1 = Math.hypot(q.x - other.x, q.y - other.y);
        this.tx += (q.x - before.x) / 2;
        this.ty += (q.y - before.y) / 2;
        this.zoomAt(d1 / Math.max(1, d0), { x: (q.x + other.x) / 2, y: (q.y + other.y) / 2 });
      }
    } else if (before && this.gesture === 'pan') {
      this.tx += q.x - before.x;
      this.ty += q.y - before.y;
      this.fitted = false;
    } else if (before && this.gesture === 'paint') {
      this.stroke(this.toWork(before), this.toWork(q));
    }
    if (before) this.pointers.set(e.pointerId, q);
    this.draw();
  }

  private up(e: PointerEvent): void {
    if (!this.pointers.delete(e.pointerId)) return;
    const q = this.local(e);
    const gesture = this.gesture;
    if (this.pointers.size === 0) this.gesture = 'none';
    this.setCursor();
    if (!this.bitmap) return;
    if (gesture === 'paint') {
      if (e.type === 'pointercancel') this.abortStroke();
      else this.commit();
      return;
    }
    // Varita y polígono actúan al soltar, para no dispararse al ir a hacer zoom con dos dedos.
    const click = gesture === 'none' && e.type === 'pointerup' && e.button === 0 && Math.hypot(q.x - this.last.x, q.y - this.last.y) < 8;
    if (!click) return;
    if (this.tool === 'wand') this.wand(this.toWork(q));
    else if (this.tool === 'polygon') this.addVertex(q);
  }

  private abortStroke(): void {
    const state = this.undoStack.pop();
    if (state) this.edits = decodeRuns(state, this.edits.length);
    this.gesture = 'none';
    this.recompute();
    this.emitHistory();
  }

  private addVertex(q: Point): void {
    const first = this.polygon[0];
    if (first && this.polygon.length > 2) {
      const k = this.workScale();
      if (Math.hypot(first.x * k + this.tx - q.x, first.y * k + this.ty - q.y) < 12) return this.closePolygon();
    }
    const at = this.toWork(q);
    const prev = this.polygon.at(-1);
    // El segundo clic de un doble clic no añade un vértice repetido.
    if (prev && Math.hypot(prev.x - at.x, prev.y - at.y) * this.workScale() < 3) return;
    this.polygon.push(at);
    this.draw();
  }

  setSpace(on: boolean): void {
    this.spaceDown = on;
    this.setCursor();
    this.draw();
  }

  setCursor(): void {
    const pan = this.tool === 'pan' || this.spaceDown;
    this.canvas.style.cursor = this.gesture === 'pan' ? 'grabbing' : pan ? 'grab' : this.tool === 'brush' ? 'none' : 'crosshair';
  }

  // ----------------------------------------------------------------- vista

  private resize(): void {
    const dpr = devicePixelRatio || 1;
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    if (this.fitted) this.fit();
    // Cambiar el tamaño borra el lienzo: repintar ya evita un parpadeo.
    this.paint();
  }

  fit(): void {
    const p = this.photo;
    if (!p?.fullW) return;
    const { clientWidth: w, clientHeight: h } = this.canvas;
    this.scale = Math.min((w - 24) / p.fullW, (h - 24) / p.fullH);
    this.tx = (w - p.fullW * this.scale) / 2;
    this.ty = (h - p.fullH * this.scale) / 2;
    this.fitted = true;
    this.draw();
  }

  zoomAt(factor: number, at?: Point): void {
    const p = this.photo;
    if (!p?.fullW) return;
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const c = at ?? { x: w / 2, y: h / 2 };
    const fit = Math.min(w / p.fullW, h / p.fullH);
    const next = Math.min(8, Math.max(fit * 0.5, this.scale * factor));
    this.tx = c.x - ((c.x - this.tx) * next) / this.scale;
    this.ty = c.y - ((c.y - this.ty) * next) / this.scale;
    this.scale = next;
    this.fitted = false;
    this.draw();
  }

  draw(): void {
    this.frame ||= requestAnimationFrame(() => this.paint());
  }

  private paint(): void {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    const { ctx, canvas, photo: p } = this;
    const dpr = devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    if (!p || !this.bitmap) return;
    const dw = p.fullW * this.scale, dh = p.fullH * this.scale;
    ctx.imageSmoothingEnabled = this.scale < 2;
    const view = this.peek ? 'photo' : this.view;
    if (view === 'mask') {
      // Como se exporta: blanco lo que se usa, negro el agua.
      ctx.fillStyle = '#fff';
      ctx.fillRect(this.tx, this.ty, dw, dh);
      ctx.globalCompositeOperation = 'destination-out';
      ctx.drawImage(this.overlay, this.tx, this.ty, dw, dh);
      ctx.globalCompositeOperation = 'destination-over';
      ctx.fillStyle = '#000';
      ctx.fillRect(this.tx, this.ty, dw, dh);
      ctx.globalCompositeOperation = 'source-over';
    } else {
      ctx.drawImage(this.bitmap, this.tx, this.ty, dw, dh);
      if (view === 'overlay') {
        ctx.globalAlpha = 0.5;
        ctx.drawImage(this.overlay, this.tx, this.ty, dw, dh);
        ctx.globalAlpha = 1;
      }
    }
    this.paintPolygon();
    this.paintBrush();
  }

  private paintPolygon(): void {
    if (!this.polygon.length) return;
    const { ctx } = this;
    const k = this.workScale();
    const pts = this.polygon.map((q) => ({ x: q.x * k + this.tx, y: q.y * k + this.ty }));
    const path = [...pts, ...(this.hover ? [this.hover] : [])];
    for (const [color, width] of [['#000a', 4], ['#fff', 1.5]] as const) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      path.forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)));
      ctx.stroke();
    }
    pts.forEach((q, i) => {
      ctx.beginPath();
      ctx.arc(q.x, q.y, i ? 3 : 6, 0, 7);
      ctx.fillStyle = i ? '#fff' : `rgb(${TINT.join(' ')})`;
      ctx.fill();
      ctx.strokeStyle = '#000a';
      ctx.lineWidth = 1;
      ctx.stroke();
    });
  }

  private paintBrush(): void {
    if (this.tool !== 'brush' || !this.hover || this.spaceDown || this.gesture === 'pan') return;
    const { ctx, hover } = this;
    for (const [color, width] of [['#000a', 3], [this.mode === EDIT_WATER ? '#ff5fa2' : '#fff', 1.5]] as const) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.arc(hover.x, hover.y, this.brush / 2, 0, 7);
      ctx.stroke();
    }
  }
}
