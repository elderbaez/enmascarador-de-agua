import type { MediaResponse, MediaResults, MediaTask } from './core/messages';

type Kind = MediaTask['kind'];
interface Job {
  id: number;
  task: MediaTask;
  priority: number;
  resolve(r: MediaResults[Kind]): void;
  reject(e: Error): void;
}

/** Cada worker puede tener una foto entera en memoria, y las tabletas y móviles tienen menos. */
function defaultSize(): number {
  const limit = matchMedia('(pointer: coarse)').matches ? 2 : 4;
  return Math.max(1, Math.min(limit, (navigator.hardwareConcurrency || 2) - 1));
}

const PRIORITY: Record<Kind, number> = { mask: 0, painted: 0, preview: 1, thumb: 2 };

/** Reparto de tareas de imagen entre varios workers, primero las más urgentes. */
export class MediaPool {
  private idle: Worker[] = [];
  private queue: Job[] = [];
  private nextId = 1;

  constructor(size = defaultSize()) {
    for (let i = 0; i < size; i++) {
      this.idle.push(new Worker(new URL('./media.worker.ts', import.meta.url), { type: 'module' }));
    }
  }

  run<T extends MediaTask>(task: T): Promise<MediaResults[T['kind']]> {
    return new Promise((resolve, reject) => {
      const job: Job = { id: this.nextId++, task, priority: PRIORITY[task.kind], resolve: resolve as Job['resolve'], reject };
      const at = this.queue.findIndex((j) => j.priority > job.priority);
      this.queue.splice(at < 0 ? this.queue.length : at, 0, job);
      this.pump();
    });
  }

  private pump(): void {
    while (this.idle.length && this.queue.length) {
      const worker = this.idle.pop()!;
      const job = this.queue.shift()!;
      const release = () => {
        worker.onmessage = worker.onerror = null;
        this.idle.push(worker);
        this.pump();
      };
      worker.onmessage = (e: MessageEvent<MediaResponse>) => {
        if (e.data.id !== job.id) return;
        if (e.data.ok) job.resolve(e.data.result);
        else job.reject(new Error(e.data.message));
        release();
      };
      worker.onerror = (e) => {
        job.reject(new Error(e.message || 'Error en el proceso de imagen.'));
        release();
      };
      worker.postMessage({ id: job.id, task: job.task });
    }
  }
}
