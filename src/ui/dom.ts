export function $<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Falta #${id}`);
  return el as T;
}

/** Marca como pulsado el botón cuyo atributo data-`key` vale `value`. */
export function press(key: string, value: string): void {
  for (const b of document.querySelectorAll<HTMLElement>(`[data-${key}]`)) {
    b.setAttribute('aria-pressed', String(b.dataset[key] === value));
  }
}

export function onPress(key: string, fn: (value: string) => void): void {
  for (const b of document.querySelectorAll<HTMLElement>(`[data-${key}]`)) b.onclick = () => fn(b.dataset[key]!);
}

let toastTimer = 0;
export function toast(text: string): void {
  const el = $('toast');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (el.hidden = true), 5000);
}

export const plural = (n: number, one: string, many: string): string => `${n.toLocaleString('es')} ${n === 1 ? one : many}`;
