// Añade las cabeceras de aislamiento que permiten calcular con varios hilos en
// alojamientos estáticos (GitHub Pages) que no dejan configurarlas.
// No guarda nada en caché ni modifica el contenido.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => {
  if (new URL(e.request.url).origin !== self.location.origin) return;
  if (e.request.cache === 'only-if-cached' && e.request.mode !== 'same-origin') return;
  e.respondWith(
    fetch(e.request).then((r) => {
      const headers = new Headers(r.headers);
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
      headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      return new Response(r.body, { status: r.status, statusText: r.statusText, headers });
    }),
  );
});
