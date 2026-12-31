import { defineConfig } from 'vite';

export default defineConfig({
  // Rutas relativas: funciona igual en la raíz de un dominio que en /enmascarador-de-agua/
  base: './',
  worker: { format: 'es' },
  build: { target: 'es2022' },
});
