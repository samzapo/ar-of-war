import { defineConfig } from 'vite';

export default defineConfig(({ command }) => ({
  base: command === 'build' ? '/ar-of-war/' : '/',
  define: {
    global: 'globalThis',
    __APP_BUILD_ID__: JSON.stringify(new Date().toISOString().slice(0, 19) + 'Z'),
  },
  optimizeDeps: {
    exclude: ['@huggingface/transformers'],
  },
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2022',
    sourcemap: true,
    chunkSizeWarningLimit: 1200,
  },
}));
