import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// No backend proxy. Tests fulfill API routes in the browser context.
export default defineConfig({
  plugins: [react()],
  root: fileURLToPath(new URL('..', import.meta.url)),
  cacheDir: fileURLToPath(new URL('../../.local/playwright/vite-cache', import.meta.url)),
  server: { host: '127.0.0.1', port: 5183, strictPort: true },
});
