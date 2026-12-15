import { fileURLToPath } from 'node:url';
import { defineConfig, devices } from '@playwright/test';

const address = 'http://127.0.0.1:5183';

export default defineConfig({
  testDir: '.',
  outputDir: '../../.local/playwright/results',
  reporter: 'list',
  use: {
    baseURL: address,
    launchOptions: {
      args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
    },
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'desktop-chromium', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 960 } } },
    { name: 'mobile-chromium', use: { ...devices['Pixel 7'], browserName: 'chromium' } },
  ],
  webServer: {
    command: 'npm run dev -- --config e2e/vite.config.ts --configLoader runner',
    cwd: fileURLToPath(new URL('..', import.meta.url)),
    url: address,
    reuseExistingServer: false,
  },
});
