// Opt-in smoke test against the local UI and a disposable, GPU-backed gallery.
// Only the fourth synthetic identity is enrolled. The browser has no real webcam.
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium, expect } from '@playwright/test';

const file = relative => fileURLToPath(new URL('../../' + relative, import.meta.url));
const camera = file('.local/virtual-camera.y4m');
const photo = file('backend/tests/fixtures/synthetic/photo-12.jpg');
const operator = process.env.FACE_TOKEN;
const measure = process.argv.includes('--timing');
const origin = process.env.FACE_TEST_PORT === '5184' ? 'http://localhost:5184' : 'http://localhost:5173';
const api = origin + '/api/v1';
const name = 'Smoke ' + randomUUID().slice(0, 8);
if (!operator || !existsSync(camera) || !existsSync(photo)) {
  throw new Error('Set FACE_TOKEN and run scripts/virtual_camera.py before the live test.');
}

const browser = await chromium.launch({ args: [
  '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
  '--use-file-for-fake-video-capture=' + camera,
] });
const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
const button = (root, label) => root.getByRole('button', { name: label, exact: true });
const webcam = page.getByRole('region', { name: 'Webcam' });
const result = page.getByRole('complementary', { name: 'Latest result' });
const headers = { Authorization: 'Bearer ' + operator };
let created;

async function attempt(action) {
  await button(page, 'Start camera').click();
  const permission = page.getByRole('dialog', { name: 'Start camera' });
  await permission.getByRole('radio', { name: 'Single capture' }).check();
  await permission.getByRole('checkbox').check();
  await button(permission, 'Start camera').click();
  await expect(page.getByText('Live preview')).toBeVisible();
  await expect.poll(() => page.locator('video').evaluate(video => video.videoWidth)).toBe(640);
  await button(webcam, action).click();
}

// Measure in the browser. Playwright's locator polling adds variable delay.
// Sample on the frame after the decision first becomes visible.
async function timeDecisions(action, expected) {
  if (!measure) return;
  const times = [];
  const decision = result.getByText(expected, { exact: true });
  for (let index = 0; index < 22; index++) {
    await button(result, 'Clear result').click();
    await decision.waitFor({ state: 'detached' });
    const trigger = button(webcam, action);
    await trigger.evaluate(element => {
      element.addEventListener('click', () => performance.mark('capture-click'), { once: true });
    });
    await trigger.click();
    const elapsed = await result.evaluate((panel, text) => new Promise((resolve, reject) => {
      const started = performance.getEntriesByName('capture-click').at(-1).startTime;
      performance.clearMarks('capture-click');
      function checkFrame() {
        if (panel.innerText.includes(text)) {
          requestAnimationFrame(() => resolve(performance.now() - started));
        } else if (performance.now() - started > 10000) {
          reject(new Error('Expected decision did not appear within ten seconds.'));
        } else {
          requestAnimationFrame(checkFrame);
        }
      }
      requestAnimationFrame(checkFrame);
    }), expected);
    if (index >= 2) times.push(elapsed);
  }
  times.sort((a, b) => a - b);
  const percentile = fraction => Math.round(times[Math.ceil(times.length * fraction) - 1]);
  console.log(JSON.stringify({
    action, attempts: times.length, click_to_visible_ms: {
      p50: percentile(.50), p95: percentile(.95), p99: percentile(.99),
    },
  }));
}

try {
  page.setDefaultTimeout(15000);
  await page.goto(origin);
  await page.getByLabel('Access code').fill(operator);
  await button(page, 'Sign in').click();
  await button(page.getByRole('banner'), 'Add photos').click();
  const dialog = page.getByRole('dialog', { name: 'Add photos' });
  await dialog.getByLabel('Display name').fill(name);
  await dialog.getByLabel('Choose photos', { exact: true }).setInputFiles(photo);
  await dialog.getByRole('checkbox', { name: /permission to use this participant/ }).check();
  await button(dialog, 'Check photos').click();
  await expect(dialog.getByText('Passed', { exact: true })).toBeVisible({ timeout: 10000 });
  await dialog.getByRole('checkbox', { name: /All selected photos/ }).check();
  const saving = page.waitForResponse(r => r.url() === api + '/people' && r.request().method() === 'POST');
  await button(dialog, 'Save 1 photo').click();
  const saved = await saving;
  assert.equal(saved.status(), 201);
  const { person_id: id } = await saved.json();
  assert.match(id, /^[0-9a-f-]{36}$/);
  created = api + '/people/' + id;
  await expect(page.getByText('Added 1 photo for ' + name + '.')).toBeVisible();
  await button(page.getByRole('banner'), 'Camera search').click();
  await button(page, 'Start camera').click();
  const permission = page.getByRole('dialog', { name: 'Start camera' });
  await expect(permission.getByRole('radio', { name: 'Live identification' })).toBeChecked();
  await permission.getByRole('checkbox').check();
  await button(permission, 'Start camera').click();
  await expect(webcam.locator('.face-box.match .face-tag')).toHaveText(name, { timeout: 10000 });
  await expect(page.getByRole('complementary', { name: 'Live results' }).getByText(name)).toBeVisible();
  await button(webcam, 'Stop camera').click();
  await expect(webcam.locator('.face-box')).toHaveCount(0);
  await attempt('Identify');
  await expect(result.getByText(name, { exact: true })).toBeVisible({ timeout: 10000 });
  await expect(result.getByText('Possible match')).toBeVisible();
  await timeDecisions('Identify', name);
  await button(page, 'Find candidates').click();
  await attempt('Search');
  await expect(result.getByText(name, { exact: true })).toBeVisible({ timeout: 10000 });
  await timeDecisions('Search', name);
  await button(result, 'View profile').click();
  const details = page.getByRole('dialog', { name: 'Profile details' });
  await expect(details.getByText(id)).toBeVisible();
  await button(details, 'Verify 1:1').click();
  await attempt('Verify');
  await expect(result.getByText('Face match', { exact: true })).toBeVisible({ timeout: 10000 });
  await expect(result.getByText(name)).toHaveCount(0);
  await timeDecisions('Verify', 'Face match');

  await button(page, 'Photo gallery').click();
  await button(page, 'View profile for ' + name + ', ' + id.slice(0, 8)).click();
  await button(details, 'Delete profile').click();
  await button(page.getByRole('dialog', { name: 'Confirm deletion' }), 'Delete profile').click();
  await expect(page.getByText('Deleted ' + name + ' and their enrolled photos.')).toBeVisible();
  assert.equal((await page.request.get(created, { headers })).status(), 404);
  created = undefined;
  console.log('Live browser passed enrollment, live name overlay, Identify, Search, Verify and deletion.');
} finally {
  try {
    if (created) {
      const profile = await page.request.get(created, { headers });
      if (profile.ok() && (await profile.json()).display_name === name) {
        assert.equal((await page.request.delete(created, { headers })).status(), 204);
      }
    }
  } finally {
    await browser.close();
  }
}
