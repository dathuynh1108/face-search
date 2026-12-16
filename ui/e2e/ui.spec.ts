import { expect, test, type Page } from '@playwright/test';
import { alphaId, assertCapture, mockApi, newId, testCode } from './fixtures';

async function signIn(page: Page, code = testCode) {
  await page.getByLabel('Access code').fill(code);
  await page.getByRole('button', { name: 'Sign in' }).click();
}

async function startPreview(page: Page) {
  await page.getByRole('button', { name: 'Start camera' }).click();
  const dialog = page.getByRole('dialog', { name: 'Start camera' });
  const start = dialog.getByRole('button', { name: 'Start camera' });
  await expect(start).toBeDisabled();
  const single = dialog.getByRole('radio', { name: 'Single capture' });
  if (await single.count()) await single.check();
  await dialog.getByRole('checkbox', { name: /permission to use the webcam/ }).check();
  await start.click();
  await expect(page.getByText('Live preview')).toBeVisible();
  await expect.poll(() => page.locator('video').evaluate(video => {
    if (!(video instanceof HTMLVideoElement)) return false;
    const stream = video.srcObject;
    return stream instanceof MediaStream
      && stream.getVideoTracks().length === 1
      && stream.getAudioTracks().length === 0
      && stream.getVideoTracks()[0].readyState === 'live'
      && video.videoWidth > 0
      && !video.paused;
  })).toBe(true);
}

test('LVFace trial is labeled in the camera and gallery', async ({ page }) => {
  await mockApi(page, { empty: true, pipeline: 'retina-r50-lvface-b-glint360k-v1' });
  await page.goto('/');
  await signIn(page);
  const encoder = page.getByText('LVFace-B · Vision Transformer');
  await expect(encoder).toBeVisible();
  await page.getByRole('button', { name: 'Photo gallery' }).click();
  await expect(encoder).toBeVisible();
});

test('the camera identifies the LVFace flip gallery', async ({ page }) => {
  await mockApi(page, { pipeline: 'retina-r50-lvface-b-glint360k-flip-v2' });
  await page.goto('/');
  await signIn(page);
  await expect(page.getByText('LVFace-B · Vision Transformer · Flip test')).toBeVisible();
});

test('sign-in, live preview, capture, and all three modes', async ({ page, isMobile }, testInfo) => {
  const api = await mockApi(page);
  const runtimeErrors: string[] = [];
  page.on('pageerror', error => runtimeErrors.push(error.message));
  await page.goto('/');
  await expect(page).toHaveTitle('Face Search');
  await expect(page.getByRole('heading', { name: 'Operator sign-in' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Sign in' })).toBeDisabled();
  await signIn(page, 'incorrect-test-code');
  await expect(page.getByText('The access code is incorrect.')).toBeVisible();
  await signIn(page);

  const mode = page.getByRole('group', { name: 'Search mode' });
  const webcam = page.getByRole('region', { name: 'Webcam' });
  const result = page.getByRole('complementary', { name: 'Latest result' });
  await expect(page.getByRole('heading', { name: 'Camera search' })).toBeVisible();
  await expect(page.getByText('LVFace-B · Vision Transformer')).toHaveCount(0);
  await expect(page.locator('vite-error-overlay')).toHaveCount(0);
  await expect(mode.getByRole('button', { name: 'Identify' })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('button', { name: 'Add photos', exact: true })).toBeInViewport();
  await expect(result.getByText('No result yet')).toBeVisible();
  expect(api.galleryReads()).toBe(1);
  expect(api.attempts).toHaveLength(0);
  expect(await page.locator('video').evaluate(video =>
    video instanceof HTMLVideoElement && video.srcObject === null)).toBe(true);

  // Check geometric placement as well as horizontal overflow at both viewport sizes.
  const cameraBox = await webcam.boundingBox();
  const resultBox = await result.boundingBox();
  expect(cameraBox && resultBox).toBeTruthy();
  if (isMobile) expect(resultBox!.y).toBeGreaterThanOrEqual(cameraBox!.y + cameraBox!.height - 1);
  else expect(resultBox!.x).toBeGreaterThanOrEqual(cameraBox!.x + cameraBox!.width - 1);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(page.viewportSize()!.width);

  await startPreview(page);
  expect(api.attempts).toHaveLength(0);
  await webcam.getByRole('button', { name: 'Identify' }).click();
  await expect(result.getByText('Possible match')).toBeVisible();
  await expect(result.getByText('3/3 frames agree')).toBeVisible();
  await expect(result.getByRole('img', { name: 'Enrolled photo for Fixture Alpha' })).toBeVisible();
  await expect(result.getByText('Cosine score 0.92')).toBeHidden();
  await result.getByText('Technical details').click();
  await expect(result.getByText('Cosine score 0.92')).toBeVisible();
  expect(api.attempts[0].mode).toBe('identify');
  await assertCapture(api.attempts[0].form);
  await page.screenshot({ path: testInfo.outputPath('identify.png'), fullPage: true });
  await result.getByRole('button', { name: 'Clear result' }).click();
  await expect(result.getByText('No result yet')).toBeVisible();

  await mode.getByRole('button', { name: 'Find candidates' }).click();
  await expect(webcam.getByRole('heading', { name: 'Camera is off' })).toBeVisible();
  await startPreview(page);
  await webcam.getByRole('button', { name: 'Search', exact: true }).click();
  await expect(result.getByRole('heading', { name: 'Candidates for review' })).toBeVisible();
  await expect(result.getByRole('button', { name: 'View profile' })).toHaveCount(2);
  expect(await result.locator('strong').allTextContents()).toEqual(['Fixture Alpha', 'Fixture Beta']);
  await expect(result.getByText('Possible match')).toHaveCount(0);
  await assertCapture(api.attempts[1].form);
  expect(api.attempts[1].mode).toBe('search');

  await mode.getByRole('button', { name: 'Verify 1:1' }).click();
  await startPreview(page);
  await expect(webcam.getByRole('button', { name: 'Verify', exact: true })).toBeDisabled();
  await page.getByRole('button', { name: 'Choose profile' }).click();
  const picker = page.getByRole('dialog', { name: 'Choose a profile to verify' });
  await picker.getByRole('searchbox').fill('Fixture Alpha');
  await picker.getByRole('button', { name: 'Select Fixture Alpha, 42f2c531' }).click();
  await expect(page.getByText('Verifying against Fixture Alpha')).toBeVisible();
  await expect(webcam.getByRole('heading', { name: 'Camera is off' })).toBeVisible();
  await startPreview(page);
  await webcam.getByRole('button', { name: 'Verify', exact: true }).click();
  await expect(result.getByRole('heading', { name: 'Face match' })).toBeVisible();
  await expect(result.getByText('3/3 frames passed quality checks.')).toBeVisible();
  await expect(result.getByText('Fixture Alpha')).toHaveCount(0);
  expect(api.attempts.map(entry => entry.mode)).toEqual(['identify', 'search', 'verify']);
  await assertCapture(api.attempts[2].form, alphaId);

  await page.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('heading', { name: 'Operator sign-in' })).toBeVisible();
  await expect(page.getByLabel('Access code')).toBeEmpty();
  expect(runtimeErrors).toEqual([]);
  expect(api.unexpected).toEqual([]);
});

test('switching tabs stops the webcam and ignores a stale Identify response', async ({ page }) => {
  const api = await mockApi(page);
  const slow = api.deferAttempt();
  await page.goto('/');
  await signIn(page);
  await startPreview(page);
  const track = await page.locator('video').evaluateHandle(video => {
    if (!(video instanceof HTMLVideoElement) || !(video.srcObject instanceof MediaStream)) {
      throw new Error('The fake webcam stream is unavailable');
    }
    return video.srcObject.getVideoTracks()[0];
  });
  await page.getByRole('region', { name: 'Webcam' }).getByRole('button', { name: 'Identify' }).click();
  const route = await slow.request;
  const failed = page.waitForEvent('requestfailed', {
    predicate: request => request === route.request(),
  });

  try {
    await page.getByRole('button', { name: 'Photo gallery', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Photo gallery' })).toBeVisible();
    expect(await track.evaluate(mediaTrack => mediaTrack.readyState)).toBe('ended');
    await page.getByRole('button', { name: 'Camera search', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Camera is off' })).toBeVisible();

    // Some Chromium versions let interception fulfill the canceled request;
    // others reject fulfillment because the browser has already dropped it.
    await route.fulfill({ json: { status: 'match', accepted_frames: 3, candidate: api.alpha } })
      .catch(error => {
        if (!/canceled|cancelled|aborted|invalid interception|invalid request/i.test(String(error))) throw error;
      });
    expect((await failed).failure()?.errorText).toContain('ERR_ABORTED');
    await expect(page.getByText('Possible match')).toHaveCount(0);
    await expect(page.getByText('No result yet')).toBeVisible();
  } finally {
    await track.dispose();
    slow.finish();
  }

  await startPreview(page);
  await page.getByRole('region', { name: 'Webcam' }).getByRole('button', { name: 'Identify' }).click();
  await expect(page.getByText('Possible match')).toBeVisible();
  expect(api.attempts).toHaveLength(2);
  expect(api.unexpected).toEqual([]);
});

test('Add photos validates a batch, confirms identity and retries with the same key', async ({ page }) => {
  const api = await mockApi(page, { empty: true });
  await page.goto('/');
  await signIn(page);
  await expect(page.getByText('The gallery has no photos yet.')).toBeVisible();
  const header = page.getByRole('banner');
  await header.getByRole('button', { name: 'Add photos' }).click();
  const dialog = page.getByRole('dialog', { name: 'Add photos' });
  await dialog.getByRole('button', { name: 'Cancel' }).click();
  await expect(header.getByRole('button', { name: 'Add photos' })).toBeFocused();
  await header.getByRole('button', { name: 'Add photos' }).click();

  await dialog.getByRole('textbox', { name: 'Display name' }).fill('Fixture New');
  await dialog.getByLabel('Choose photos', { exact: true }).setInputFiles(
    api.files(['front.png', 'group.png', 'side.png']),
  );
  await expect(dialog.getByText('Awaiting check')).toHaveCount(3);
  const check = dialog.getByRole('button', { name: 'Check photos' });
  await expect(check).toBeDisabled();
  expect(api.inspections).toHaveLength(0);
  expect(api.saves).toHaveLength(0);
  await dialog.getByRole('checkbox', { name: /permission to use this participant/ }).check();
  await check.click();
  await expect(dialog.getByText('Passed', { exact: true })).toHaveCount(2);
  await expect(dialog.getByText('This photo contains multiple people.', { exact: false })).toBeVisible();
  expect(api.inspections).toEqual(['front.png', 'group.png', 'side.png']);
  expect(api.saves).toHaveLength(0);
  await expect(dialog.getByRole('button', { name: 'Save 3 photos' })).toBeDisabled();
  await dialog.getByRole('button', { name: 'Remove group.png' }).click();
  const save = dialog.getByRole('button', { name: 'Save 2 photos' });
  await expect(save).toBeDisabled();
  await dialog.getByRole('checkbox', { name: 'All selected photos show this person.' }).check();

  const delayed = api.deferSave();
  await save.click();
  const route = await delayed.request;
  try {
    await expect(dialog.getByRole('button', { name: 'Saving…' })).toBeDisabled();
    await expect(dialog.getByRole('button', { name: 'Close dialog' })).toBeDisabled();
    await route.fulfill({ status: 503, json: { error: { code: 'STORE_UNAVAILABLE' }, request_id: 'fixture' } });
  } finally {
    delayed.finish();
  }
  await expect(dialog.getByText('The save outcome is unknown.', { exact: false })).toBeVisible();
  await expect(dialog.getByRole('textbox', { name: 'Display name' })).toBeDisabled();
  await dialog.getByRole('button', { name: 'Retry save' }).click();

  await expect(dialog).toHaveCount(0);
  await expect(page.getByText('Added 2 photos for Fixture New.')).toBeVisible();
  await expect(page.getByRole('button', { name: 'View profile for Fixture New, bd436518' })).toBeVisible();
  expect(api.saves).toHaveLength(2);
  expect(api.saves[0].key).toMatch(/^[a-f0-9-]{36}$/);
  expect(api.saves[1].key).toBe(api.saves[0].key);
  for (const { form } of api.saves) {
    expect(form.get('display_name')).toBe('Fixture New');
    expect(form.get('consent_confirmed')).toBe('true');
    expect(form.get('same_person_confirmed')).toBe('true');
    expect((form.getAll('photos') as File[]).map(file => file.name)).toEqual(['front.png', 'side.png']);
  }
  await page.getByRole('button', { name: 'View profile for Fixture New, bd436518' }).click();
  await expect(page.getByRole('dialog', { name: 'Profile details' }).getByText(newId)).toBeVisible();
  expect(api.unexpected).toEqual([]);
});

test('gallery opens a profile, deletes one photo, then deletes the profile', async ({ page }) => {
  const api = await mockApi(page);
  await page.goto('/');
  await signIn(page);
  await page.getByRole('button', { name: 'Photo gallery', exact: true }).click();
  await page.getByRole('searchbox', { name: 'Search by name' }).fill('Alpha');
  await page.getByRole('button', { name: 'View profile for Fixture Alpha, 42f2c531' }).click();
  const details = page.getByRole('dialog', { name: 'Profile details' });
  const confirm = page.getByRole('dialog', { name: 'Confirm deletion' });
  await expect(details.getByText(alphaId)).toBeVisible();
  await expect(details.getByRole('img', { name: 'Enrolled photo 2' })).toBeVisible();

  await details.getByRole('button', { name: 'Delete photo 1' }).click();
  await expect(confirm.getByText('Delete 1 photo for Fixture Alpha?')).toBeVisible();
  await confirm.getByRole('button', { name: 'Cancel' }).click();
  expect(api.deletes).toHaveLength(0);
  await details.getByRole('button', { name: 'Delete photo 1' }).click();
  await confirm.getByRole('button', { name: 'Delete photo', exact: true }).click();
  await expect(details.getByRole('img', { name: 'Enrolled photo 1' })).toBeVisible();
  await expect(details.getByRole('img', { name: 'Enrolled photo 2' })).toHaveCount(0);
  await expect(details.getByRole('button', { name: /Delete photo/ })).toHaveCount(0);
  expect(api.deletes).toEqual([`/api/v1/people/${alphaId}/photos/${api.alpha.photo_id}`]);

  await details.getByRole('button', { name: 'Delete profile' }).click();
  await expect(confirm.getByText('Delete 1 photo for Fixture Alpha and remove the profile?')).toBeVisible();
  await confirm.getByRole('button', { name: 'Delete profile' }).click();
  await expect(confirm).toHaveCount(0);
  await expect(page.getByText('Deleted Fixture Alpha and their enrolled photos.')).toBeVisible();
  await expect(page.getByRole('button', { name: /View profile for Fixture Alpha/ })).toHaveCount(0);
  expect(api.deletes[1]).toBe(`/api/v1/people/${alphaId}`);
  expect(api.unexpected).toEqual([]);
});

test('live pose feedback stays with the corresponding face', async ({ page }) => {
  await mockApi(page);
  await page.routeWebSocket('**/api/v1/live', socket => {
    socket.onMessage(data => {
      if (typeof data === 'string') return socket.send(JSON.stringify({ ready: true }));
      socket.send(JSON.stringify({ faces: [
        { track_id: 1, box: [.1, .25, .2, .45], status: 'quality', reason: 'EXCESSIVE_YAW' },
        { track_id: 2, box: [.7, .25, .2, .45], status: 'quality', reason: 'EXCESSIVE_PITCH' },
      ] }));
    });
  });
  await page.goto('/');
  await signIn(page);
  await page.getByRole('button', { name: 'Start camera' }).click();
  const dialog = page.getByRole('dialog', { name: 'Start camera' });
  await dialog.getByRole('checkbox').check();
  await dialog.getByRole('button', { name: 'Start camera' }).click();
  await expect(page.locator('.face-box[data-track="1"]')).toHaveText('Face the camera');
  await expect(page.locator('.face-box[data-track="2"]')).toHaveText('Level your chin');
  const panel = page.getByRole('complementary', { name: 'Live results' });
  await expect(panel.getByText('Turn your face toward the camera.')).toBeVisible();
  await expect(panel.getByText('Keep your chin level and look at the camera.')).toBeVisible();
  await expect(panel.getByText('Unknown')).toHaveCount(0);
});

test('live identification mirrors both boxes, clears stale names and stops on tab change', async ({ page }) => {
  const api = await mockApi(page);
  let received = 0;
  let closed = false;
  let release: (() => void) | undefined;
  await page.routeWebSocket('**/api/v1/live', socket => {
    expect(new URL(socket.url()).search).toBe('');
    socket.onClose(() => { closed = true; });
    socket.onMessage(data => {
      if (typeof data === 'string') {
        expect(JSON.parse(data)).toEqual({ token: testCode, consent_confirmed: true, mode: 'identify' });
        socket.send(JSON.stringify({ ready: true }));
        return;
      }
      received++;
      expect(data.length).toBeLessThanOrEqual(1024 * 1024);
      expect([...data.subarray(0, 3)]).toEqual([255, 216, 255]);
      const faces = [
        { track_id: 1, box: [.1, .25, .2, .45], status: 'match', candidate: api.alpha, reason: null },
        { track_id: 2, box: [.7, .25, .2, .45], status: 'unknown', candidate: null, reason: null },
      ];
      if (received === 1) socket.send(JSON.stringify({ faces }));
      else if (received === 2) release = () => socket.send(JSON.stringify({ faces }));
      else socket.send(JSON.stringify({ faces: [] }));
    });
  });
  await page.goto('/');
  await signIn(page);
  await page.getByRole('button', { name: 'Start camera' }).click();
  const dialog = page.getByRole('dialog', { name: 'Start camera' });
  await expect(dialog.getByRole('radio', { name: 'Live identification' })).toBeChecked();
  await expect(dialog.getByRole('button', { name: 'Start camera' })).toBeDisabled();
  expect(received).toBe(0);
  await dialog.getByRole('checkbox').check();
  await dialog.getByRole('button', { name: 'Start camera' }).click();
  const known = page.locator('.face-box.match');
  await expect(known).toHaveText('Fixture Alpha');
  await expect(page.locator('.face-box.unknown')).toHaveText('Unknown');
  const overlay = await page.locator('.live-overlay').boundingBox();
  const box = await known.boundingBox();
  expect(Math.abs(box!.x - (overlay!.x + .7 * overlay!.width))).toBeLessThan(1);
  expect(Math.abs(box!.y - (overlay!.y + .25 * overlay!.height))).toBeLessThan(1);
  await expect.poll(() => received).toBe(2);
  await expect(page.locator('.face-box')).toHaveCount(0, { timeout: 2500 });
  await expect(page.getByText('Fixture Alpha', { exact: true })).toHaveCount(0);
  expect(received).toBe(2);
  release!();
  await expect(page.getByText('No face detected')).toBeVisible();
  await page.getByRole('button', { name: 'Photo gallery', exact: true }).click();
  await expect.poll(() => closed).toBe(true);
  expect(api.attempts).toHaveLength(0);
});

test('a detached preview turns the camera off and prevents stale Search captures', async ({ page }) => {
  const api = await mockApi(page);
  await page.goto('/');
  await signIn(page);
  await page.getByRole('button', { name: 'Find candidates' }).click();
  await startPreview(page);
  await page.locator('video').evaluate(video => {
    const preview = video as HTMLVideoElement;
    preview.srcObject = null;
  });
  await expect(page.getByRole('heading', { name: 'Camera is off' })).toBeVisible({ timeout: 4500 });
  await expect(page.getByText('Live preview')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Search', exact: true })).toHaveCount(0);
  await expect(page.getByText(/No camera frames received/)).toBeVisible();
  expect(api.attempts).toHaveLength(0);
  await startPreview(page);
  await page.getByRole('button', { name: 'Stop camera' }).click();
});
