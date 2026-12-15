import { expect, type Page, type Request, type Route } from '@playwright/test';
import type { Attempt, Candidate, Gallery, PersonDetail } from '../src/api';

export const testCode = 'ui-test-access-code';
export const alphaId = '42f2c531-aedb-4f45-8a09-640b3ff26aea';
const betaId = '0dc035ff-d25b-44b8-8aee-95f82890629c';
export const newId = 'bd436518-1487-4dad-9848-f4396d45f19e';
const photoIds = [
  'ff582887-1b09-40a8-a466-a6726f129a37',
  'ba497051-1410-4a59-b686-a0d315bc7d6e',
  '1d1b07c4-ecf9-4707-8f6b-1ce6f0edc68e',
  'bee0ea81-a366-40d8-ad34-5ad0d904c324',
  '3090f34a-314f-4608-9a06-3b3c0bdf6366',
];
const date = '2040-02-01T00:00:00Z';
const expires = '2040-03-01T00:00:00Z';

function person(id: string, name: string, photos: string[]): PersonDetail {
  return {
    person_id: id,
    display_name: name,
    photo_count: photos.length,
    cover_photo_id: photos[0],
    created_at: date,
    expires_at: expires,
    photos: photos.map(photo_id => ({ photo_id, created_at: date })),
  };
}

async function formData(request: Request) {
  const body = request.postDataBuffer();
  expect(body).not.toBeNull();
  return new Response(new Uint8Array(body!), {
    headers: { 'content-type': request.headers()['content-type'] },
  }).formData();
}

function names(form: FormData, field: string) {
  return form.getAll(field).map(part => {
    expect(part).toBeInstanceOf(File);
    return (part as File).name;
  });
}

type Mode = 'identify' | 'search' | 'verify';

export async function mockApi(page: Page, { empty = false, pipeline = 'retina-r50-arc-ir100-v1' } = {}) {
  // These geometric images contain no portraits. The mock implements the HTTP
  // shapes in docs/api.md, including a multiple-faces inspection error.
  const [jpeg, ...pngs] = await Promise.all([
    makeImage(page, 'image/jpeg', '#3a52ad'),
    ...['#247e95', '#a83654', '#5f7a21'].map(color => makeImage(page, 'image/png', color)),
  ]);
  const people = new Map(empty ? [] : [
    [alphaId, person(alphaId, 'Fixture Alpha', [photoIds[0], photoIds[1]])],
    [betaId, person(betaId, 'Fixture Beta', [photoIds[2]])],
  ]);
  const alpha: Candidate = { person_id: alphaId, display_name: 'Fixture Alpha', photo_id: photoIds[0], score: 0.92 };
  const beta: Candidate = { person_id: betaId, display_name: 'Fixture Beta', photo_id: photoIds[2], score: 0.81 };
  const attempts: { mode: Mode; form: FormData }[] = [];
  const inspections: string[] = [];
  const saves: { form: FormData; key: string }[] = [];
  const deletes: string[] = [];
  const unexpected: string[] = [];
  let nextAttempt: ((route: Route) => Promise<void>) | undefined;
  let nextSave: ((route: Route) => Promise<void>) | undefined;

  function error(route: Route, status: number, code: string) {
    return route.fulfill({ status, json: { error: { code, message: code }, request_id: 'fixture' } });
  }

  function gallery(): Gallery {
    const state = people.size ? 'ready' : 'empty';
    return {
      people_count: people.size,
      photo_count: [...people.values()].reduce((sum, entry) => sum + entry.photo_count, 0),
      max_people: 1000,
      max_photos_per_person: 5,
      pipeline_id: pipeline,
      modes: {
        identify: { state, policy_kind: 'experimental', policy_id: 'fixture-identify' },
        search: { state, policy_kind: 'experimental', policy_id: 'fixture-search' },
        verify: { state, policy_kind: 'experimental', policy_id: 'fixture-verify' },
      },
    };
  }

  let galleryReads = 0;
  await page.route(url => url.pathname.startsWith('/api/'), async route => {
    const request = route.request();
    const method = request.method();
    const url = new URL(request.url());
    const path = url.pathname;
    if (request.headers().authorization !== `Bearer ${testCode}`) {
      await error(route, 401, 'UNAUTHORIZED');
      return;
    }
    if (path === '/api/v1/gallery' && method === 'GET') {
      galleryReads += 1;
      await route.fulfill({ json: gallery() });
      return;
    }
    if (path === '/api/v1/people' && method === 'GET') {
      const query = (url.searchParams.get('q') ?? '').toLowerCase();
      const items = [...people.values()].filter(entry => entry.display_name.toLowerCase().includes(query))
        .map(({ photos: _photos, ...entry }) => entry);
      await route.fulfill({ json: { items, next_cursor: null } });
      return;
    }
    if (path === '/api/v1/people' && method === 'POST') {
      const form = await formData(request);
      saves.push({ form, key: request.headers()['idempotency-key'] });
      const rule = nextSave;
      nextSave = undefined;
      if (rule) {
        await rule(route);
        return;
      }
      const count = form.getAll('photos').length;
      const added = photoIds.slice(3, 3 + count);
      people.set(newId, person(newId, String(form.get('display_name')), added));
      await route.fulfill({ status: 201, json: { person_id: newId, added_photo_ids: added } });
      return;
    }
    if (path === '/api/v1/photos/inspect' && method === 'POST') {
      const form = await formData(request);
      expect(form.get('consent_confirmed')).toBe('true');
      const [filename] = names(form, 'image');
      inspections.push(filename);
      if (filename === 'group.png') await error(route, 422, 'MULTIPLE_FACES');
      else await route.fulfill({ json: { box: [0.2, 0.1, 0.6, 0.7] } });
      return;
    }
    const attempt = path.match(/^\/api\/v1\/(identify|search|verify)$/);
    if (attempt && method === 'POST') {
      const mode = attempt[1] as Mode;
      attempts.push({ mode, form: await formData(request) });
      const rule = nextAttempt;
      nextAttempt = undefined;
      if (rule) {
        await rule(route);
        return;
      }
      const responses: Record<Mode, Attempt> = {
        identify: { status: 'match', candidate: alpha, accepted_frames: 3 },
        search: { status: 'results', candidates: [alpha, beta] },
        verify: { status: 'face_match', accepted_frames: 3 },
      };
      await route.fulfill({ json: responses[mode] });
      return;
    }
    const profile = path.match(/^\/api\/v1\/people\/([^/]+)(?:\/photos\/([^/]+))?$/);
    if (profile) {
      const [, id, photoId] = profile;
      const entry = people.get(id);
      if (!entry || (photoId && !entry.photos.some(photo => photo.photo_id === photoId))) {
        await error(route, 404, 'NOT_FOUND');
        return;
      }
      if (method === 'GET') {
        if (photoId) await route.fulfill({ body: jpeg, contentType: 'image/jpeg' });
        else await route.fulfill({ json: entry });
        return;
      }
      if (method === 'DELETE') {
        deletes.push(path);
        if (photoId) {
          if (entry.photo_count === 1) {
            await error(route, 409, 'LAST_PHOTO');
            return;
          }
          const remaining = entry.photos.filter(photo => photo.photo_id !== photoId);
          people.set(id, person(id, entry.display_name, remaining.map(photo => photo.photo_id)));
        } else people.delete(id);
        await route.fulfill({ status: 204 });
        return;
      }
    }
    unexpected.push(`${method} ${path}`);
    await error(route, 500, 'UNMOCKED_REQUEST');
  });

  return {
    attempts, inspections, saves, deletes, unexpected, alpha,
    galleryReads: () => galleryReads,
    files: (filenames: string[]) => filenames.map((name, index) => ({ name, mimeType: 'image/png', buffer: pngs[index] })),
    deferAttempt: () => {
      const pending = deferred();
      nextAttempt = pending.handler;
      return pending;
    },
    deferSave: () => {
      const pending = deferred();
      nextSave = pending.handler;
      return pending;
    },
  };
}

function deferred() {
  let accept!: (route: Route) => void;
  let finish!: () => void;
  const request = new Promise<Route>(resolve => { accept = resolve; });
  const complete = new Promise<void>(resolve => { finish = resolve; });
  async function handler(route: Route) {
    accept(route);
    await complete;
  }
  return { request, finish, handler };
}

async function makeImage(page: Page, mime: string, color: string) {
  const base64 = await page.evaluate(({ mime, color }) => {
    const canvas = document.createElement('canvas');
    canvas.height = canvas.width = 24;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = color;
    ctx.fillRect(0, 0, 24, 24);
    ctx.fillStyle = '#d4cd49';
    ctx.fillRect(4, 2, 9, 15);
    return canvas.toDataURL(mime).split(',')[1];
  }, { mime, color });
  return Buffer.from(base64, 'base64');
}

export async function assertCapture(form: FormData, target?: string) {
  expect(form.get('consent_confirmed')).toBe('true');
  expect(form.get('person_id')).toBe(target ?? null);
  expect(names(form, 'frames')).toEqual(['frame-1.jpg', 'frame-2.jpg', 'frame-3.jpg']);
  const hashes = new Set<string>();
  for (const frame of form.getAll('frames') as File[]) {
    expect(frame.type).toBe('image/jpeg');
    expect(frame.size).toBeLessThanOrEqual(1024 * 1024);
    const bytes = Buffer.from(await frame.arrayBuffer());
    expect(bytes.subarray(0, 3).toString('hex')).toBe('ffd8ff');
    hashes.add(bytes.toString('base64'));
  }
  expect(hashes.size).toBe(3);
}
