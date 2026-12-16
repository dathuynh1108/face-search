import type { components } from './generated';

type Schemas = components['schemas'];
export type PersonSummary = Schemas['PersonSummary'];
export type PersonDetail = Schemas['PersonDetail'];
export type PersonPage = Schemas['PersonPage'];
export type Gallery = Schemas['GalleryStatus'];
export type Candidate = Schemas['Candidate'];
export type LiveFace = Schemas['LiveFace'];
export type LiveFrame = Schemas['LiveFrame'];
type Inspection = Schemas['Inspection'];
type WriteResult = Schemas['WriteResult'];
type ErrorResponse = Schemas['ErrorResponse'];

export type Mode = 'search' | 'identify' | 'verify';
export type Attempt =
  | Schemas['Results']
  | Schemas['Match']
  | Schemas['Verified']
  | Schemas['Empty']
  | Schemas['Unknown']
  | Schemas['Retry'];

const errorMessages: Record<string, string> = {
  NO_FACE: 'Position one face inside the frame and try again.',
  MULTIPLE_FACES: 'This photo contains multiple people. Choose a photo with one person.',
  WEAK_DETECTION: 'Face detection is uncertain. Use a clear, front-facing photo.',
  FACE_TOO_SMALL: 'Move closer or choose a photo with a larger face.',
  INVALID_LANDMARKS: 'Keep the eyes, nose, and mouth visible.',
  TILTED_FACE: 'Keep your head upright and face the camera.',
  EXCESSIVE_YAW: 'Turn your face toward the camera.',
  EXCESSIVE_PITCH: 'Keep your chin level and look at the camera.',
  TOO_DARK: 'Use more even light on the face.',
  TOO_BRIGHT: 'Reduce glare and bright light on the face.',
  BLURRY: 'Hold still or choose a sharper photo.',
  UNSTABLE: 'Hold still and try another capture.',
  DUPLICATE_IMAGE: 'This photo is already in the gallery.',
  PHOTO_LIMIT: 'This profile has no room for the selected photos. Check the current photo count.',
  GALLERY_LIMIT: 'The gallery is full. Delete an unused profile before adding another.',
  LAST_PHOTO: 'This is the last photo. Delete the profile to remove it.',
  KEY_REUSED: 'The save key does not match this batch. Check the gallery before saving again.',
  RESULT_REMOVED: 'This result is no longer available. The gallery has been refreshed.',
  GALLERY_CHANGED: 'The gallery changed. Try a new capture.',
  BAD_MULTIPART: 'The request could not be read. Choose the files again.',
  ORIGIN_DENIED: 'This address is not allowed. Open the demo on localhost.',
  PAYLOAD_TOO_LARGE: 'The upload is too large. Choose smaller images.',
  UNSUPPORTED_MEDIA: 'Choose a JPEG or PNG image.',
  INVALID_IMAGE: 'This image could not be read. Choose another file.',
  INVALID_INPUT: 'Check the supplied information and try again.',
  CONFIRMATION_REQUIRED: 'Confirm permission and the person shown in the photos.',
  NOT_CALIBRATED: 'This mode has not been calibrated for the current gallery.',
  MODEL_UNAVAILABLE: 'The model is unavailable. Try again when the service is ready.',
  STORE_UNAVAILABLE: 'The gallery is unavailable. Try again when the service is ready.',
  TIMEOUT: 'The service took too long to respond. Try again.',
};

export function explainCode(code: string) {
  return errorMessages[code] ?? 'The image could not be processed. Try again with a clear photo.';
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    readonly fileIndex: number | null,
    readonly requestId: string | null,
    readonly retryAfter: number,
  ) {
    super(errorMessages[code] ?? (
      status === 401 ? 'Your session expired. Sign in again.' :
      status === 404 ? 'This profile or photo is no longer available.' :
      status === 429 ? 'The service is busy. Wait a moment before trying again.' :
      status === 503 ? 'The service is unavailable. Try again when it is ready.' :
      status === 504 ? 'The request timed out. Try again.' :
      status >= 500 ? 'The service could not complete the request.' :
      'The request could not be completed.'
    ));
  }
}

export function explainError(error: unknown) {
  if (error instanceof ApiError) {
    return error.status === 500 && error.requestId ? `${error.message} Request ID ${error.requestId}.` : error.message;
  }
  return 'The connection was lost. Check that the service is running and try again.';
}

export function createApi(token: string, onUnauthorized: () => void) {
  async function send(path: string, init: RequestInit = {}, notifyOn401 = true) {
    const headers = new Headers(init.headers);
    headers.set('Authorization', `Bearer ${token}`);
    const response = await fetch(`/api/v1${path}`, { ...init, headers, cache: 'no-store' });
    if (response.ok) return response;
    const payload: ErrorResponse | null = await response.json().catch(() => null);
    if (response.status === 401 && notifyOn401 && !init.signal?.aborted) onUnauthorized();
    const retryAfter = Number(response.headers.get('Retry-After'));
    throw new ApiError(
      response.status,
      payload?.error?.code ?? '',
      payload?.error?.file_index ?? null,
      response.headers.get('X-Request-Id') ?? payload?.request_id ?? null,
      Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : 0,
    );
  }

  async function json<T>(path: string, init?: RequestInit, notifyOn401?: boolean): Promise<T> {
    return (await send(path, init, notifyOn401)).json();
  }

  return {
    openLive(mode: Mode) {
      const url = new URL('/api/v1/live', location.href);
      url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const socket = new WebSocket(url);
      socket.onopen = () => socket.send(JSON.stringify({ token, consent_confirmed: true, mode }));
      socket.addEventListener('close', event => {
        if (event.code === 4401) onUnauthorized();
      });
      return socket;
    },
    gallery: (signal?: AbortSignal, notifyOn401?: boolean) => json<Gallery>('/gallery', { signal }, notifyOn401),
    people(q: string, cursor: string | null, signal?: AbortSignal) {
      const params = new URLSearchParams({ limit: '20' });
      if (q) params.set('q', q);
      if (cursor) params.set('cursor', cursor);
      return json<PersonPage>(`/people?${params}`, { signal });
    },
    person: (id: string, signal?: AbortSignal) => json<PersonDetail>(`/people/${id}`, { signal }),
    async photo(id: string, photoId: string, signal?: AbortSignal) {
      return (await send(`/people/${id}/photos/${photoId}`, { signal })).blob();
    },
    inspect(file: File, signal: AbortSignal) {
      const body = new FormData();
      body.append('image', file);
      body.append('consent_confirmed', 'true');
      return json<Inspection>('/photos/inspect', { method: 'POST', body, signal });
    },
    save(id: string | null, name: string, files: File[], key: string, signal: AbortSignal) {
      const body = new FormData();
      if (!id) body.append('display_name', name);
      for (const file of files) body.append('photos', file);
      body.append('consent_confirmed', 'true');
      body.append('same_person_confirmed', 'true');
      return json<WriteResult>(id ? `/people/${id}/photos` : '/people', {
        method: 'POST', headers: { 'Idempotency-Key': key }, body, signal,
      });
    },
    async delete(id: string, photoId: string | null, signal: AbortSignal) {
      await send(photoId ? `/people/${id}/photos/${photoId}` : `/people/${id}`, { method: 'DELETE', signal });
    },
    attempt(mode: Mode, personId: string | null, frames: Blob[], signal: AbortSignal) {
      const body = new FormData();
      for (const [index, frame] of frames.entries()) body.append('frames', frame, `frame-${index + 1}.jpg`);
      body.append('consent_confirmed', 'true');
      if (mode === 'verify' && personId) body.append('person_id', personId);
      return json<Attempt>(`/${mode}`, { method: 'POST', body, signal });
    },
  };
}

export type Api = ReturnType<typeof createApi>;

export function formatDate(date: string) {
  return new Intl.DateTimeFormat('en', { dateStyle: 'medium' }).format(new Date(date));
}
