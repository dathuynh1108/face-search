import { useLayoutEffect, useState, type RefObject } from 'react';
import { ScanFace } from 'lucide-react';
import { explainCode, type Api, type LiveFace, type LiveFrame, type Mode } from './api';
import { CandidateCard } from './candidate';
import { captureJpeg } from './capture';

type Preview = RefObject<HTMLVideoElement | null>;
const expiryMs = 750;

export function useLiveCamera(api: Api, video: Preview, frameNumber: RefObject<number>, enabled: boolean, mode: Mode, revision: number, fail: (message: string) => void) {
  const [frame, setFrame] = useState<LiveFrame | null>(null);

  useLayoutEffect(() => {
    setFrame(null);
    const preview = video.current;
    if (!enabled || !preview) return;
    const controller = new AbortController();
    const { signal } = controller;
    const canvas = document.createElement('canvas');
    const socket = api.openLive(mode);
    let next = 0;
    let expiry = 0;
    let watchdog = 0;
    let sentAt = 0;
    let lastFrame = 0;

    function stop() {
      controller.abort();
      window.clearTimeout(next);
      window.clearTimeout(expiry);
      window.clearTimeout(watchdog);
      socket.close();
    }
    function error(message: string) {
      if (signal.aborted) return;
      stop();
      fail(message);
    }
    function checkConnection() {
      window.clearTimeout(watchdog);
      watchdog = window.setTimeout(() => error('Live identification timed out. Start the camera again.'), 5000);
    }

    async function capture() {
      if (signal.aborted || !preview || socket.readyState !== WebSocket.OPEN) return;
      if (preview.readyState < 2 || !preview.videoWidth || !preview.videoHeight || frameNumber.current === lastFrame) {
        next = window.setTimeout(capture, 30);
        return;
      }
      lastFrame = frameNumber.current;
      sentAt = performance.now();
      try {
        const jpeg = await captureJpeg(preview, canvas, signal);
        if (!signal.aborted && socket.readyState === WebSocket.OPEN) socket.send(jpeg);
      } catch {
        error('Could not capture a live frame. Start the camera again.');
      }
    }

    checkConnection();
    socket.onclose = event => error(event.reason ? explainCode(event.reason) : 'Live connection closed. Start the camera again.');
    socket.onmessage = event => {
      if (signal.aborted) return;
      checkConnection();
      try {
        const message: LiveFrame | { ready: true } = JSON.parse(event.data);
        if ('ready' in message && message.ready) {
          void capture();
          return;
        }
        if (!('faces' in message) || !Array.isArray(message.faces)) throw new Error();
        const age = performance.now() - sentAt;
        window.clearTimeout(expiry);
        if (age < expiryMs) {
          setFrame(message);
          expiry = window.setTimeout(() => setFrame(null), expiryMs - age);
        } else {
          setFrame(null);
        }
        // Backpressure comes from the reply. Never queue video behind a slow GPU.
        next = window.setTimeout(capture, Math.max(0, 100 - age));
      } catch {
        error('The live service returned an invalid result.');
      }
    };
    return stop;
  }, [api, video, frameNumber, enabled, mode, revision, fail]);

  return frame;
}

function label(face: LiveFace) {
  if (face.status === 'match' && face.candidate) return face.candidate.display_name;
  if (face.status === 'checking') return 'Checking…';
  if (face.status === 'quality') {
    switch (face.reason) {
      case 'FACE_TOO_SMALL': return 'Move closer';
      case 'EXCESSIVE_YAW': return 'Face the camera';
      case 'EXCESSIVE_PITCH': return 'Level your chin';
      case 'TILTED_FACE': return 'Keep head upright';
      case 'TOO_DARK': return 'Too dark';
      case 'TOO_BRIGHT': return 'Too bright';
      case 'BLURRY': return 'Hold still';
      default: return 'Adjust pose';
    }
  }
  if (face.status === 'unavailable' || face.status === 'detected') return 'Face detected';
  return 'Unknown';
}

export function LiveOverlay({ video, frame }: { video: Preview; frame: LiveFrame | null }) {
  const [size, setSize] = useState({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const element = video.current;
    if (!element) return;
    function measure() {
      if (!element?.videoWidth || !element.videoHeight) return;
      const scale = Math.min(element.clientWidth / element.videoWidth, element.clientHeight / element.videoHeight);
      setSize({ width: element.videoWidth * scale, height: element.videoHeight * scale });
    }
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    element.addEventListener('resize', measure);
    measure();
    return () => {
      observer.disconnect();
      element.removeEventListener('resize', measure);
    };
  }, [video]);

  return <div className="live-overlay" style={size} aria-hidden="true">
    {frame?.faces.map(face => {
      // Only the video is mirrored. Overlay coordinates follow the contained image.
      const [x, y, w, h] = face.box;
      const left = (1 - x - w) * size.width;
      const top = y * size.height;
      const width = w * size.width;
      const alignRight = left + width / 2 > size.width / 2;
      const room = alignRight ? left + width : size.width - left;
      return <div className={'face-box ' + face.status} data-track={face.track_id} key={face.track_id}
        style={{ left, top, width, height: h * size.height }}>
        <span className="face-tag" style={{
          [alignRight ? 'right' : 'left']: 0, maxWidth: Math.max(1, room - 4),
          ...(top >= 32 ? { bottom: '100%' } : { top: 0 }),
        }}>{label(face)}</span>
      </div>;
    })}
  </div>;
}

export function LivePanel({ frame, api, openProfile, missing }: {
  frame: LiveFrame | null; api: Api; openProfile: (id: string) => void; missing: () => void;
}) {
  const faces = [...(frame?.faces ?? [])].sort((a, b) => a.track_id - b.track_id);
  return <aside className="result-panel" aria-label="Live results">
    <header className="result-heading"><h2>In frame</h2><span className="muted">{faces.length} {faces.length === 1 ? 'face' : 'faces'}</span></header>
    <div className="result-body" aria-live="polite">
      {!faces.length && <div className="result-empty">
        <ScanFace size={54} strokeWidth={1.35} className="muted" />
        <h3>{frame ? 'No face detected' : 'Looking for faces…'}</h3>
        <p>Look toward the camera in even light.</p>
      </div>}
      {faces.map(face => (
        <div key={face.track_id}>
          {face.status === 'match' && face.candidate
            ? <CandidateCard candidate={face.candidate} api={api} open={() => openProfile(face.candidate!.person_id)} missing={missing} />
            : <div className="candidate live-person">
                <ScanFace size={24} aria-hidden="true" />
                <div className="person-summary"><strong>{label(face)}</strong>
                  {face.reason && <span className="muted">{explainCode(face.reason)}</span>}
                </div>
              </div>}
        </div>
      ))}
    </div>
  </aside>;
}
