import { useCallback, useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react';
import { VideoOff, IdCard, ScanFace, Search, ShieldCheck, Users, Video, X } from 'lucide-react';
import { ApiError, explainCode, explainError, type Api, type Attempt, type Gallery, type Mode, type PersonSummary } from './api';
import { CandidateCard } from './candidate';
import { captureJpeg, CaptureError, watchFrames } from './capture';
import { LiveOverlay, LivePanel, useLiveCamera } from './live';
import { Dialog, Message, PeopleList, Photo } from './shared';

const options = [
  { mode: 'search', label: 'Find candidates', action: 'Search', icon: Search },
  { mode: 'identify', label: 'Identify', action: 'Identify', icon: ScanFace },
  { mode: 'verify', label: 'Verify 1:1', action: 'Verify', icon: Users },
] as const;

function cameraError(error: unknown) {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') return 'Camera permission was denied. Allow camera access in your browser and try again.';
    if (error.name === 'NotFoundError') return 'No camera was found. Connect a webcam and try again.';
    if (error.name === 'NotReadableError' || error.name === 'AbortError') return 'The camera is busy or could not be started. Close other apps using it and try again.';
  }
  return 'The camera could not be started. Check the device and use localhost or HTTPS.';
}

async function captureFrames(video: HTMLVideoElement, frame: () => number, signal: AbortSignal, progress: (count: number) => void) {
  const frames: Blob[] = [];
  const started = performance.now();
  let lastFrame = 0;
  const canvas = document.createElement('canvas');

  for (let index = 0; index < 3; index += 1) {
    progress(index + 1);
    while (
      performance.now() - started < index * 250 ||
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      frame() <= lastFrame
    ) {
      signal.throwIfAborted();
      if (performance.now() - started >= 2000) throw new CaptureError('The camera stopped sending frames. Start the camera again.');
      await new Promise<void>(resolve => window.setTimeout(resolve, 16));
    }
    signal.throwIfAborted();
    if (performance.now() - started >= 2000 || !video.videoWidth || !video.videoHeight) {
      throw new CaptureError('The camera did not provide enough usable frames. Try again.');
    }
    lastFrame = frame();
    frames.push(await captureJpeg(video, canvas, signal));
  }
  return frames;
}

function Result({ result, progress, api, missing, openProfile, clear, onAdd }: {
  result: Attempt | null; progress: string; api: Api; missing: () => void; openProfile: (id: string) => void; clear: () => void; onAdd: () => void;
}) {
  return (
    <aside className="result-panel" aria-label="Latest result">
      <header className="result-heading"><h2>Latest result</h2>
        {result && <button className="icon-button" aria-label="Clear result" title="Clear result" onClick={clear}><X size={19} /></button>}
      </header>
      <div className="result-body" aria-live="polite" aria-atomic="true">
        {!result && <div className="result-empty">
          {progress ? <><span className="spinner" /><strong>{progress}</strong></> : <>
            <div className="result-emblem" aria-hidden="true"><IdCard size={64} strokeWidth={1.3} /><Search size={30} strokeWidth={1.5} /></div>
            <h3>No result yet</h3><p>Run a search to see a result here.</p>
          </>}
        </div>}
        {result?.status === 'retry' && <Message error>{result.reason === 'MULTIPLE_FACES'
          ? 'More than one person is in frame. Move the others out of view and try again.'
          : explainCode(result.reason)}</Message>}
        {result?.status === 'empty' && <><h3>The gallery has no photos yet</h3><button className="button secondary" onClick={onAdd}>Add photos</button></>}
        {result?.status === 'unknown' && <><h3>No match found</h3><p className="muted">You can try another capture.</p></>}
        {result?.status === 'results' && (
          <><h3>{result.candidates.length ? 'Candidates for review' : 'No candidates found'}</h3>
            {result.candidates.map(candidate => <CandidateCard key={candidate.person_id} candidate={candidate} api={api}
              missing={missing} open={() => openProfile(candidate.person_id)} />)}
          </>
        )}
        {result?.status === 'match' && (
          <><div className="result-label">Possible match</div>
            <CandidateCard candidate={result.candidate} api={api} missing={missing} open={() => openProfile(result.candidate.person_id)} />
            <p className="muted">{result.accepted_frames}/3 frames agree</p>
            <details className="technical"><summary>Technical details</summary><p>Cosine score {result.candidate.score}</p></details></>
        )}
        {(result?.status === 'face_match' || result?.status === 'no_match') && <>
          <h3>{result.status === 'face_match' ? 'Face match' : 'Face does not match'}</h3>
          <p className="muted">{result.accepted_frames}/3 frames passed quality checks.</p>
        </>}
      </div>
    </aside>
  );
}

export type CameraHandle = { stop: () => void };

export function Camera({ api, gallery, revision, openProfile, onAdd, refresh, handle, initialPerson, selectVerify }: {
  api: Api; gallery: Gallery | null; revision: number; openProfile: (id: string) => void; onAdd: () => void;
  refresh: () => void; handle: Ref<CameraHandle>; initialPerson: PersonSummary | null; selectVerify: () => void;
}) {
  const [mode, setMode] = useState<Mode>(initialPerson ? 'verify' : 'identify');
  const [target, setTarget] = useState(initialPerson);
  const [picker, setPicker] = useState(false);
  const [consenting, setConsenting] = useState(false);
  const [continuous, setContinuous] = useState(true);
  const [consent, setConsent] = useState(false);
  const [camera, setCamera] = useState<'off' | 'starting' | 'live'>('off');
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const [result, setResult] = useState<Attempt | null>(null);
  const [cooldown, setCooldown] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const frameNumber = useRef(0);
  const stopWatching = useRef<(() => void) | null>(null);
  const operation = useRef<AbortController | null>(null);
  const session = useRef(0);
  const idleTimer = useRef(0);
  const resultTimer = useRef(0);
  const cooldownTimer = useRef(0);
  const active = useRef(true);
  const modeOption = options.find(option => option.mode === mode)!;

  const clear = useCallback(() => {
    window.clearTimeout(resultTimer.current);
    setResult(null);
  }, []);

  const release = useCallback(() => {
    session.current += 1;
    operation.current?.abort();
    operation.current = null;
    window.clearTimeout(idleTimer.current);
    window.clearTimeout(resultTimer.current);
    stopWatching.current?.();
    stopWatching.current = null;
    frameNumber.current = 0;
    const tracks = stream.current?.getTracks();
    stream.current = null;
    tracks?.forEach(track => track.stop());
    if (video.current) video.current.srcObject = null;
  }, []);

  const stop = useCallback(() => {
    release();
    setCamera('off');
    setProgress('');
    setError('');
    setConsenting(false);
    setConsent(false);
    clear();
  }, [clear, release]);
  useImperativeHandle(handle, () => ({ stop }), [stop]);

  const automatic = mode === 'identify' && continuous;
  const live = camera === 'live' && continuous;
  const liveError = useCallback((message: string) => {
    stop();
    setError(message);
  }, [stop]);
  const frame = useLiveCamera(api, video, frameNumber, live, mode, revision, liveError);

  useEffect(() => {
    active.current = true;
    // Fast Refresh preserves React state while effect cleanup detaches the camera.
    if (!stream.current) stop();
    function visibility() { if (document.hidden) stop(); }
    document.addEventListener('visibilitychange', visibility);
    return () => {
      active.current = false;
      document.removeEventListener('visibilitychange', visibility);
      window.clearTimeout(cooldownTimer.current);
      release();
    };
  }, [release, stop]);

  useEffect(() => {
    clear();
    operation.current?.abort();
    setProgress('');
  }, [revision, clear]);

  function resetIdle() {
    window.clearTimeout(idleTimer.current);
    idleTimer.current = window.setTimeout(stop, 60_000);
  }

  function chooseMode(next: Mode) {
    if (next === mode) return;
    stop();
    setContinuous(true);
    if (next !== 'verify') setTarget(null);
    setMode(next);
  }

  async function startCamera() {
    if (!consent) return;
    setConsenting(false);
    setError('');
    setCamera('starting');
    const current = ++session.current;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error();
      const media = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
      if (!active.current || current !== session.current || !video.current) {
        media.getTracks().forEach(track => track.stop());
        return;
      }
      stream.current = media;
      video.current.srcObject = media;
      for (const track of media.getVideoTracks()) {
        track.addEventListener('ended', () => {
          if (stream.current !== media) return;
          stop();
          setError('The camera disconnected. Reconnect it and start the camera again.');
        }, { once: true });
      }
      const track = media.getVideoTracks()[0];
      if (!track) throw new Error('No video track');
      stopWatching.current = watchFrames(video.current, track, () => {
        if (current !== session.current) return;
        if (++frameNumber.current === 1) {
          setCamera('live');
          if (!continuous) resetIdle();
        }
      }, () => {
        if (current === session.current) liveError('No camera frames received. Check the camera connection and start it again.');
      });
      await video.current.play();
    } catch (error) {
      if (!active.current || current !== session.current) return;
      stop();
      setError(cameraError(error));
    }
  }

  async function attempt() {
    if (!video.current?.srcObject || !frameNumber.current || video.current.paused) {
      liveError('The camera disconnected. Start it again.');
      return;
    }
    if (camera !== 'live' || operation.current || cooldown ||
      gallery?.modes[mode].state !== 'ready' || (mode === 'verify' && !target)) return;
    clear();
    setError('');
    if (!continuous) resetIdle();
    const current = session.current;
    const controller = new AbortController();
    operation.current = controller;
    let timeout = 0;
    let timedOut = false;
    try {
      const frames = await captureFrames(video.current, () => frameNumber.current, controller.signal, frame => setProgress(`Capturing frame ${frame} of 3`));
      setProgress(mode === 'verify' ? 'Verifying…' : 'Searching…');
      timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 5000);
      const response = await api.attempt(mode, target?.person_id ?? null, frames, controller.signal);
      if (current !== session.current || controller.signal.aborted) return;
      setResult(response);
      resultTimer.current = window.setTimeout(clear, 15_000);
    } catch (error) {
      if (current !== session.current || (controller.signal.aborted && !timedOut)) return;
      if (error instanceof CaptureError) {
        liveError(error.message);
        return;
      }
      if (error instanceof ApiError && error.status === 429 && error.retryAfter > 0) {
        setCooldown(true);
        window.clearTimeout(cooldownTimer.current);
        cooldownTimer.current = window.setTimeout(() => setCooldown(false), error.retryAfter * 1000);
      }
      if (error instanceof ApiError && [404, 409].includes(error.status)) {
        if (mode === 'verify' && error.status === 404) { setTarget(null); selectVerify(); }
        refresh();
      }
      setError(timedOut ? 'The request timed out. Capture again when ready.' :
        explainError(error));
    } finally {
      window.clearTimeout(timeout);
      if (operation.current === controller) {
        operation.current = null;
        if (current === session.current) setProgress('');
      }
    }
  }

  const availability = gallery?.modes[mode].state;
  const disabledReason = availability === 'empty' ? 'The gallery has no photos yet.' :
    availability === 'uncalibrated' ? 'This mode has not been calibrated for the current gallery.' :
    availability === 'unavailable' ? 'This mode is currently unavailable.' : '';

  return (
    <>
      <h1>Camera search</h1>
      <div className="segmented" role="group" aria-label="Search mode">
        {options.map(({ mode: value, label, icon: Icon }) => (
          <button key={value} type="button" aria-pressed={value === mode} onClick={() => chooseMode(value)}>
            <Icon aria-hidden="true" size={24} /><span>{label}</span>
          </button>
        ))}
      </div>
      {mode === 'verify' && <div className="verify-target">
        {target && <Photo api={api} personId={target.person_id} photoId={target.cover_photo_id} onMissing={() => { stop(); setTarget(null); refresh(); }} />}
        <div className="person-summary">{target
          ? <><strong>Verifying against {target.display_name}</strong><span className="short-id muted">{target.person_id.slice(0, 8)}</span></>
          : <strong>Choose a profile to verify</strong>}
          <span className="muted">The operator added the reference photo. This check does not verify identity documents or liveness.</span>
        </div>
        <button className="button secondary small" onClick={() => { stop(); setPicker(true); }}>{target ? 'Change profile' : 'Choose profile'}</button>
      </div>}
      <div className="camera-grid">
        <section className="camera-area" aria-label="Webcam">
          <div className={`viewport is-${camera}`}>
            <video ref={video} className="preview" muted autoPlay playsInline aria-label="Local camera preview" />
            {live ? <LiveOverlay video={video} frame={frame} /> :
              <div className="viewfinder" aria-hidden="true"><i /><i /><i /><i /></div>}
            {camera !== 'live' && <div className="camera-placeholder">
              <VideoOff size={74} strokeWidth={1.55} aria-hidden="true" />
              <h2>{camera === 'starting' ? 'Starting camera…' : 'Camera is off'}</h2>
              {camera === 'starting' ? <button className="button light" onClick={stop}>Stop camera</button> :
                <button className="button light" onClick={() => { setConsenting(true); setConsent(false); }}><Video size={24} /> Start camera</button>}
            </div>}
            {camera === 'live' && !live && <span className="live-label"><i /> Live preview</span>}
          </div>
          {camera === 'live' && <div className="camera-actions">
            {!automatic && <button className="button primary" onClick={attempt} disabled={!!progress || cooldown || availability !== 'ready' || (mode === 'verify' && !target)}>
              <modeOption.icon size={20} /> {modeOption.action}
            </button>}
            <button className="button secondary" onClick={stop}><VideoOff size={20} /> Stop camera</button>
            {live && <span className="live-label"><i /> {mode === 'verify' ? 'Live detection' : 'Live identification'}</span>}
            <span className="muted">{live && mode !== 'verify' ? 'Names appear after three consistent frames.' : 'One person in frame'}</span>
          </div>}
          <p className="privacy-note"><ShieldCheck size={23} aria-hidden="true" /> {continuous
            ? 'Frames are processed locally while the camera is on. Video is not saved.'
            : 'Each attempt sends 3 frames. Video is not saved.'}</p>
          {gallery?.modes[mode].policy_kind === 'experimental' &&
            <p className="experimental-note">Experimental thresholds. Review every result before acting.</p>}
          {error && <Message error>{error}</Message>}
          {disabledReason && <Message>{disabledReason} {availability === 'empty' && <button className="text-button" onClick={onAdd}>Add photos</button>}</Message>}
        </section>
        {live && mode !== 'verify' && !result && !progress ? <LivePanel frame={frame} api={api} openProfile={openProfile} missing={refresh} /> :
          <Result result={result} progress={progress} api={api} clear={clear} onAdd={onAdd} openProfile={openProfile}
          missing={() => { clear(); setError('This result is no longer available.'); refresh(); }} />}
      </div>
      {consenting && <Dialog title="Start camera" close={() => setConsenting(false)}>
        <div className="capture-choice" role="radiogroup" aria-label="Capture mode">
          <label><input type="radio" name="capture" checked={continuous} onChange={() => { setContinuous(true); setConsent(false); }} /> {mode === 'verify' ? 'Live face boxes' : 'Live identification'}</label>
          <label><input type="radio" name="capture" checked={!continuous} onChange={() => { setContinuous(false); setConsent(false); }} /> Single capture</label>
        </div>
        {continuous ? <p>{mode === 'verify'
          ? 'The camera sends frames for face detection only. Select Verify to check the chosen profile.'
          : 'The camera sends frames to the local server and labels faces until you stop it or leave this view.'} Video is not saved.</p>
          : <p>The camera is used for {modeOption.label.toLowerCase()}. Each attempt sends three frames. Video is not saved.</p>}
        <label className="checkbox"><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} />
          {continuous && mode !== 'verify' ? 'I have permission from everyone in view to use live identification.' : 'I have permission to use the webcam for this attempt.'}</label>
        <div className="dialog-actions">
          <button className="button secondary" onClick={() => setConsenting(false)}>Cancel</button>
          <button className="button primary" disabled={!consent} onClick={startCamera}><Video size={18} /> Start camera</button>
        </div>
      </Dialog>}
      {picker && <Dialog title="Choose a profile to verify" close={() => setPicker(false)}>
        <PeopleList api={api} revision={revision} compact choose={person => { setTarget(person); setPicker(false); }} />
      </Dialog>}
    </>
  );
}
