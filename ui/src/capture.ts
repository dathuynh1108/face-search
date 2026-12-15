export class CaptureError extends Error {}

export async function captureJpeg(video: HTMLVideoElement, canvas: HTMLCanvasElement, signal: AbortSignal) {
  const context = canvas.getContext('2d');
  if (!context) throw new CaptureError('The browser could not capture camera frames.');
  const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  let frame: Blob | null = null;
  for (const quality of [0.85, 0.7, 0.5]) {
    frame = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', quality));
    signal.throwIfAborted();
    if (frame && frame.size <= 1024 * 1024) break;
  }
  if (!frame || frame.size > 1024 * 1024) throw new CaptureError('A camera frame was too large. Try another capture.');
  return frame;
}

// Count presented frames rather than assuming play() means pixels are arriving.
// The fallback covers engines without video frame callbacks.
export function watchFrames(
  video: HTMLVideoElement,
  track: MediaStreamTrack,
  onFrame: () => void,
  onStall: () => void,
) {
  let callback = 0;
  let timer = 0;
  let previous = -1;
  let active = true;
  const native = typeof video.requestVideoFrameCallback === 'function';
  function tick() {
    if (!active) return;
    if (!video.paused && video.videoWidth && video.videoHeight && video.readyState >= 2 &&
      track.readyState === 'live' && !track.muted && (native || previous !== video.currentTime)) {
      previous = video.currentTime;
      window.clearTimeout(timer);
      timer = window.setTimeout(onStall, 2500);
      onFrame();
    }
    callback = native ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  }
  timer = window.setTimeout(onStall, 5000);
  callback = native ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  return () => {
    active = false;
    window.clearTimeout(timer);
    if (native) video.cancelVideoFrameCallback(callback);
    else cancelAnimationFrame(callback);
  };
}
