function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function supportedMimeType() {
  const candidates = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
  ];
  return candidates.find((type) => window.MediaRecorder?.isTypeSupported(type)) || "";
}

export async function recordCanvasWebM({
  canvas,
  filename,
  durationSeconds,
  onProgress = () => {},
}) {
  if (!canvas?.captureStream || !window.MediaRecorder) {
    throw new Error("이 브라우저는 Canvas WebM 녹화를 지원하지 않습니다.");
  }
  if (canvas.width !== 1920 || canvas.height !== 1080) {
    throw new Error(`영상 캔버스가 1920×1080이 아닙니다: ${canvas.width}×${canvas.height}`);
  }
  const stream = canvas.captureStream(30);
  const mimeType = supportedMimeType();
  const recorder = new MediaRecorder(stream, {
    mimeType,
    videoBitsPerSecond: 9_000_000,
  });
  const chunks = [];
  recorder.addEventListener("dataavailable", (event) => {
    if (event.data?.size) chunks.push(event.data);
  });
  const completed = new Promise((resolve, reject) => {
    recorder.addEventListener("stop", () => {
      const blob = new Blob(chunks, { type: mimeType || "video/webm" });
      if (!blob.size) {
        reject(new Error("녹화된 영상 데이터가 비어 있습니다."));
        return;
      }
      downloadBlob(blob, filename);
      resolve({
        filename,
        bytes: blob.size,
        width: canvas.width,
        height: canvas.height,
        fps: 30,
        mimeType: blob.type,
      });
    });
    recorder.addEventListener("error", (event) => {
      reject(event.error || new Error("영상 저장 중 오류가 발생했습니다."));
    });
  });
  recorder.start(250);
  const started = performance.now();
  const durationMs = Math.min(15, Math.max(4, durationSeconds || 8)) * 1000;
  const timer = window.setInterval(() => {
    const progress = Math.min(1, (performance.now() - started) / durationMs);
    onProgress(progress);
  }, 100);
  await new Promise((resolve) => window.setTimeout(resolve, durationMs));
  window.clearInterval(timer);
  recorder.stop();
  stream.getTracks().forEach((track) => track.stop());
  return completed;
}

export function exportCanvasPng(canvas, filename) {
  return new Promise((resolve, reject) => {
    if (!canvas || canvas.width !== 1920 || canvas.height !== 1080) {
      reject(new Error("PNG 출력 캔버스는 1920×1080이어야 합니다."));
      return;
    }
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("PNG 프레임을 생성하지 못했습니다."));
        return;
      }
      downloadBlob(blob, filename);
      resolve({
        filename,
        bytes: blob.size,
        width: canvas.width,
        height: canvas.height,
      });
    }, "image/png");
  });
}
