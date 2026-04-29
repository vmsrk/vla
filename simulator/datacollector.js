import * as THREE from 'three';

// Continuous-action data collector with language intent support.
//
// Each sample: { timestamp, image (base64 jpeg 128x128),
//   action: {vx, vy, omega}, language_id, language_text }
//
// For the figure-8 experiment there are two intents:
//   0 = "Turn left at the fork"
//   1 = "Turn right at the fork"

const CAPTURE_W = 128;
const CAPTURE_H = 128;
const CAPTURE_INTERVAL_MS = 100;  // 10 Hz

const MOTION_EPS_LIN   = 0.05;
const MOTION_EPS_OMEGA = 0.05;
const FORWARD_KEEP_EVERY = 5;  // less aggressive than exp1 — we need center
                               // divider "go straight" samples for both intents

const DEFAULT_INTENT_LABELS = ['turn_left', 'turn_right'];
const DEFAULT_INTENT_TEXTS  = ['Turn left at the fork', 'Turn right at the fork'];

export class ContinuousDataCollector {
  constructor(renderer, scene, fpCamera) {
    this.renderer = renderer;
    this.scene = scene;
    this.fpCamera = fpCamera;
    this.intentLabels = [...DEFAULT_INTENT_LABELS];
    this.intentTexts  = [...DEFAULT_INTENT_TEXTS];

    this.renderTarget = new THREE.WebGLRenderTarget(CAPTURE_W, CAPTURE_H, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      colorSpace: THREE.SRGBColorSpace,
    });
    this.renderTarget.texture.colorSpace = THREE.SRGBColorSpace;
    this.pixels = new Uint8Array(CAPTURE_W * CAPTURE_H * 4);

    this.offCanvas = document.createElement('canvas');
    this.offCanvas.width  = CAPTURE_W;
    this.offCanvas.height = CAPTURE_H;
    this.offCtx = this.offCanvas.getContext('2d', { willReadFrequently: true });
    this.imageData = this.offCtx.createImageData(CAPTURE_W, CAPTURE_H);
    this.rowBytes = CAPTURE_W * 4;

    this.recording = false;
    this.samples = [];
    this.lastCaptureTime = 0;
    this.captureIntervalMs = CAPTURE_INTERVAL_MS;
    this.forwardStepCount = 0;
    this.lastRenderFrameId = -1;
  }

  startRecording() {
    this.recording = true;
    this.lastCaptureTime = 0;
    this.forwardStepCount = 0;
  }

  stopRecording() { this.recording = false; }
  clearData() { this.samples = []; this.forwardStepCount = 0; }
  get sampleCount() { return this.samples.length; }

  setIntentLabels(labels, texts) {
    this.intentLabels = [...labels];
    this.intentTexts  = [...texts];
  }

  _renderToPixels(frameId) {
    if (frameId !== undefined && frameId === this.lastRenderFrameId) return;
    const prev = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.renderTarget);
    this.renderer.render(this.scene, this.fpCamera);
    this.renderer.setRenderTarget(prev);
    this.renderer.readRenderTargetPixels(
      this.renderTarget, 0, 0, CAPTURE_W, CAPTURE_H, this.pixels
    );
    if (frameId !== undefined) this.lastRenderFrameId = frameId;
  }

  pixelsToTensor() {
    const plane = CAPTURE_H * CAPTURE_W;
    const out = new Float32Array(3 * plane);
    const inv = 1 / 255;
    const px = this.pixels;
    for (let y = 0; y < CAPTURE_H; y++) {
      const srcRowStart = (CAPTURE_H - 1 - y) * CAPTURE_W * 4;
      const dstRowStart = y * CAPTURE_W;
      for (let x = 0; x < CAPTURE_W; x++) {
        const s = srcRowStart + x * 4;
        const d = dstRowStart + x;
        out[d]             = px[s]     * inv;
        out[plane + d]     = px[s + 1] * inv;
        out[2 * plane + d] = px[s + 2] * inv;
      }
    }
    return out;
  }

  captureTensor() {
    this._renderToPixels();
    return this.pixelsToTensor();
  }

  capture(timestamp, carState, languageId, frameId) {
    if (!this.recording) return false;
    if (timestamp - this.lastCaptureTime < this.captureIntervalMs) return false;

    const movingFwdBack = Math.abs(carState.vx)    > MOTION_EPS_LIN;
    const movingStrafe  = Math.abs(carState.vy)    > MOTION_EPS_LIN;
    const movingYaw     = Math.abs(carState.omega) > MOTION_EPS_OMEGA;
    if (!movingFwdBack && !movingStrafe && !movingYaw) {
      this.lastCaptureTime = timestamp;
      return false;
    }
    const pureForward = carState.vx > MOTION_EPS_LIN && !movingStrafe && !movingYaw;
    if (pureForward) {
      const keep = (this.forwardStepCount % FORWARD_KEEP_EVERY) === 0;
      this.forwardStepCount++;
      if (!keep) { this.lastCaptureTime = timestamp; return false; }
    }

    this.lastCaptureTime = timestamp;
    this._renderToPixels(frameId);

    const dst = this.imageData.data;
    const rowBytes = this.rowBytes;
    for (let y = 0; y < CAPTURE_H; y++) {
      const srcStart = (CAPTURE_H - 1 - y) * rowBytes;
      dst.set(this.pixels.subarray(srcStart, srcStart + rowBytes), y * rowBytes);
    }
    this.offCtx.putImageData(this.imageData, 0, 0);
    const imageBase64 = this.offCanvas.toDataURL('image/jpeg', 0.85);

    this.samples.push({
      timestamp,
      image: imageBase64,
      language_id: languageId,
      language_text: this.intentTexts[languageId] || 'unknown',
      action: { vx: carState.vx, vy: carState.vy, omega: carState.omega },
      pose: {
        x: carState.position.x,
        z: carState.position.z,
        heading: carState.heading,
      },
    });
    return true;
  }

  downloadDataset() {
    if (this.samples.length === 0) return;
    const dataset = {
      metadata: {
        format: 'mecanum_continuous_v1',
        image_width: CAPTURE_W,
        image_height: CAPTURE_H,
        action_dim: 3,
        action_keys: ['vx', 'vy', 'omega'],
        action_units: 'm/s, m/s, rad/s',
        capture_rate_hz: 1000 / this.captureIntervalMs,
        num_intents: this.intentLabels.length,
        intent_labels: this.intentLabels,
        intent_texts:  this.intentTexts,
        num_samples: this.samples.length,
        created: new Date().toISOString(),
      },
      samples: this.samples,
    };
    const blob = new Blob([JSON.stringify(dataset)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `figure8_dataset_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }
}

export const CAPTURE_DIMS = { W: CAPTURE_W, H: CAPTURE_H };
