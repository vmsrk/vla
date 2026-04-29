import * as THREE from 'three';
import { Figure8Env } from './env.js';
import { MecanumCar, ACTION_LIMITS } from './car.js';
import { ContinuousDataCollector, CAPTURE_DIMS } from './datacollector.js';
import { ContinuousInference } from './inference.js';

// ---------------------------------------------------------
// Scene + renderer
// ---------------------------------------------------------

const canvas = document.getElementById('viewport');
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: false,
  powerPreference: 'high-performance',
});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(1);
renderer.shadowMap.enabled = false;

const scene = new THREE.Scene();

const fov = 70;
const fpCamera = new THREE.PerspectiveCamera(fov, window.innerWidth / window.innerHeight, 0.05, 60);
const tpCamera = new THREE.PerspectiveCamera(fov, window.innerWidth / window.innerHeight, 0.05, 60);
let activeCamera = tpCamera;
let cameraMode = 'tp';

// ---------------------------------------------------------
// World, car, collector, inference
// ---------------------------------------------------------

const env = new Figure8Env(scene);
const car = new MecanumCar(scene);
car.reset(env.getStartPosition(), env.getStartHeading());

const collector = new ContinuousDataCollector(renderer, scene, fpCamera);
const inference = new ContinuousInference();

// ---------------------------------------------------------
// Language intent state
// ---------------------------------------------------------

let currentLanguageId = 0; // 0 = left, 1 = right

// ---------------------------------------------------------
// State
// ---------------------------------------------------------

let mode = 'training';
let inferenceRunning = false;

const clock = new THREE.Clock();
let frameCount = 0;
let fpsTimer = 0;
let currentFps = 0;

// ---------------------------------------------------------
// DOM refs
// ---------------------------------------------------------

const els = {
  modeTabs: document.querySelectorAll('.tab'),
  trainingPanel: document.getElementById('training-panel'),
  inferencePanel: document.getElementById('inference-panel'),
  cameraLabel: document.getElementById('camera-label'),
  modeLabel: document.getElementById('mode-label'),

  statVx: document.getElementById('stat-vx'),
  statVy: document.getElementById('stat-vy'),
  statOmega: document.getElementById('stat-omega'),
  statSamples: document.getElementById('stat-samples'),
  statFps: document.getElementById('stat-fps'),

  btnRecord: document.getElementById('btn-record'),
  btnStop: document.getElementById('btn-stop'),
  btnDownload: document.getElementById('btn-download'),
  btnClear: document.getElementById('btn-clear'),
  recordingIndicator: document.getElementById('recording-indicator'),

  intentBtns: document.querySelectorAll('.intent-btn'),
  intentLabel: document.getElementById('intent-label'),

  modelUpload: document.getElementById('model-upload'),
  dropzone: document.getElementById('model-dropzone'),
  dropzoneText: document.getElementById('dropzone-text'),
  btnLoadLatest: document.getElementById('btn-load-latest'),
  serverUrl: document.getElementById('server-url'),
  btnConnectServer: document.getElementById('btn-connect-server'),
  btnStartInference: document.getElementById('btn-start-inference'),
  btnStopInference: document.getElementById('btn-stop-inference'),
  inferenceStatus: document.getElementById('inference-status'),
  predVx: document.getElementById('pred-vx'),
  predVy: document.getElementById('pred-vy'),
  predOmega: document.getElementById('pred-omega'),

  fpvContainer: document.getElementById('fpv-container'),
  fpvCanvas: document.getElementById('fpv-canvas'),

  btnShowArchitecture: document.getElementById('btn-show-architecture'),
  archModal: document.getElementById('arch-modal'),
  archModalClose: document.getElementById('arch-modal-close'),
  archModalBackdrop: document.getElementById('arch-modal-backdrop'),
};

const fpvCtx = els.fpvCanvas.getContext('2d', { willReadFrequently: true });
const fpvImageData = fpvCtx.createImageData(CAPTURE_DIMS.W, CAPTURE_DIMS.H);
const FPV_ROW_BYTES = CAPTURE_DIMS.W * 4;

// ---------------------------------------------------------
// Intent selection
// ---------------------------------------------------------

function setIntent(id) {
  currentLanguageId = id;
  // Clear ACT chunk queue when intent changes so stale actions don't execute
  if (inference.clearChunkQueue) inference.clearChunkQueue();
  els.intentBtns.forEach((btn) => {
    btn.classList.toggle('active', parseInt(btn.dataset.intent) === id);
  });
  if (els.intentLabel) {
    els.intentLabel.textContent = id === 0 ? 'Left' : 'Right';
  }
}

els.intentBtns.forEach((btn) => {
  btn.addEventListener('click', () => setIntent(parseInt(btn.dataset.intent)));
});

setIntent(0); // default to left

// ---------------------------------------------------------
// Architecture modal
// ---------------------------------------------------------

function openArchModal() { els.archModal.classList.remove('hidden'); }
function closeArchModal() { els.archModal.classList.add('hidden'); }

els.btnShowArchitecture.addEventListener('click', openArchModal);
els.archModalClose.addEventListener('click', closeArchModal);
els.archModalBackdrop.addEventListener('click', closeArchModal);

// ---------------------------------------------------------
// Mode switch
// ---------------------------------------------------------

function setMode(newMode) {
  mode = newMode;
  els.modeTabs.forEach((t) => t.classList.toggle('active', t.dataset.mode === newMode));
  if (newMode === 'training') {
    els.trainingPanel.classList.remove('hidden');
    els.inferencePanel.classList.add('hidden');
    els.modeLabel.textContent = 'Training';
    stopInference();
  } else {
    els.trainingPanel.classList.add('hidden');
    els.inferencePanel.classList.remove('hidden');
    els.modeLabel.textContent = 'Inference';
    if (collector.recording) stopRecording();
  }
}

els.modeTabs.forEach((tab) => {
  tab.addEventListener('click', () => setMode(tab.dataset.mode));
});

// ---------------------------------------------------------
// Recording
// ---------------------------------------------------------

function startRecording() {
  if (mode !== 'training') return;
  collector.startRecording();
  els.btnRecord.disabled = true;
  els.btnStop.disabled = false;
  els.btnDownload.disabled = true;
  els.recordingIndicator.classList.remove('hidden');
  els.fpvContainer.classList.remove('hidden');
}

function stopRecording() {
  collector.stopRecording();
  els.btnRecord.disabled = false;
  els.btnStop.disabled = true;
  els.recordingIndicator.classList.add('hidden');
  els.btnDownload.disabled = collector.sampleCount === 0;
}

function downloadDataset() {
  if (collector.sampleCount === 0) return;
  collector.downloadDataset();
}

function clearDataset() {
  collector.clearData();
  els.statSamples.textContent = '0';
  els.btnDownload.disabled = true;
}

els.btnRecord.addEventListener('click', startRecording);
els.btnStop.addEventListener('click', stopRecording);
els.btnDownload.addEventListener('click', downloadDataset);
els.btnClear.addEventListener('click', clearDataset);

// ---------------------------------------------------------
// Inference
// ---------------------------------------------------------

async function handleModelFile(file) {
  if (!file) return;
  els.dropzoneText.textContent = 'Loading model...';
  els.inferenceStatus.textContent = 'Loading model...';
  try {
    const info = await inference.loadJSONModel(file);
    els.inferenceStatus.textContent = `Model loaded (${info.type})`;
    els.dropzoneText.textContent = file.name;
    els.btnStartInference.disabled = false;
  } catch (err) {
    els.inferenceStatus.textContent = `Error: ${err.message}`;
    els.dropzoneText.textContent = 'Drop model.json here';
    els.btnStartInference.disabled = true;
  }
}

els.modelUpload.addEventListener('change', (e) => handleModelFile(e.target.files[0]));

async function loadLatestModel() {
  els.dropzoneText.textContent = 'Fetching latest model...';
  els.inferenceStatus.textContent = 'Fetching latest model...';
  try {
    const resp = await fetch(`latest_model.json?ts=${Date.now()}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const blob = await resp.blob();
    const file = new File([blob], 'latest_model.json', { type: 'application/json' });
    await handleModelFile(file);
  } catch (err) {
    els.dropzoneText.textContent = 'Drop model.json here';
    els.inferenceStatus.textContent = `Latest model error: ${err.message}`;
    els.btnStartInference.disabled = true;
  }
}

els.btnLoadLatest.addEventListener('click', loadLatestModel);

els.dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropzone.classList.add('drag-over');
});
els.dropzone.addEventListener('dragleave', () => els.dropzone.classList.remove('drag-over'));
els.dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropzone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.name.endsWith('.json')) handleModelFile(file);
});

els.btnConnectServer.addEventListener('click', async () => {
  const url = els.serverUrl.value.trim();
  if (!url) return;
  els.inferenceStatus.textContent = 'Connecting...';
  try {
    await inference.connectServer(url);
    els.inferenceStatus.textContent = 'Connected to server';
    els.btnStartInference.disabled = false;
  } catch (err) {
    els.inferenceStatus.textContent = `Server error: ${err.message}`;
    els.btnStartInference.disabled = true;
  }
});

els.btnStartInference.addEventListener('click', startInference);
els.btnStopInference.addEventListener('click', stopInference);

function startInference() {
  if (!inference.isLoaded) return;
  inferenceRunning = true;
  els.btnStartInference.disabled = true;
  els.btnStopInference.disabled = false;
  els.fpvContainer.classList.remove('hidden');
  els.inferenceStatus.textContent = 'Autopilot active';
  car.keys = { w: false, s: false, a: false, d: false, q: false, e: false, brake: false };
}

function stopInference() {
  inferenceRunning = false;
  els.btnStartInference.disabled = !inference.isLoaded;
  els.btnStopInference.disabled = true;
  els.inferenceStatus.textContent = inference.isLoaded ? 'Model loaded (stopped)' : 'No model loaded';
  car.clearAction();
}

// ---------------------------------------------------------
// Keyboard shortcuts
// ---------------------------------------------------------

window.addEventListener('keydown', (e) => {
  const tag = document.activeElement?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

  switch (e.code) {
    case 'KeyC':
      cameraMode = cameraMode === 'tp' ? 'fp' : 'tp';
      activeCamera = cameraMode === 'tp' ? tpCamera : fpCamera;
      els.cameraLabel.textContent = cameraMode === 'tp' ? 'Third Person (C)' : 'First Person (C)';
      break;
    case 'KeyB':
      if (mode === 'training') startRecording();
      break;
    case 'KeyN':
      if (mode === 'training' && collector.recording) stopRecording();
      break;
    case 'KeyJ':
      if (mode === 'training') downloadDataset();
      break;
    case 'KeyK':
      if (mode === 'training') clearDataset();
      break;
    case 'KeyM':
      setMode(mode === 'training' ? 'inference' : 'training');
      break;
    case 'KeyL':
      els.modelUpload.click();
      break;
    case 'KeyT':
      loadLatestModel();
      break;
    case 'KeyR':
      car.reset(env.getStartPosition(), env.getStartHeading());
      break;
    case 'Digit1':
      setIntent(0);
      break;
    case 'Digit2':
      setIntent(1);
      break;
    case 'Space':
      e.preventDefault();
      break;
    case 'Escape':
      if (!els.archModal.classList.contains('hidden')) closeArchModal();
      break;
  }
});

// ---------------------------------------------------------
// Resize
// ---------------------------------------------------------

window.addEventListener('resize', () => {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h);
  fpCamera.aspect = w / h; fpCamera.updateProjectionMatrix();
  tpCamera.aspect = w / h; tpCamera.updateProjectionMatrix();
});

// ---------------------------------------------------------
// FPV inset
// ---------------------------------------------------------

let fpvFrameCount = 0;
const FPV_RENDER_INTERVAL = 4;

function renderFPVInset(frameId) {
  if (els.fpvContainer.classList.contains('hidden')) return;
  fpvFrameCount++;
  if (fpvFrameCount < FPV_RENDER_INTERVAL) return;
  fpvFrameCount = 0;

  collector._renderToPixels(frameId);

  const S = CAPTURE_DIMS.W;
  const dst = fpvImageData.data;
  for (let y = 0; y < S; y++) {
    const srcStart = (S - 1 - y) * FPV_ROW_BYTES;
    dst.set(collector.pixels.subarray(srcStart, srcStart + FPV_ROW_BYTES), y * FPV_ROW_BYTES);
  }
  fpvCtx.putImageData(fpvImageData, 0, 0);
}

// ---------------------------------------------------------
// Inference step (throttled to 10 Hz)
// ---------------------------------------------------------

const serverCanvas = document.createElement('canvas');
serverCanvas.width = CAPTURE_DIMS.W; serverCanvas.height = CAPTURE_DIMS.H;
const serverCtx = serverCanvas.getContext('2d');
let lastServerSendTime = 0;

const INFERENCE_INTERVAL_MS = 100;
let lastInferenceTime = 0;

function captureBase64ForServer() {
  const S = CAPTURE_DIMS.W;
  const prev = renderer.getRenderTarget();
  renderer.setRenderTarget(collector.renderTarget);
  renderer.render(scene, fpCamera);
  renderer.setRenderTarget(prev);
  renderer.readRenderTargetPixels(collector.renderTarget, 0, 0, S, S, collector.pixels);
  const imgData = serverCtx.createImageData(S, S);
  for (let y = 0; y < S; y++) {
    const src = (S - 1 - y) * S * 4;
    const dstOff = y * S * 4;
    for (let x = 0; x < S * 4; x++) imgData.data[dstOff + x] = collector.pixels[src + x];
  }
  serverCtx.putImageData(imgData, 0, 0);
  return serverCanvas.toDataURL('image/png');
}

function runInference() {
  if (!inferenceRunning || !inference.isLoaded) return;

  let result;
  if (inference.backend === 'server') {
    const now = performance.now();
    let b64 = null;
    if (now - lastServerSendTime > 100) {
      b64 = captureBase64ForServer();
      lastServerSendTime = now;
    }
    result = inference.predict(null, currentLanguageId, b64);
  } else {
    const now = performance.now();
    if (now - lastInferenceTime < INFERENCE_INTERVAL_MS) return;
    lastInferenceTime = now;
    const tensor = collector.captureTensor();
    result = inference.predict(tensor, currentLanguageId);
  }

  if (!result) return;
  car.setAction(result.vx, result.vy, result.omega);
  els.predVx.textContent    = result.vx.toFixed(2);
  els.predVy.textContent    = result.vy.toFixed(2);
  els.predOmega.textContent = result.omega.toFixed(2);
}

// ---------------------------------------------------------
// Main loop
// ---------------------------------------------------------

let animationFrameId = 0;

function animate() {
  requestAnimationFrame(animate);
  animationFrameId++;

  const dt = clock.getDelta();
  frameCount++;
  fpsTimer += dt;
  if (fpsTimer >= 1.0) {
    currentFps = frameCount;
    frameCount = 0;
    fpsTimer = 0;
  }

  if (mode === 'inference' && inferenceRunning) runInference();

  car.update(dt);

  fpCamera.position.copy(car.getFPCameraPosition());
  fpCamera.lookAt(car.getFPCameraLookAt());
  tpCamera.position.copy(car.getTPCameraPosition());
  tpCamera.lookAt(car.getTPCameraLookAt());

  const state = car.getState();
  if (mode === 'training' && collector.recording) {
    collector.capture(performance.now(), state, currentLanguageId, animationFrameId);
  }

  els.statVx.textContent    = state.vx.toFixed(2);
  els.statVy.textContent    = state.vy.toFixed(2);
  els.statOmega.textContent = state.omega.toFixed(2);
  els.statSamples.textContent = collector.sampleCount;
  els.statFps.textContent = currentFps;

  renderer.render(scene, activeCamera);
  renderFPVInset(animationFrameId);
}

animate();
