import { QuakeEngineBridge } from './engine/quakeBridge';
import { QuakeAudioDriver } from './engine/audio';
import {
  domEventToQuakeKey,
  K_MOUSE1,
  K_MOUSE2,
  K_MOUSE3,
  K_MWHEELDOWN,
  K_MWHEELUP,
} from './engine/keyMap';
import {
  loadPaksFromDB,
  savePakToDB,
  tryFetchLocalPaks,
  type PakFileEntry,
} from './engine/pakStorage';
import { QuakeWebGPURenderer, type RenderMode } from './renderer/webgpuRenderer';

const canvas = document.getElementById('gpu-canvas') as HTMLCanvasElement;
const loaderModal = document.getElementById('loader-modal') as HTMLDivElement;
const loaderStatus = document.getElementById('loader-status') as HTMLParagraphElement;
const pakDropzone = document.getElementById('pak-dropzone') as HTMLDivElement;
const pakFileInput = document.getElementById('pak-file-input') as HTMLInputElement;
const errorBox = document.getElementById('error-box') as HTMLDivElement;
const statsLine = document.getElementById('stats-line') as HTMLSpanElement;
const bvhInfo = document.getElementById('bvh-info') as HTMLDivElement;
const playHint = document.getElementById('play-hint') as HTMLDivElement;

const modeButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.pill[data-mode]'));
const mapSelect = document.getElementById('map-select') as HTMLSelectElement;
const btnWeapons = document.getElementById('btn-weapons') as HTMLButtonElement;
const btnGod = document.getElementById('btn-god') as HTMLButtonElement;
const btnMute = document.getElementById('btn-mute') as HTMLButtonElement;
const btnSettings = document.getElementById('btn-settings') as HTMLButtonElement;
const btnHideUi = document.getElementById('btn-hide-ui') as HTMLButtonElement;
const btnShowUi = document.getElementById('btn-show-ui') as HTMLButtonElement;
const btnCloseSettings = document.getElementById('btn-close-settings') as HTMLButtonElement;
const settingsPanel = document.getElementById('settings-panel') as HTMLElement;

const splitOverlay = document.getElementById('split-overlay') as HTMLDivElement;
const splitHandle = document.getElementById('split-handle') as HTMLDivElement;
const crosshairEl = document.getElementById('crosshair') as HTMLDivElement;
const fpsCounterEl = document.getElementById('fps-counter') as HTMLDivElement;

const slGi = document.getElementById('sl-gi') as HTMLInputElement;
const slBloom = document.getElementById('sl-bloom') as HTMLInputElement;
const slExp = document.getElementById('sl-exp') as HTMLInputElement;
const slFog = document.getElementById('sl-fog') as HTMLInputElement;
const selScale = document.getElementById('sel-scale') as HTMLSelectElement;
const chkDenoise = document.getElementById('chk-denoise') as HTMLInputElement;
const chkCrosshair = document.getElementById('chk-crosshair') as HTMLInputElement;
const chkFps = document.getElementById('chk-fps') as HTMLInputElement;

const valGi = document.getElementById('val-gi') as HTMLSpanElement;
const valBloom = document.getElementById('val-bloom') as HTMLSpanElement;
const valExp = document.getElementById('val-exp') as HTMLSpanElement;
const valFog = document.getElementById('val-fog') as HTMLSpanElement;

const bridge = new QuakeEngineBridge();
const audio = new QuakeAudioDriver();
const renderer = new QuakeWebGPURenderer(canvas);

let engineRunning = false;
let godActive = false;
let crosshairEnabled = true;
let fpsCounterEnabled = true;
let uiHidden = false;

function setUiHidden(hidden: boolean): void {
  uiHidden = hidden;
  document.body.classList.toggle('ui-hidden', hidden);
  btnShowUi.classList.toggle('hidden', !hidden);
  if (hidden) {
    settingsPanel.classList.add('hidden');
    btnSettings.classList.remove('active');
  }
}

function showError(msg: string): void {
  errorBox.textContent = msg;
  errorBox.classList.remove('hidden');
  loaderModal.classList.remove('hidden');
}

function setRenderMode(mode: RenderMode): void {
  renderer.settings.mode = mode;
  for (const btn of modeButtons) {
    btn.classList.toggle('active', Number(btn.dataset.mode) === mode);
  }
  splitOverlay.classList.toggle('hidden', mode !== 3);
  if (mode === 3) {
    splitHandle.style.left = `${renderer.settings.splitX * 100}%`;
  }
}

function setupControls(): void {
  for (const btn of modeButtons) {
    btn.addEventListener('click', () => {
      setRenderMode(Number(btn.dataset.mode) as RenderMode);
    });
  }

  mapSelect.addEventListener('change', () => {
    if (!engineRunning) return;
    bridge.cmd(`map ${mapSelect.value}`);
    mapSelect.blur();
  });

  btnWeapons.addEventListener('click', () => {
    if (!engineRunning) return;
    bridge.cmd('impulse 9');
    btnWeapons.blur();
  });

  btnGod.addEventListener('click', () => {
    if (!engineRunning) return;
    godActive = !godActive;
    btnGod.classList.toggle('active', godActive);
    bridge.cmd('god');
    btnGod.blur();
  });

  btnMute.addEventListener('click', () => {
    audio.unlock();
    audio.setMuted(!audio.isMuted());
    btnMute.textContent = audio.isMuted() ? 'SFX Off' : 'SFX On';
    btnMute.blur();
  });

  btnSettings.addEventListener('click', () => {
    settingsPanel.classList.toggle('hidden');
    btnSettings.classList.toggle('active', !settingsPanel.classList.contains('hidden'));
    btnSettings.blur();
  });

  btnCloseSettings.addEventListener('click', () => {
    settingsPanel.classList.add('hidden');
    btnSettings.classList.remove('active');
  });

  btnHideUi.addEventListener('click', () => {
    setUiHidden(true);
    btnHideUi.blur();
  });

  btnShowUi.addEventListener('click', () => {
    setUiHidden(false);
    btnShowUi.blur();
  });

  slGi.addEventListener('input', () => {
    const v = parseFloat(slGi.value);
    renderer.settings.giStrength = v;
    valGi.textContent = v.toFixed(2);
  });
  slBloom.addEventListener('input', () => {
    const v = parseFloat(slBloom.value);
    renderer.settings.bloomStrength = v;
    valBloom.textContent = v.toFixed(2);
  });
  slExp.addEventListener('input', () => {
    const v = parseFloat(slExp.value);
    renderer.settings.exposure = v;
    valExp.textContent = v.toFixed(2);
  });
  slFog.addEventListener('input', () => {
    const v = parseFloat(slFog.value);
    renderer.settings.fogDensity = v * 0.001;
    valFog.textContent = v.toFixed(2);
  });
  selScale.addEventListener('change', () => {
    renderer.settings.renderScale = parseFloat(selScale.value);
    renderer.resize();
    selScale.blur();
  });
  chkDenoise.addEventListener('change', () => {
    renderer.settings.denoiseEnabled = chkDenoise.checked;
  });
  chkCrosshair.addEventListener('change', () => {
    crosshairEnabled = chkCrosshair.checked;
  });
  chkFps.addEventListener('change', () => {
    fpsCounterEnabled = chkFps.checked;
    fpsCounterEl.classList.toggle('hidden', !fpsCounterEnabled);
  });

  // Draggable Split-Screen Handle
  let draggingSplit = false;
  splitHandle.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    draggingSplit = true;
    splitHandle.setPointerCapture(e.pointerId);
  });
  splitHandle.addEventListener('pointermove', (e) => {
    if (!draggingSplit) return;
    const x = Math.max(0.05, Math.min(0.95, e.clientX / window.innerWidth));
    renderer.settings.splitX = x;
    splitHandle.style.left = `${x * 100}%`;
  });
  splitHandle.addEventListener('pointerup', (e) => {
    draggingSplit = false;
    splitHandle.releasePointerCapture(e.pointerId);
  });

  // Canvas Pointer Lock & Mouse Input
  canvas.addEventListener('click', () => {
    audio.unlock();
    if (!engineRunning) return;
    if (document.pointerLockElement !== canvas) {
      Promise.resolve(canvas.requestPointerLock?.()).catch(() => {});
    }
  });

  document.addEventListener('pointerlockchange', () => {
    const locked = document.pointerLockElement === canvas;
    document.body.classList.toggle('pointer-locked', locked);
  });

  window.addEventListener('mousemove', (e) => {
    if (!engineRunning) return;
    if (document.pointerLockElement === canvas) {
      bridge.mouseMove(e.movementX, e.movementY);
    }
  });

  window.addEventListener('mousedown', (e) => {
    if (!engineRunning || document.pointerLockElement !== canvas) return;
    if (e.button === 0) bridge.keyEvent(K_MOUSE1, true);
    else if (e.button === 2) bridge.keyEvent(K_MOUSE2, true);
    else if (e.button === 1) bridge.keyEvent(K_MOUSE3, true);
  });

  window.addEventListener('mouseup', (e) => {
    if (!engineRunning) return;
    if (e.button === 0) bridge.keyEvent(K_MOUSE1, false);
    else if (e.button === 2) bridge.keyEvent(K_MOUSE2, false);
    else if (e.button === 1) bridge.keyEvent(K_MOUSE3, false);
  });

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  window.addEventListener(
    'wheel',
    (e) => {
      if (!engineRunning || document.pointerLockElement !== canvas) return;
      const k = e.deltaY < 0 ? K_MWHEELUP : K_MWHEELDOWN;
      bridge.keyEvent(k, true);
      setTimeout(() => bridge.keyEvent(k, false), 20);
    },
    { passive: true }
  );

  // Keyboard Input (Alt+1..4 switches WebGPU modes without stealing Quake 1..8 weapon keys!)
  window.addEventListener('keydown', (e) => {
    if (!engineRunning) return;
    // Ignore typing in UI selects/inputs
    const tag = (e.target as HTMLElement)?.tagName;
    if (tag === 'SELECT' || tag === 'INPUT') return;

    if (e.altKey && ['Digit1', 'Digit2', 'Digit3', 'Digit4'].includes(e.code)) {
      e.preventDefault();
      setRenderMode((Number(e.code.charAt(5)) - 1) as RenderMode);
      return;
    }

    if (e.altKey && e.code === 'KeyH') {
      e.preventDefault();
      setUiHidden(!uiHidden);
      return;
    }

    audio.unlock();
    const keyDest = bridge.getKeyDest();
    const inText = keyDest === 1 || keyDest === 2;
    const qk = domEventToQuakeKey(e, inText);
    if (qk !== null) {
      if (['Space', 'Tab', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Backquote'].includes(e.code)) {
        e.preventDefault();
      }
      bridge.keyEvent(qk, true);
    }
  });

  window.addEventListener('keyup', (e) => {
    if (!engineRunning) return;
    const keyDest = bridge.getKeyDest();
    const inText = keyDest === 1 || keyDest === 2;
    const qk = domEventToQuakeKey(e, inText);
    if (qk !== null) {
      bridge.keyEvent(qk, false);
    }
  });

  window.addEventListener('resize', () => {
    renderer.resize();
    if (engineRunning) {
      const hudH = 240;
      const hudW = Math.max(320, Math.min(960, Math.round((hudH * window.innerWidth) / Math.max(1, window.innerHeight))));
      bridge.resizeOverlay(hudW, hudH);
    }
  });
}

async function startEngineWithPaks(paks: PakFileEntry[]): Promise<void> {
  loaderStatus.textContent = `Booting Quake 1 WASM core (${paks.map((p) => p.name).join(', ')})...`;
  pakDropzone.classList.add('hidden');

  bridge.onError = (err) => showError(`Quake Engine Error:\n${err}`);
  renderer.onGPUError = (err) => showError(`WebGPU Error:\n${err}`);

  const initHudH = 240;
  const initHudW = Math.max(320, Math.min(960, Math.round((initHudH * window.innerWidth) / Math.max(1, window.innerHeight))));
  await bridge.init(paks, initHudW, initHudH);

  // Boot straight into the iconic Quake Intro Hall (torches, lava, water, slipgates!)
  // or respect ?map=e1m1 query param for quick testing!
  const params = new URLSearchParams(window.location.search);
  const startMap = params.get('map') || 'start';
  const startMode = params.get('mode');
  if (startMode !== null && ['0', '1', '2', '3'].includes(startMode)) {
    setRenderMode(Number(startMode) as RenderMode);
  }
  mapSelect.value = startMap;
  bridge.cmd(`map ${startMap}`);

  loaderModal.classList.add('hidden');
  playHint.classList.remove('hidden');
  fpsCounterEl.classList.toggle('hidden', !fpsCounterEnabled);
  engineRunning = true;

  // Expose debugging handle on window for live inspection & automated verification
  (window as unknown as Record<string, unknown>).__quake = {
    bridge,
    renderer,
    setMode: setRenderMode,
    cmd: (c: string) => bridge.cmd(c),
  };

  let lastTime = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let lastStatsUpdate = performance.now();

  const tick = (now: number) => {
    const dtMs = now - lastTime;
    lastTime = now;
    const dtSec = Math.min(0.05, Math.max(0.001, dtMs * 0.001));

    bridge.frame(dtSec);
    audio.pump(bridge.mod);
    renderer.renderFrame(bridge);

    // Show precision crosshair only during live 3D gameplay (auto-hide in console/menus/intermission)
    const fSnap = bridge.readFrameSnapshot();
    const showCross = crosshairEnabled && fSnap.viewRendered && fSnap.keyDest === 0 && fSnap.clIntermission === 0;
    crosshairEl.classList.toggle('hidden', !showCross);

    fpsAccum += dtMs;
    fpsFrames++;
    if (now - lastStatsUpdate > 250) {
      const avgMs = fpsAccum / Math.max(1, fpsFrames);
      const fps = Math.round(1000 / Math.max(0.1, avgMs));
      renderer.stats.fps = fps;
      renderer.stats.frameTimeMs = avgMs;

      const s = renderer.stats;
      const cleanMap = s.mapName.replace(/^maps\//, '').replace(/\.bsp$/, '');
      statsLine.textContent = `${fps} FPS · ${s.renderWidth}×${s.renderHeight} · ${cleanMap} · ${s.activeLights} RT lights`;
      bvhInfo.textContent = `BVH: ${s.bvhTris.toLocaleString()} tris / ${s.bvhNodes.toLocaleString()} nodes (${s.bvhBuildMs.toFixed(1)} ms) · Draws: ${s.brushDraws}B/${s.aliasDraws}A · ${s.particles} pts`;

      fpsCounterEl.textContent = `${fps} FPS`;
      fpsCounterEl.classList.toggle('fps-warn', fps >= 35 && fps < 60);
      fpsCounterEl.classList.toggle('fps-low', fps < 35);

      fpsAccum = 0;
      fpsFrames = 0;
      lastStatsUpdate = now;
    }

    requestAnimationFrame(tick);
  };

  requestAnimationFrame(tick);
}

async function handleUploadedFiles(fileList: FileList | File[]): Promise<void> {
  const files = Array.from(fileList).filter((f) => f.name.toLowerCase().endsWith('.pak'));
  if (files.length === 0) {
    showError('Please drop Quake 1 .pak files (pak0.pak, optionally pak1.pak).');
    return;
  }
  errorBox.classList.add('hidden');
  loaderStatus.textContent = 'Reading & caching PAK files in IndexedDB...';
  const entries: PakFileEntry[] = [];
  for (const f of files) {
    const buf = new Uint8Array(await f.arrayBuffer());
    await savePakToDB(f.name.toLowerCase(), buf);
    entries.push({ name: f.name.toLowerCase(), data: buf });
  }
  if (!entries.some((e) => e.name === 'pak0.pak')) {
    showError('pak0.pak is required to boot Quake 1.');
    return;
  }
  await startEngineWithPaks(entries);
}

async function bootstrap(): Promise<void> {
  setupControls();

  try {
    loaderStatus.textContent = 'Initializing WebGPU device & compiling WGSL pipelines...';
    await renderer.init();
  } catch (err) {
    showError(err instanceof Error ? err.message : String(err));
    return;
  }

  // 1. Try local /id1/pak0.pak & pak1.pak first
  const localPaks = await tryFetchLocalPaks((msg) => {
    loaderStatus.textContent = msg;
  });
  if (localPaks.some((p) => p.name === 'pak0.pak')) {
    await startEngineWithPaks(localPaks);
    return;
  }

  // 2. Fallback to IndexedDB cache
  const cachedPaks = await loadPaksFromDB();
  if (cachedPaks.some((p) => p.name === 'pak0.pak')) {
    await startEngineWithPaks(cachedPaks);
    return;
  }

  // 3. Prompt user to drag-and-drop PAK files
  loaderStatus.textContent = 'Provide your Quake 1 PAK archives to begin.';
  pakDropzone.classList.remove('hidden');

  pakFileInput.addEventListener('change', () => {
    if (pakFileInput.files) handleUploadedFiles(pakFileInput.files);
  });
  pakDropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    pakDropzone.classList.add('dragover');
  });
  pakDropzone.addEventListener('dragleave', () => {
    pakDropzone.classList.remove('dragover');
  });
  pakDropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    pakDropzone.classList.remove('dragover');
    if (e.dataTransfer?.files) handleUploadedFiles(e.dataTransfer.files);
  });
}

bootstrap();
