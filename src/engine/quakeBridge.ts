import type { PakFileEntry } from './pakStorage';

// Surface flag bitmasks matching engine/src/webgpu_bridge.h
export const QSURF_SKY = 1 << 0;
export const QSURF_WATER = 1 << 1;
export const QSURF_LAVA = 1 << 2;
export const QSURF_SLIME = 1 << 3;
export const QSURF_TELEPORT = 1 << 4;
export const QSURF_TURB = 1 << 5;
export const QSURF_EMISSIVE = 1 << 6;
export const QSURF_NOLIGHTMAP = 1 << 7;

export const QALIAS_FULLBRIGHT = 1 << 0;
export const QALIAS_VIEWMODEL = 1 << 1;
export const QALIAS_DOUBLE_EYES = 1 << 2;

export interface QSubmodelRange {
  firstVert: number;
  vertCount: number;
  firstTri: number;
  triCount: number;
}

export interface QTextureInfo {
  id: number;
  name: string;
  width: number;
  height: number;
  pixelPtr: number;
  animNext: number;
  altAnim: number;
  flags: number;
}

export interface QAliasModelInfo {
  id: number;
  name: string;
  numVerts: number;
  numTris: number;
  numPoses: number;
  numSkins: number;
  skinWidth: number;
  skinHeight: number;
  indicesPtr: number;
  uvsPtr: number;
  posesPtr: number;
  skinsPtr: number;
}

export interface QBrushInstance {
  submodelId: number;
  origin: [number, number, number];
  angles: [number, number, number];
  frame: number;
  effects: number;
}

export interface QAliasInstance {
  modelId: number;
  frame0: number;
  frame1: number;
  lerp: number;
  origin: [number, number, number];
  angles: [number, number, number];
  skinId: number;
  ambientLight: number;
  effects: number;
  flags: number;
}

export interface QSpriteInstance {
  origin: [number, number, number];
  up: number;
  down: number;
  left: number;
  right: number;
  width: number;
  height: number;
  pixelPtr: number;
  spriteType: number;
}

export interface QDLight {
  origin: [number, number, number];
  radius: number;
  color: [number, number, number];
  intensity: number;
}

export interface QParticle {
  pos: [number, number, number];
  colorIdx: number;
}

export interface QMapLight {
  origin: [number, number, number];
  radius: number;
  color: [number, number, number];
  intensity: number;
  style: number;
  sourceRadius: number; // physical radius for soft RT penumbra shadows
}

export interface QMapSnapshot {
  mapGen: number;
  brushGen: number;
  numWorldVerts: number;
  worldVertsPtr: number;
  numSubmodels: number;
  submodelsPtr: number;
  numTextures: number;
  texturesPtr: number;
  lmWidth: number;
  lmHeight: number;
  lmRgbaPtr: number;
  entitiesPtr: number;
  entitiesLen: number;
  paletteRgbaPtr: number;
  numAliasModels: number;
  aliasModelsPtr: number;
  mapName: string;
}

export interface QFrameSnapshot {
  vieworg: [number, number, number];
  viewangles: [number, number, number];
  vpn: [number, number, number];
  vright: [number, number, number];
  vup: [number, number, number];
  fovX: number;
  fovY: number;
  clTime: number;
  frametime: number;
  realtime: number;
  mapGen: number;
  brushGen: number;
  aliasGen: number;
  frameIndex: number;
  overlayWidth: number;
  overlayHeight: number;
  overlayRgbaPtr: number;
  cshift: [number, number, number, number];
  inWater: number;
  keyDest: number;
  clsState: number;
  clIntermission: number;
  viewRendered: boolean;
  numBrushInstances: number;
  brushInstancesPtr: number;
  numAliasInstances: number;
  aliasInstancesPtr: number;
  numSpriteInstances: number;
  spriteInstancesPtr: number;
  numDlights: number;
  dlightsPtr: number;
  numParticles: number;
  particlesPtr: number;
  hasViewmodel: boolean;
  viewmodel: QAliasInstance;
  lightstyles: Float32Array;
}

export interface QuakeWasmModule {
  FS: {
    mkdir(path: string): void;
    writeFile(path: string, data: Uint8Array): void;
    analyzePath(path: string): { exists: boolean };
  };
  HEAPU8: Uint8Array<ArrayBuffer>;
  HEAP16: Int16Array<ArrayBuffer>;
  HEAP32: Int32Array<ArrayBuffer>;
  HEAPU32: Uint32Array<ArrayBuffer>;
  HEAPF32: Float32Array<ArrayBuffer>;
  UTF8ToString(ptr: number, maxBytes?: number): string;
  ccall(ident: string, returnType: string | null, argTypes: string[], args: unknown[]): unknown;
  _q_init(w: number, h: number): number;
  _q_frame(dt: number): void;
  _q_key_event(key: number, down: number): void;
  _q_mouse_move(dx: number, dy: number): void;
  _q_resize(w: number, h: number): void;
  _q_get_key_dest(): number;
  _q_get_map_export_ptr(): number;
  _q_get_frame_export_ptr(): number;
  _q_snd_get_buffer_ptr(): number;
  _q_snd_get_ring_frames(): number;
  _q_snd_get_speed(): number;
  _q_snd_pull_frames(): number;
  _q_snd_get_chunk_start(): number;
}

export class QuakeEngineBridge {
  mod!: QuakeWasmModule;
  private lightstylesBuf = new Float32Array(64);
  private consoleLines: string[] = [];
  onConsoleLog?: (line: string) => void;
  onError?: (err: string) => void;

  async init(paks: PakFileEntry[], overlayW = 480, overlayH = 270): Promise<void> {
    // Dynamically import the Emscripten ES6 module via base-relative URL so both root domains
    // and subpath hosts (e.g., GitHub Pages /quake-webgpu/) load public/quake.mjs & quake.wasm cleanly
    const moduleUrl = new URL('quake.mjs', document.baseURI).href;
    const factoryMod = await import(/* @vite-ignore */ moduleUrl);
    const createQuakeModule = factoryMod.default;

    this.mod = (await createQuakeModule({
      locateFile: (path: string) => new URL(path, document.baseURI).href,
      onQuakePrint: (text: string) => {
        this.consoleLines.push(text);
        if (this.consoleLines.length > 200) this.consoleLines.shift();
        this.onConsoleLog?.(text);
      },
      onQuakeError: (err: string) => {
        console.error('[Quake Error]', err);
        this.onError?.(err);
      },
    })) as QuakeWasmModule;

    if (!this.mod.FS.analyzePath('/id1').exists) {
      this.mod.FS.mkdir('/id1');
    }
    for (const pak of paks) {
      const cleanName = pak.name.toLowerCase();
      this.mod.FS.writeFile(`/id1/${cleanName}`, pak.data);
    }

    const ok = this.mod._q_init(overlayW, overlayH);
    if (!ok) {
      throw new Error('Failed to initialize Quake 1 WASM engine.');
    }
  }

  frame(dt: number): void {
    this.mod._q_frame(dt);
  }

  keyEvent(key: number, down: boolean): void {
    this.mod._q_key_event(key, down ? 1 : 0);
  }

  mouseMove(dx: number, dy: number): void {
    this.mod._q_mouse_move(dx, dy);
  }

  cmd(text: string): void {
    this.mod.ccall('q_cmd', null, ['string'], [text]);
  }

  resizeOverlay(w: number, h: number): void {
    this.mod._q_resize(w, h);
  }

  getKeyDest(): number {
    return this.mod._q_get_key_dest();
  }

  readMapSnapshot(): QMapSnapshot {
    const ptr = this.mod._q_get_map_export_ptr();
    const u32 = this.mod.HEAPU32;
    const i = ptr >> 2;
    return {
      mapGen: u32[i + 0],
      brushGen: u32[i + 1],
      numWorldVerts: u32[i + 2],
      worldVertsPtr: u32[i + 3],
      numSubmodels: u32[i + 4],
      submodelsPtr: u32[i + 5],
      numTextures: u32[i + 6],
      texturesPtr: u32[i + 7],
      lmWidth: u32[i + 8],
      lmHeight: u32[i + 9],
      lmRgbaPtr: u32[i + 10],
      entitiesPtr: u32[i + 11],
      entitiesLen: u32[i + 12],
      paletteRgbaPtr: u32[i + 13],
      numAliasModels: u32[i + 14],
      aliasModelsPtr: u32[i + 15],
      mapName: this.mod.UTF8ToString(ptr + 16 * 4, 64),
    };
  }

  private readAliasInstanceAt(baseWordIdx: number): QAliasInstance {
    const u32 = this.mod.HEAPU32;
    const f32 = this.mod.HEAPF32;
    const i = baseWordIdx;
    return {
      modelId: u32[i + 0],
      frame0: u32[i + 1],
      frame1: u32[i + 2],
      lerp: f32[i + 3],
      origin: [f32[i + 4], f32[i + 5], f32[i + 6]],
      angles: [f32[i + 7], f32[i + 8], f32[i + 9]],
      skinId: u32[i + 10],
      ambientLight: f32[i + 11],
      effects: u32[i + 12],
      flags: u32[i + 13],
    };
  }

  readFrameSnapshot(): QFrameSnapshot {
    const ptr = this.mod._q_get_frame_export_ptr();
    const u32 = this.mod.HEAPU32;
    const f32 = this.mod.HEAPF32;
    const i = ptr >> 2;

    // QAliasInstance is 14 x 4 bytes = 56 bytes (at word offset 47..60), lightstyles at 61..124
    for (let s = 0; s < 64; s++) {
      this.lightstylesBuf[s] = f32[i + 61 + s];
    }

    return {
      vieworg: [f32[i + 0], f32[i + 1], f32[i + 2]],
      viewangles: [f32[i + 3], f32[i + 4], f32[i + 5]],
      vpn: [f32[i + 6], f32[i + 7], f32[i + 8]],
      vright: [f32[i + 9], f32[i + 10], f32[i + 11]],
      vup: [f32[i + 12], f32[i + 13], f32[i + 14]],
      fovX: f32[i + 15],
      fovY: f32[i + 16],
      clTime: f32[i + 17],
      frametime: f32[i + 18],
      realtime: f32[i + 19],
      mapGen: u32[i + 20],
      brushGen: u32[i + 21],
      aliasGen: u32[i + 22],
      frameIndex: u32[i + 23],
      overlayWidth: u32[i + 24],
      overlayHeight: u32[i + 25],
      overlayRgbaPtr: u32[i + 26],
      cshift: [f32[i + 27], f32[i + 28], f32[i + 29], f32[i + 30]],
      inWater: u32[i + 31],
      keyDest: u32[i + 32],
      clsState: u32[i + 33],
      clIntermission: u32[i + 34],
      viewRendered: u32[i + 35] !== 0,
      numBrushInstances: u32[i + 36],
      brushInstancesPtr: u32[i + 37],
      numAliasInstances: u32[i + 38],
      aliasInstancesPtr: u32[i + 39],
      numSpriteInstances: u32[i + 40],
      spriteInstancesPtr: u32[i + 41],
      numDlights: u32[i + 42],
      dlightsPtr: u32[i + 43],
      numParticles: u32[i + 44],
      particlesPtr: u32[i + 45],
      hasViewmodel: u32[i + 46] !== 0,
      viewmodel: this.readAliasInstanceAt(i + 47),
      lightstyles: this.lightstylesBuf,
    };
  }

  readSubmodels(map: QMapSnapshot): QSubmodelRange[] {
    const u32 = this.mod.HEAPU32;
    const out: QSubmodelRange[] = [];
    for (let s = 0; s < map.numSubmodels; s++) {
      const w = (map.submodelsPtr >> 2) + s * 4;
      out.push({
        firstVert: u32[w + 0],
        vertCount: u32[w + 1],
        firstTri: u32[w + 2],
        triCount: u32[w + 3],
      });
    }
    return out;
  }

  readTextures(map: QMapSnapshot): QTextureInfo[] {
    const u32 = this.mod.HEAPU32;
    const i32 = this.mod.HEAP32;
    const out: QTextureInfo[] = [];
    for (let t = 0; t < map.numTextures; t++) {
      const bytePtr = map.texturesPtr + t * 40;
      const w = bytePtr >> 2;
      out.push({
        id: t,
        name: this.mod.UTF8ToString(bytePtr, 16),
        width: u32[w + 4],
        height: u32[w + 5],
        pixelPtr: u32[w + 6],
        animNext: i32[w + 7],
        altAnim: i32[w + 8],
        flags: u32[w + 9],
      });
    }
    return out;
  }

  readAliasModels(map: QMapSnapshot): QAliasModelInfo[] {
    const u32 = this.mod.HEAPU32;
    const out: QAliasModelInfo[] = [];
    for (let m = 0; m < map.numAliasModels; m++) {
      const bytePtr = map.aliasModelsPtr + m * 104;
      const w = bytePtr >> 2;
      out.push({
        id: m,
        name: this.mod.UTF8ToString(bytePtr, 64),
        numVerts: u32[w + 16],
        numTris: u32[w + 17],
        numPoses: u32[w + 18],
        numSkins: u32[w + 19],
        skinWidth: u32[w + 20],
        skinHeight: u32[w + 21],
        indicesPtr: u32[w + 22],
        uvsPtr: u32[w + 23],
        posesPtr: u32[w + 24],
        skinsPtr: u32[w + 25],
      });
    }
    return out;
  }

  readBrushInstances(frame: QFrameSnapshot): QBrushInstance[] {
    const u32 = this.mod.HEAPU32;
    const f32 = this.mod.HEAPF32;
    const out: QBrushInstance[] = [];
    for (let k = 0; k < frame.numBrushInstances; k++) {
      const w = (frame.brushInstancesPtr >> 2) + k * 9;
      out.push({
        submodelId: u32[w + 0],
        origin: [f32[w + 1], f32[w + 2], f32[w + 3]],
        angles: [f32[w + 4], f32[w + 5], f32[w + 6]],
        frame: u32[w + 7],
        effects: u32[w + 8],
      });
    }
    return out;
  }

  readAliasInstances(frame: QFrameSnapshot): QAliasInstance[] {
    const out: QAliasInstance[] = [];
    for (let k = 0; k < frame.numAliasInstances; k++) {
      out.push(this.readAliasInstanceAt((frame.aliasInstancesPtr >> 2) + k * 14));
    }
    return out;
  }

  readSpriteInstances(frame: QFrameSnapshot): QSpriteInstance[] {
    const u32 = this.mod.HEAPU32;
    const f32 = this.mod.HEAPF32;
    const out: QSpriteInstance[] = [];
    for (let k = 0; k < frame.numSpriteInstances; k++) {
      const w = (frame.spriteInstancesPtr >> 2) + k * 11;
      out.push({
        origin: [f32[w + 0], f32[w + 1], f32[w + 2]],
        up: f32[w + 3],
        down: f32[w + 4],
        left: f32[w + 5],
        right: f32[w + 6],
        width: u32[w + 7],
        height: u32[w + 8],
        pixelPtr: u32[w + 9],
        spriteType: u32[w + 10],
      });
    }
    return out;
  }

  readDlights(frame: QFrameSnapshot): QDLight[] {
    const f32 = this.mod.HEAPF32;
    const out: QDLight[] = [];
    for (let k = 0; k < frame.numDlights; k++) {
      const w = (frame.dlightsPtr >> 2) + k * 8;
      out.push({
        origin: [f32[w + 0], f32[w + 1], f32[w + 2]],
        radius: f32[w + 3],
        color: [f32[w + 4], f32[w + 5], f32[w + 6]],
        intensity: f32[w + 7],
      });
    }
    return out;
  }

  readParticles(frame: QFrameSnapshot): QParticle[] {
    const u32 = this.mod.HEAPU32;
    const f32 = this.mod.HEAPF32;
    const out: QParticle[] = [];
    for (let k = 0; k < frame.numParticles; k++) {
      const w = (frame.particlesPtr >> 2) + k * 4;
      out.push({
        pos: [f32[w + 0], f32[w + 1], f32[w + 2]],
        colorIdx: u32[w + 3],
      });
    }
    return out;
  }

  // Parse Quake 1 BSP entity lump for all map lights (torches, flames, fluoros, globes, generic lights)
  parseMapLights(map: QMapSnapshot): QMapLight[] {
    if (!map.entitiesPtr || map.entitiesLen === 0) return [];
    const text = this.mod.UTF8ToString(map.entitiesPtr, map.entitiesLen);
    const lights: QMapLight[] = [];

    const entityBlocks = text.match(/\{[^{}]*\}/g);
    if (!entityBlocks) return lights;

    for (const block of entityBlocks) {
      const props: Record<string, string> = {};
      const pairRe = /"([^"]+)"\s+"([^"]*)"/g;
      let m: RegExpExecArray | null;
      while ((m = pairRe.exec(block)) !== null) {
        props[m[1].toLowerCase()] = m[2];
      }

      const cls = (props['classname'] || '').toLowerCase();
      if (!cls.startsWith('light') && cls !== 'misc_fireball') continue;
      if (!props['origin']) continue;

      const parts = props['origin'].trim().split(/\s+/).map(Number);
      if (parts.length < 3 || parts.some((n) => Number.isNaN(n))) continue;

      const rawLight = parseFloat(props['light'] || props['_light'] || '240');
      const wait = parseFloat(props['wait'] || '1');
      const style = parseInt(props['style'] || '0', 10) || 0;
      const radius = Math.max(140, Math.min(720, (rawLight / Math.max(0.35, wait)) * 1.45));

      let color: [number, number, number] = [1.0, 0.85, 0.68]; // Classic warm dungeon sandstone
      let sourceRadius = 10.0;
      let intensity = Math.max(0.7, Math.min(2.8, rawLight / 210));

      if (cls.includes('torch') || cls.includes('flame')) {
        color = [1.0, 0.54, 0.18];
        sourceRadius = 6.5;
        intensity *= 1.35;
      } else if (cls.includes('fluoro')) {
        color = [0.76, 0.90, 1.0];
        sourceRadius = 14.0;
        intensity *= 1.15;
      } else if (cls.includes('globe')) {
        color = [1.0, 0.78, 0.42];
        sourceRadius = 12.0;
        intensity *= 1.15;
      } else if (cls === 'misc_fireball') {
        color = [1.0, 0.32, 0.06];
        sourceRadius = 24.0;
        intensity = 1.6;
      }

      // Respect explicit colored light fields if present in custom maps
      if (props['_color'] || props['color']) {
        const c = (props['_color'] || props['color']).trim().split(/\s+/).map(Number);
        if (c.length >= 3 && !c.some(Number.isNaN)) {
          const maxC = Math.max(c[0], c[1], c[2], 1.0);
          color = [c[0] / maxC, c[1] / maxC, c[2] / maxC];
        }
      }

      lights.push({
        origin: [parts[0], parts[1], parts[2]],
        radius,
        color,
        intensity,
        style: style >= 0 && style < 64 ? style : 0,
        sourceRadius,
      });
    }

    return lights;
  }
}
