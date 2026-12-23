import gbufferWgsl from './shaders/gbuffer.wgsl?raw';
import aliasWgsl from './shaders/alias.wgsl?raw';
import raytraceWgsl from './shaders/raytrace.wgsl?raw';
import temporalWgsl from './shaders/temporal.wgsl?raw';
import atrousWgsl from './shaders/atrous.wgsl?raw';
import forwardWgsl from './shaders/forward.wgsl?raw';
import fireWgsl from './shaders/fire.wgsl?raw';
import spriteWgsl from './shaders/sprite.wgsl?raw';
import bloomExtractWgsl from './shaders/bloomExtract.wgsl?raw';
import bloomBlurWgsl from './shaders/bloomBlur.wgsl?raw';
import compositeWgsl from './shaders/composite.wgsl?raw';

import {
  mat4Identity,
  mat4Invert,
  mat4Multiply,
  mat4PerspectiveWebGPU,
  mat4QuakeEntity,
  mat4QuakeView,
} from './math';
import {
  buildMapMegaAtlas,
  classifyQuakeMaterial,
  extractEmissiveSurfaceLights,
  synthesizePBRFromIndexed,
  type MegaAtlasResult,
} from './materials';
import { buildWorldBVH, type WorldBVHResult } from './bvh';
import {
  QALIAS_DOUBLE_EYES,
  QALIAS_VIEWMODEL,
  type QAliasModelInfo,
  type QFrameSnapshot,
  type QMapLight,
  type QMapSnapshot,
  type QSubmodelRange,
  type QuakeEngineBridge,
} from '../engine/quakeBridge';

export type RenderMode = 0 | 1 | 2 | 3; // 0=RTX-Lite, 1=PBR+RT, 2=Classic, 3=Split

export interface RendererSettings {
  mode: RenderMode;
  splitX: number;         // 0..1
  giStrength: number;     // 0..2
  bloomStrength: number;  // 0..1.5
  fogDensity: number;     // 0..0.003
  exposure: number;       // 0.6..2.0
  renderScale: number;    // 0.5..1.0
  denoiseEnabled: boolean;
}

export interface RenderStats {
  fps: number;
  frameTimeMs: number;
  renderWidth: number;
  renderHeight: number;
  mapName: string;
  bvhTris: number;
  bvhNodes: number;
  bvhBuildMs: number;
  activeLights: number;
  brushDraws: number;
  aliasDraws: number;
  particles: number;
}

interface AliasModelGPU {
  info: QAliasModelInfo;
  indexBuffer: GPUBuffer;
  uvBuffer: GPUBuffer;
  posesBuffer: GPUBuffer;
  skinBindGroups: GPUBindGroup[];
  skinTextures: GPUTexture[];
  roughness: number;
  metallic: number;
}

interface MapGPUResources {
  mapGen: number;
  brushGen: number;
  mapName: string;
  worldVertsBuffer: GPUBuffer;
  submodels: QSubmodelRange[];
  megaAtlas: MegaAtlasResult;
  lightmapTexture: GPUTexture;
  bvh: WorldBVHResult;
  staticLights: QMapLight[];
  brushSceneBindGroup: GPUBindGroup;
}

const MAX_LIGHTS = 32;
const MAX_BRUSH_SLOTS = 512;
const MAX_ALIAS_SLOTS = 512;
const MAX_PARTICLES = 4096;
const MAX_FIRES = 256;
const MAX_SPRITES = 64;
const UNIFORM_ALIGN = 256;

const QALIAS_WALL_TORCH = 4;
const QALIAS_STANDING_FLAME = 8;
const QALIAS_LAVABALL = 16;

export class QuakeWebGPURenderer {
  private canvas: HTMLCanvasElement;
  private device!: GPUDevice;
  private context!: GPUCanvasContext;
  private presentationFormat!: GPUTextureFormat;

  private renderWidth = 1280;
  private renderHeight = 720;
  private rtWidth = 640;
  private rtHeight = 360;
  private bloomWidth = 640;
  private bloomHeight = 360;

  // Samplers
  private linearSampler!: GPUSampler;
  private nearestSampler!: GPUSampler;
  private atlasSampler!: GPUSampler;

  // Pipelines
  private brushPipeline!: GPURenderPipeline;
  private aliasPipeline!: GPURenderPipeline;
  private raytracePipeline!: GPUComputePipeline;
  private temporalPipeline!: GPUComputePipeline;
  private atrousPipeline!: GPUComputePipeline;
  private particlePipeline!: GPURenderPipeline;
  private firePipeline!: GPURenderPipeline;
  private spritePipeline!: GPURenderPipeline;
  private bloomExtractPipeline!: GPUComputePipeline;
  private bloomBlurPipeline!: GPUComputePipeline;
  private compositePipeline!: GPURenderPipeline;

  // Bind group layouts for dynamic resource creation
  private brushSceneBGL!: GPUBindGroupLayout;
  private brushInstBGL!: GPUBindGroupLayout;
  private aliasSceneBGL!: GPUBindGroupLayout;
  private aliasInstBGL!: GPUBindGroupLayout;
  private rtSceneBGL!: GPUBindGroupLayout;
  private rtGeoBGL!: GPUBindGroupLayout;
  private temporalInBGL!: GPUBindGroupLayout;
  private temporalOutBGL!: GPUBindGroupLayout;
  private atrousInBGL!: GPUBindGroupLayout;
  private atrousOutBGL!: GPUBindGroupLayout;
  private particleBGL!: GPUBindGroupLayout;
  private fireBGL!: GPUBindGroupLayout;
  private spriteSceneBGL!: GPUBindGroupLayout;
  private spriteInstBGL!: GPUBindGroupLayout;
  private bloomExtractBGL!: GPUBindGroupLayout;
  private bloomBlurBGL!: GPUBindGroupLayout;
  private compositeBGL!: GPUBindGroupLayout;

  // Shared GPU buffers
  private sceneUniformBuffer!: GPUBuffer;
  private sceneUniformData = new Float32Array(144); // 576 bytes
  private brushUniformBuffer!: GPUBuffer;
  private brushUniformData = new Float32Array((MAX_BRUSH_SLOTS * UNIFORM_ALIGN) / 4);
  private brushInstBindGroup!: GPUBindGroup;
  private aliasUniformBuffer!: GPUBuffer;
  private aliasUniformData = new Float32Array((MAX_ALIAS_SLOTS * UNIFORM_ALIGN) / 4);
  private aliasSceneBindGroup!: GPUBindGroup;
  private lightsBuffer!: GPUBuffer;
  private lightsData = new Float32Array(MAX_LIGHTS * 12); // 48 bytes per GPULight
  private paletteBuffer!: GPUBuffer;
  private particleBuffer!: GPUBuffer;
  private particleBindGroup!: GPUBindGroup;
  private fireBuffer!: GPUBuffer;
  private fireData = new Float32Array(MAX_FIRES * 8);
  private spriteUniformBuffer!: GPUBuffer;
  private spriteUniformData = new Float32Array((MAX_SPRITES * UNIFORM_ALIGN) / 4);
  private atrousStep1Buf!: GPUBuffer;
  private atrousStep2Buf!: GPUBuffer;
  private atrousStep4Buf!: GPUBuffer;
  private bloomExtractUniformBuf!: GPUBuffer;
  private bloomBlurHBuf!: GPUBuffer;
  private bloomBlurVBuf!: GPUBuffer;

  // Screen-sized render targets & compute buffers
  private gAlbedoFlags!: GPUTexture;
  private gNormalRough!: GPUTexture;
  private gEmissiveMetal!: GPUTexture;
  private gClassicLM!: GPUTexture;
  private gDepth!: GPUTexture;

  private rtRawDirect!: GPUTexture;
  private rtRawIndirect!: GPUTexture;
  private histDirect: [GPUTexture, GPUTexture] = null as unknown as [GPUTexture, GPUTexture];
  private histIndirect: [GPUTexture, GPUTexture] = null as unknown as [GPUTexture, GPUTexture];
  private geoInfo: [GPUTexture, GPUTexture] = null as unknown as [GPUTexture, GPUTexture];
  private atrousTmpDirect!: GPUTexture;
  private atrousTmpIndirect!: GPUTexture;
  private rtFinalDirect!: GPUTexture;
  private rtFinalIndirect!: GPUTexture;

  private particleTex!: GPUTexture;
  private bloomA!: GPUTexture;
  private bloomB!: GPUTexture;

  // 2D Quake HUD / Console / Menu overlay texture
  private hudOverlayTex!: GPUTexture;
  private hudWidth = 480;
  private hudHeight = 270;

  // Cached bind groups rebuilt on resize/map change
  private rtSceneBindGroup: GPUBindGroup | null = null;
  private rtGeoBindGroup: GPUBindGroup | null = null;
  private temporalInBG: [GPUBindGroup, GPUBindGroup] = null as unknown as [GPUBindGroup, GPUBindGroup];
  private temporalOutBG: [GPUBindGroup, GPUBindGroup] = null as unknown as [GPUBindGroup, GPUBindGroup];
  private atrousIn1BG: [GPUBindGroup, GPUBindGroup] = null as unknown as [GPUBindGroup, GPUBindGroup];
  private atrousOut1BG!: GPUBindGroup;
  private atrousIn2BG!: GPUBindGroup;
  private atrousOut2BG!: GPUBindGroup;
  private atrousIn3BG!: GPUBindGroup;
  private atrousOut3BG!: GPUBindGroup;
  private bloomExtractBG!: GPUBindGroup;
  private bloomBlurHBG!: GPUBindGroup;
  private bloomBlurVBG!: GPUBindGroup;
  private compositeDenoisedBG!: GPUBindGroup;
  private compositeRawBG: [GPUBindGroup, GPUBindGroup] = null as unknown as [GPUBindGroup, GPUBindGroup];
  private fireBindGroup!: GPUBindGroup;
  private spriteSceneBindGroup!: GPUBindGroup;

  // Dynamic map / alias / sprite caches
  private mapRes: MapGPUResources | null = null;
  private aliasCache = new Map<number, AliasModelGPU>();
  private spriteCache = new Map<number, { texture: GPUTexture; bindGroup: GPUBindGroup }>();
  private lastAliasGen = -1;
  private paletteUploaded = false;
  private paletteRGBA: Uint8Array | null = null;

  // Temporal state
  private ping = 0;
  private prevViewProj = mat4Identity();
  private hasPrevVP = false;
  private gpuFrameIndex = 0;

  // Settings & telemetry
  settings: RendererSettings = {
    mode: 0,
    splitX: 0.5,
    giStrength: 1.0,
    bloomStrength: 0.20,
    fogDensity: 0.00032,
    exposure: 1.12,
    renderScale: 1.0,
    denoiseEnabled: true,
  };

  stats: RenderStats = {
    fps: 0,
    frameTimeMs: 0,
    renderWidth: 1280,
    renderHeight: 720,
    mapName: 'Title Screen',
    bvhTris: 0,
    bvhNodes: 0,
    bvhBuildMs: 0,
    activeLights: 0,
    brushDraws: 0,
    aliasDraws: 0,
    particles: 0,
  };

  onGPUError?: (msg: string) => void;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  async init(): Promise<void> {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not supported in this browser. Try Chrome, Edge, or Safari with WebGPU enabled.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU adapter.');
    }

    this.device = await adapter.requestDevice();
    this.device.addEventListener('uncapturederror', (ev) => {
      const msg = ev.error?.message || String(ev.error);
      console.error('[WebGPU Uncaptured Error]', msg);
      this.onGPUError?.(msg);
    });

    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) {
      throw new Error('Failed to acquire WebGPU canvas context.');
    }
    this.context = ctx;
    this.presentationFormat = navigator.gpu.getPreferredCanvasFormat();

    this.createSamplersAndBuffers();
    this.createPipelines();
    this.createHudOverlayTexture(480, 270);
    this.resize();
  }

  private createSamplersAndBuffers(): void {
    this.linearSampler = this.device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.nearestSampler = this.device.createSampler({
      magFilter: 'nearest',
      minFilter: 'nearest',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.atlasSampler = this.device.createSampler({
      // Crisp nearest magnification keeps Quake's 64x64 pixel-art sharp close-up,
      // while trilinear wrapped mipmaps kill distant/oblique texture & normal shimmer!
      magFilter: 'nearest',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.sceneUniformBuffer = this.device.createBuffer({
      label: 'SceneUniforms',
      size: 576,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.brushUniformBuffer = this.device.createBuffer({
      label: 'BrushDynamicUniforms',
      size: MAX_BRUSH_SLOTS * UNIFORM_ALIGN,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.aliasUniformBuffer = this.device.createBuffer({
      label: 'AliasDynamicUniforms',
      size: MAX_ALIAS_SLOTS * UNIFORM_ALIGN,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.lightsBuffer = this.device.createBuffer({
      label: 'ActiveLightsStorage',
      size: MAX_LIGHTS * 48,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.paletteBuffer = this.device.createBuffer({
      label: 'QuakePaletteStorage',
      size: 256 * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.particleBuffer = this.device.createBuffer({
      label: 'ParticlesVertexBuffer',
      size: MAX_PARTICLES * 16,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    this.fireBuffer = this.device.createBuffer({
      label: 'VolumetricFireInstances',
      size: MAX_FIRES * 32,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    this.spriteUniformBuffer = this.device.createBuffer({
      label: 'SpriteDynamicUniforms',
      size: MAX_SPRITES * UNIFORM_ALIGN,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.atrousStep1Buf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.atrousStep1Buf, 0, new Uint32Array([1, 0, 0, 0]));

    this.atrousStep2Buf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.atrousStep2Buf, 0, new Uint32Array([2, 0, 0, 0]));

    this.atrousStep4Buf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.atrousStep4Buf, 0, new Uint32Array([4, 0, 0, 0]));

    this.bloomExtractUniformBuf = this.device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.bloomBlurHBuf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.bloomBlurVBuf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  private createPipelines(): void {
    const gbufferMod = this.device.createShaderModule({ label: 'gbuffer.wgsl', code: gbufferWgsl });
    const aliasMod = this.device.createShaderModule({ label: 'alias.wgsl', code: aliasWgsl });
    const rtMod = this.device.createShaderModule({ label: 'raytrace.wgsl', code: raytraceWgsl });
    const temporalMod = this.device.createShaderModule({ label: 'temporal.wgsl', code: temporalWgsl });
    const atrousMod = this.device.createShaderModule({ label: 'atrous.wgsl', code: atrousWgsl });
    const forwardMod = this.device.createShaderModule({ label: 'forward.wgsl', code: forwardWgsl });
    const fireMod = this.device.createShaderModule({ label: 'fire.wgsl', code: fireWgsl });
    const spriteMod = this.device.createShaderModule({ label: 'sprite.wgsl', code: spriteWgsl });
    const bloomExtMod = this.device.createShaderModule({ label: 'bloomExtract.wgsl', code: bloomExtractWgsl });
    const bloomBlurMod = this.device.createShaderModule({ label: 'bloomBlur.wgsl', code: bloomBlurWgsl });
    const compositeMod = this.device.createShaderModule({ label: 'composite.wgsl', code: compositeWgsl });

    const gbufferTargets: GPUColorTargetState[] = [
      { format: 'rgba16float' },
      { format: 'rgba16float' },
      { format: 'rgba16float' },
      { format: 'rgba16float' },
    ];

    // 1. Brush G-Buffer Pipeline
    this.brushSceneBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.brushInstBGL = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 },
        },
      ],
    });
    this.brushInstBindGroup = this.device.createBindGroup({
      layout: this.brushInstBGL,
      entries: [{ binding: 0, resource: { buffer: this.brushUniformBuffer, size: 80 } }],
    });

    this.brushPipeline = this.device.createRenderPipeline({
      label: 'BrushGBufferPipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.brushSceneBGL, this.brushInstBGL] }),
      vertex: {
        module: gbufferMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 64,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },  // pos
              { shaderLocation: 1, offset: 12, format: 'uint32' },    // texId
              { shaderLocation: 2, offset: 16, format: 'float32x3' }, // normal
              { shaderLocation: 3, offset: 28, format: 'uint32' },    // surfFlags
              { shaderLocation: 4, offset: 32, format: 'float32x3' }, // tangent
              { shaderLocation: 5, offset: 44, format: 'uint32' },    // stylesPacked
              { shaderLocation: 6, offset: 48, format: 'float32x2' }, // uv
              { shaderLocation: 7, offset: 56, format: 'float32x2' }, // lmUv
            ],
          },
        ],
      },
      fragment: { module: gbufferMod, entryPoint: 'fs_main', targets: gbufferTargets },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // 2. Alias Model G-Buffer Pipeline
    this.aliasSceneBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.aliasInstBGL = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 96 },
        },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });
    this.aliasSceneBindGroup = this.device.createBindGroup({
      layout: this.aliasSceneBGL,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: this.atlasSampler },
      ],
    });

    this.aliasPipeline = this.device.createRenderPipeline({
      label: 'AliasGBufferPipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.aliasSceneBGL, this.aliasInstBGL] }),
      vertex: {
        module: aliasMod,
        entryPoint: 'vs_main',
        buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }],
      },
      fragment: { module: aliasMod, entryPoint: 'fs_main', targets: gbufferTargets },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // 3. Compute Ray-Tracing Pipeline
    this.rtSceneBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
      ],
    });
    this.rtGeoBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    this.raytracePipeline = this.device.createComputePipeline({
      label: 'ComputeRaytracePipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.rtSceneBGL, this.rtGeoBGL] }),
      compute: { module: rtMod, entryPoint: 'cs_main' },
    });

    // 4. Temporal Accumulation Pipeline
    this.temporalInBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
      ],
    });
    this.temporalOutBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    this.temporalPipeline = this.device.createComputePipeline({
      label: 'TemporalDenoisePipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.temporalInBGL, this.temporalOutBGL] }),
      compute: { module: temporalMod, entryPoint: 'cs_main' },
    });

    // 5. À-Trous Spatial Denoiser Pipeline
    this.atrousInBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
      ],
    });
    this.atrousOutBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    this.atrousPipeline = this.device.createComputePipeline({
      label: 'AtrousDenoisePipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.atrousInBGL, this.atrousOutBGL] }),
      compute: { module: atrousMod, entryPoint: 'cs_main' },
    });

    // 6. Premultiplied-Alpha HDR Particle Pass (fire sparks additive, dark smoke/blood alpha-blended)
    const premulBlend: GPUBlendState = {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };

    this.particleBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.particleBindGroup = this.device.createBindGroup({
      layout: this.particleBGL,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: this.paletteBuffer } },
      ],
    });
    this.particlePipeline = this.device.createRenderPipeline({
      label: 'ParticlePipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.particleBGL] }),
      vertex: {
        module: forwardMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 16,
            stepMode: 'instance',
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'uint32' },
            ],
          },
        ],
      },
      fragment: {
        module: forwardMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float', blend: premulBlend }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' },
    });

    // 6b. Volumetric Procedural GPU Fire & Rising Embers Pipeline (soft depth fade via gDepth)
    this.fireBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      ],
    });
    this.firePipeline = this.device.createRenderPipeline({
      label: 'VolumetricFirePipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.fireBGL] }),
      vertex: {
        module: fireMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 32,
            stepMode: 'instance',
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },  // worldBase
              { shaderLocation: 1, offset: 12, format: 'float32' },   // seed
              { shaderLocation: 2, offset: 16, format: 'float32x2' }, // sizeXY
              { shaderLocation: 3, offset: 24, format: 'float32x2' }, // kindInt
            ],
          },
        ],
      },
      fragment: {
        module: fireMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float', blend: premulBlend }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    // 6c. Quake 1 Sprite (.spr) Billboard Pipeline (s_explod.spr explosions, s_bubble.spr, s_light.spr)
    this.spriteSceneBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
      ],
    });
    this.spriteInstBGL = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 },
        },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });
    this.spritePipeline = this.device.createRenderPipeline({
      label: 'QuakeSpritePipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.spriteSceneBGL, this.spriteInstBGL] }),
      vertex: { module: spriteMod, entryPoint: 'vs_main' },
      fragment: {
        module: spriteMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float', blend: premulBlend }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    // 7. Bloom Pipelines
    this.bloomExtractBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    this.bloomExtractPipeline = this.device.createComputePipeline({
      label: 'BloomExtractPipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.bloomExtractBGL] }),
      compute: { module: bloomExtMod, entryPoint: 'cs_main' },
    });

    this.bloomBlurBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    this.bloomBlurPipeline = this.device.createComputePipeline({
      label: 'BloomBlurPipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.bloomBlurBGL] }),
      compute: { module: bloomBlurMod, entryPoint: 'cs_main' },
    });

    // 8. Final Composite Pipeline
    this.compositeBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 10, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 11, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 12, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
        { binding: 13, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.compositePipeline = this.device.createRenderPipeline({
      label: 'FinalCompositePipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.compositeBGL] }),
      vertex: { module: compositeMod, entryPoint: 'vs_main' },
      fragment: {
        module: compositeMod,
        entryPoint: 'fs_main',
        targets: [{ format: this.presentationFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  private createHudOverlayTexture(w: number, h: number): void {
    this.hudOverlayTex?.destroy();
    this.hudWidth = w;
    this.hudHeight = h;
    this.hudOverlayTex = this.device.createTexture({
      label: 'QuakeHudOverlay',
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
  }

  resize(): void {
    const cssW = Math.max(320, this.canvas.clientWidth || window.innerWidth);
    const cssH = Math.max(200, this.canvas.clientHeight || window.innerHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);

    const canvasW = Math.round(cssW * dpr);
    const canvasH = Math.round(cssH * dpr);
    if (this.canvas.width !== canvasW || this.canvas.height !== canvasH) {
      this.canvas.width = canvasW;
      this.canvas.height = canvasH;
    }

    this.context.configure({
      device: this.device,
      format: this.presentationFormat,
      alphaMode: 'opaque',
    });

    // Crisp Full-HD G-Buffer (up to 1920w, multiple of 16) + Half-Res RT compute (multiple of 8)
    // Balances razor-sharp pixel-art Quake textures with smooth 90-120 FPS ray tracing
    const maxW = Math.round(1920 * this.settings.renderScale);
    const scale = Math.min(this.settings.renderScale, maxW / Math.max(1, canvasW));
    const rw = Math.max(320, Math.round((canvasW * scale) / 16) * 16);
    const rh = Math.max(208, Math.round((canvasH * scale) / 16) * 16);

    if (this.gAlbedoFlags && rw === this.renderWidth && rh === this.renderHeight) {
      return;
    }

    this.renderWidth = rw;
    this.renderHeight = rh;
    this.rtWidth = rw >> 1;
    this.rtHeight = rh >> 1;
    this.bloomWidth = this.rtWidth;
    this.bloomHeight = this.rtHeight;
    this.stats.renderWidth = rw;
    this.stats.renderHeight = rh;

    this.recreateScreenTextures();
  }

  private recreateScreenTextures(): void {
    const destroyList = [
      this.gAlbedoFlags, this.gNormalRough, this.gEmissiveMetal, this.gClassicLM, this.gDepth,
      this.rtRawDirect, this.rtRawIndirect,
      this.histDirect?.[0], this.histDirect?.[1],
      this.histIndirect?.[0], this.histIndirect?.[1],
      this.geoInfo?.[0], this.geoInfo?.[1],
      this.atrousTmpDirect, this.atrousTmpIndirect,
      this.rtFinalDirect, this.rtFinalIndirect,
      this.particleTex, this.bloomA, this.bloomB,
    ];
    for (const t of destroyList) t?.destroy();

    const w = this.renderWidth;
    const h = this.renderHeight;
    const rw = this.rtWidth;
    const rh = this.rtHeight;
    const bw = this.bloomWidth;
    const bh = this.bloomHeight;

    const mkRT = (format: GPUTextureFormat, label: string) =>
      this.device.createTexture({
        label,
        size: [w, h],
        format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });

    const mkStorage = (tw: number, th: number, label: string) =>
      this.device.createTexture({
        label,
        size: [tw, th],
        format: 'rgba16float',
        usage:
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.RENDER_ATTACHMENT |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST,
      });

    this.gAlbedoFlags = mkRT('rgba16float', 'gAlbedoFlags');
    this.gNormalRough = mkRT('rgba16float', 'gNormalRough');
    this.gEmissiveMetal = mkRT('rgba16float', 'gEmissiveMetal');
    this.gClassicLM = mkRT('rgba16float', 'gClassicLM');
    this.gDepth = this.device.createTexture({
      label: 'gDepth',
      size: [w, h],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });

    this.rtRawDirect = mkStorage(rw, rh, 'rtRawDirect');
    this.rtRawIndirect = mkStorage(rw, rh, 'rtRawIndirect');
    this.histDirect = [mkStorage(rw, rh, 'histDirect0'), mkStorage(rw, rh, 'histDirect1')];
    this.histIndirect = [mkStorage(rw, rh, 'histIndirect0'), mkStorage(rw, rh, 'histIndirect1')];
    this.geoInfo = [mkStorage(rw, rh, 'geoInfo0'), mkStorage(rw, rh, 'geoInfo1')];
    this.atrousTmpDirect = mkStorage(rw, rh, 'atrousTmpDirect');
    this.atrousTmpIndirect = mkStorage(rw, rh, 'atrousTmpIndirect');
    this.rtFinalDirect = mkStorage(rw, rh, 'rtFinalDirect');
    this.rtFinalIndirect = mkStorage(rw, rh, 'rtFinalIndirect');
    this.particleTex = mkStorage(w, h, 'particleTex');
    this.bloomA = mkStorage(bw, bh, 'bloomA');
    this.bloomB = mkStorage(bw, bh, 'bloomB');

    // Update bloom uniforms (tight threshold so ONLY real emitters & bright glints bloom)
    this.device.queue.writeBuffer(
      this.bloomExtractUniformBuf,
      0,
      new Float32Array([w, h, bw, bh, 1.35, 0.25, 1.0, 0.0])
    );
    this.device.queue.writeBuffer(
      this.bloomBlurHBuf,
      0,
      new Float32Array([bw, bh, 1.75 / bw, 0.0])
    );
    this.device.queue.writeBuffer(
      this.bloomBlurVBuf,
      0,
      new Float32Array([bw, bh, 0.0, 1.75 / bh])
    );

    this.rebuildScreenBindGroups();
    this.hasPrevVP = false;
    this.gpuFrameIndex = 0;
  }

  private rebuildScreenBindGroups(): void {
    const dView = this.gDepth.createView();
    const aView = this.gAlbedoFlags.createView();
    const nView = this.gNormalRough.createView();
    const eView = this.gEmissiveMetal.createView();
    const cView = this.gClassicLM.createView();

    // Temporal ping-pong bind groups
    this.temporalInBG = [0, 1].map((p) =>
      this.device.createBindGroup({
        layout: this.temporalInBGL,
        entries: [
          { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
          { binding: 1, resource: this.rtRawDirect.createView() },
          { binding: 2, resource: this.rtRawIndirect.createView() },
          { binding: 3, resource: this.histDirect[p].createView() },
          { binding: 4, resource: this.histIndirect[p].createView() },
          { binding: 5, resource: dView },
          { binding: 6, resource: nView },
          { binding: 7, resource: aView },
          { binding: 8, resource: this.geoInfo[p].createView() },
          { binding: 9, resource: this.linearSampler },
        ],
      })
    ) as [GPUBindGroup, GPUBindGroup];

    this.temporalOutBG = [0, 1].map((p) =>
      this.device.createBindGroup({
        layout: this.temporalOutBGL,
        entries: [
          { binding: 0, resource: this.histDirect[p].createView() },
          { binding: 1, resource: this.histIndirect[p].createView() },
          { binding: 2, resource: this.geoInfo[p].createView() },
        ],
      })
    ) as [GPUBindGroup, GPUBindGroup];

    // À-Trous 3-pass ping-pong (step 1, 2, 4):
    // Pass 1 (step=1): hist[pong] -> rtFinal
    // Pass 2 (step=2): rtFinal    -> atrousTmp
    // Pass 3 (step=4): atrousTmp  -> rtFinal
    this.atrousIn1BG = [0, 1].map((p) =>
      this.device.createBindGroup({
        layout: this.atrousInBGL,
        entries: [
          { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
          { binding: 1, resource: { buffer: this.atrousStep1Buf } },
          { binding: 2, resource: this.histDirect[p].createView() },
          { binding: 3, resource: this.histIndirect[p].createView() },
          { binding: 4, resource: dView },
          { binding: 5, resource: nView },
          { binding: 6, resource: aView },
        ],
      })
    ) as [GPUBindGroup, GPUBindGroup];

    this.atrousOut1BG = this.device.createBindGroup({
      layout: this.atrousOutBGL,
      entries: [
        { binding: 0, resource: this.rtFinalDirect.createView() },
        { binding: 1, resource: this.rtFinalIndirect.createView() },
      ],
    });

    // À-Trous pass 2 (step=2: reads rtFinal -> writes atrousTmp)
    this.atrousIn2BG = this.device.createBindGroup({
      layout: this.atrousInBGL,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: this.atrousStep2Buf } },
        { binding: 2, resource: this.rtFinalDirect.createView() },
        { binding: 3, resource: this.rtFinalIndirect.createView() },
        { binding: 4, resource: dView },
        { binding: 5, resource: nView },
        { binding: 6, resource: aView },
      ],
    });
    this.atrousOut2BG = this.device.createBindGroup({
      layout: this.atrousOutBGL,
      entries: [
        { binding: 0, resource: this.atrousTmpDirect.createView() },
        { binding: 1, resource: this.atrousTmpIndirect.createView() },
      ],
    });

    // À-Trous pass 3 (step=4: reads atrousTmp -> writes rtFinal)
    this.atrousIn3BG = this.device.createBindGroup({
      layout: this.atrousInBGL,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: this.atrousStep4Buf } },
        { binding: 2, resource: this.atrousTmpDirect.createView() },
        { binding: 3, resource: this.atrousTmpIndirect.createView() },
        { binding: 4, resource: dView },
        { binding: 5, resource: nView },
        { binding: 6, resource: aView },
      ],
    });
    this.atrousOut3BG = this.atrousOut1BG;

    // Bloom bind groups
    this.bloomExtractBG = this.device.createBindGroup({
      layout: this.bloomExtractBGL,
      entries: [
        { binding: 0, resource: { buffer: this.bloomExtractUniformBuf } },
        { binding: 1, resource: this.rtFinalDirect.createView() },
        { binding: 2, resource: this.rtFinalIndirect.createView() },
        { binding: 3, resource: eView },
        { binding: 4, resource: this.particleTex.createView() },
        { binding: 5, resource: this.linearSampler },
        { binding: 6, resource: this.bloomA.createView() },
      ],
    });
    this.bloomBlurHBG = this.device.createBindGroup({
      layout: this.bloomBlurBGL,
      entries: [
        { binding: 0, resource: { buffer: this.bloomBlurHBuf } },
        { binding: 1, resource: this.bloomA.createView() },
        { binding: 2, resource: this.linearSampler },
        { binding: 3, resource: this.bloomB.createView() },
      ],
    });
    this.bloomBlurVBG = this.device.createBindGroup({
      layout: this.bloomBlurBGL,
      entries: [
        { binding: 0, resource: { buffer: this.bloomBlurVBuf } },
        { binding: 1, resource: this.bloomB.createView() },
        { binding: 2, resource: this.linearSampler },
        { binding: 3, resource: this.bloomA.createView() },
      ],
    });

    // Volumetric Fire & Quake Sprite scene bind groups (reference gDepth)
    this.fireBindGroup = this.device.createBindGroup({
      layout: this.fireBGL,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: dView },
      ],
    });

    this.spriteSceneBindGroup = this.device.createBindGroup({
      layout: this.spriteSceneBGL,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: dView },
        { binding: 2, resource: this.linearSampler },
        { binding: 3, resource: this.nearestSampler },
      ],
    });

    this.rebuildCompositeBindGroups();
    this.rebuildMapDependentBindGroups();
  }

  private rebuildCompositeBindGroups(): void {
    const mkComp = (dirTex: GPUTexture, indTex: GPUTexture) =>
      this.device.createBindGroup({
        layout: this.compositeBGL,
        entries: [
          { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
          { binding: 1, resource: this.gAlbedoFlags.createView() },
          { binding: 2, resource: this.gNormalRough.createView() },
          { binding: 3, resource: this.gEmissiveMetal.createView() },
          { binding: 4, resource: this.gClassicLM.createView() },
          { binding: 5, resource: this.gDepth.createView() },
          { binding: 6, resource: dirTex.createView() },
          { binding: 7, resource: indTex.createView() },
          { binding: 8, resource: this.bloomA.createView() },
          { binding: 9, resource: this.particleTex.createView() },
          { binding: 10, resource: this.hudOverlayTex.createView() },
          { binding: 11, resource: this.linearSampler },
          { binding: 12, resource: this.nearestSampler },
          { binding: 13, resource: { buffer: this.lightsBuffer } },
        ],
      });

    this.compositeDenoisedBG = mkComp(this.rtFinalDirect, this.rtFinalIndirect);
    this.compositeRawBG = [
      mkComp(this.histDirect[0], this.histIndirect[0]),
      mkComp(this.histDirect[1], this.histIndirect[1]),
    ];
  }

  private rebuildMapDependentBindGroups(): void {
    if (!this.mapRes) {
      this.rtSceneBindGroup = null;
      this.rtGeoBindGroup = null;
      return;
    }

    this.rtSceneBindGroup = this.device.createBindGroup({
      layout: this.rtSceneBGL,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: this.gAlbedoFlags.createView() },
        { binding: 2, resource: this.gNormalRough.createView() },
        { binding: 3, resource: this.gEmissiveMetal.createView() },
        { binding: 4, resource: this.gClassicLM.createView() },
        { binding: 5, resource: this.gDepth.createView() },
        { binding: 6, resource: this.mapRes.megaAtlas.albedoTexture.createView() },
        { binding: 7, resource: this.mapRes.megaAtlas.emissiveTexture.createView() },
        { binding: 8, resource: this.atlasSampler },
      ],
    });

    this.rtGeoBindGroup = this.device.createBindGroup({
      layout: this.rtGeoBGL,
      entries: [
        { binding: 0, resource: { buffer: this.mapRes.bvh.nodesBuffer } },
        { binding: 1, resource: { buffer: this.mapRes.bvh.trisBuffer } },
        { binding: 2, resource: { buffer: this.lightsBuffer } },
        { binding: 3, resource: { buffer: this.mapRes.megaAtlas.texRectsBuffer } },
        { binding: 4, resource: this.rtRawDirect.createView() },
        { binding: 5, resource: this.rtRawIndirect.createView() },
      ],
    });
  }

  private uploadPaletteIfNeeded(bridge: QuakeEngineBridge, map: QMapSnapshot): void {
    if (this.paletteUploaded || !map.paletteRgbaPtr) return;
    const palU8 = bridge.mod.HEAPU8.subarray(map.paletteRgbaPtr, map.paletteRgbaPtr + 256 * 4);
    this.paletteRGBA = new Uint8Array(palU8);
    const palF32 = new Float32Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      // Convert sRGB palette to linear for HDR particles
      palF32[i * 4 + 0] = Math.pow(palU8[i * 4 + 0] / 255, 2.2);
      palF32[i * 4 + 1] = Math.pow(palU8[i * 4 + 1] / 255, 2.2);
      palF32[i * 4 + 2] = Math.pow(palU8[i * 4 + 2] / 255, 2.2);
      palF32[i * 4 + 3] = palU8[i * 4 + 3] / 255;
    }
    this.device.queue.writeBuffer(this.paletteBuffer, 0, palF32);
    this.paletteUploaded = true;
  }

  private clearSpriteCache(): void {
    for (const entry of this.spriteCache.values()) {
      entry.texture.destroy();
    }
    this.spriteCache.clear();
  }

  private getOrCreateSpriteGPU(
    bridge: QuakeEngineBridge,
    pixelPtr: number,
    width: number,
    height: number
  ): { texture: GPUTexture; bindGroup: GPUBindGroup } | null {
    if (!pixelPtr || width <= 0 || height <= 0 || !this.paletteRGBA) return null;
    const cached = this.spriteCache.get(pixelPtr);
    if (cached) return cached;

    const pal = this.paletteRGBA;
    const count = width * height;
    const src = bridge.mod.HEAPU8.subarray(pixelPtr, pixelPtr + count);
    const rgba = new Uint8Array(count * 4);
    for (let i = 0; i < count; i++) {
      const idx = src[i];
      if (idx === 255) {
        rgba[i * 4 + 0] = 0;
        rgba[i * 4 + 1] = 0;
        rgba[i * 4 + 2] = 0;
        rgba[i * 4 + 3] = 0;
      } else {
        rgba[i * 4 + 0] = pal[idx * 4 + 0];
        rgba[i * 4 + 1] = pal[idx * 4 + 1];
        rgba[i * 4 + 2] = pal[idx * 4 + 2];
        rgba[i * 4 + 3] = 255;
      }
    }

    const texture = this.device.createTexture({
      label: `QuakeSprite_${pixelPtr}`,
      size: [width, height],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture },
      rgba,
      { bytesPerRow: width * 4, rowsPerImage: height },
      [width, height]
    );
    const bindGroup = this.device.createBindGroup({
      layout: this.spriteInstBGL,
      entries: [
        { binding: 0, resource: { buffer: this.spriteUniformBuffer, size: 32 } },
        { binding: 1, resource: texture.createView() },
      ],
    });
    const entry = { texture, bindGroup };
    this.spriteCache.set(pixelPtr, entry);
    return entry;
  }

  private destroyMapResources(): void {
    if (!this.mapRes) return;
    this.mapRes.worldVertsBuffer.destroy();
    this.mapRes.megaAtlas.albedoTexture.destroy();
    this.mapRes.megaAtlas.normalRoughMetalTexture.destroy();
    this.mapRes.megaAtlas.emissiveTexture.destroy();
    this.mapRes.megaAtlas.texRectsBuffer.destroy();
    this.mapRes.megaAtlas.texMetaBuffer.destroy();
    this.mapRes.lightmapTexture.destroy();
    this.mapRes.bvh.nodesBuffer.destroy();
    this.mapRes.bvh.trisBuffer.destroy();
    this.mapRes = null;
  }

  private clearAliasCache(): void {
    for (const entry of this.aliasCache.values()) {
      entry.indexBuffer.destroy();
      entry.uvBuffer.destroy();
      entry.posesBuffer.destroy();
      for (const t of entry.skinTextures) t.destroy();
    }
    this.aliasCache.clear();
    this.lastAliasGen = -1;
  }

  private syncMapResources(bridge: QuakeEngineBridge, map: QMapSnapshot): void {
    if (map.mapGen === 0 || map.numWorldVerts === 0) return;

    const isNewMap = !this.mapRes || this.mapRes.mapGen !== map.mapGen;
    const isBrushGrow = !isNewMap && this.mapRes!.brushGen !== map.brushGen;
    if (!isNewMap && !isBrushGrow) return;

    if (isNewMap) {
      this.clearAliasCache();
      this.clearSpriteCache();
    }
    this.destroyMapResources();

    const heapU8 = bridge.mod.HEAPU8;
    const paletteRGBA = heapU8.subarray(map.paletteRgbaPtr, map.paletteRgbaPtr + 256 * 4);
    const textures = bridge.readTextures(map);
    const submodels = bridge.readSubmodels(map);

    // Upload World + Submodel vertices (64 bytes per vertex)
    const vertBytes = map.numWorldVerts * 64;
    const worldVertsBuffer = this.device.createBuffer({
      label: 'QuakeWorldVerts',
      size: Math.max(64, vertBytes),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const vertsSlice = heapU8.subarray(map.worldVertsPtr, map.worldVertsPtr + vertBytes);
    this.device.queue.writeBuffer(worldVertsBuffer, 0, vertsSlice);

    // Build Mega-Atlas (Albedo + Normal/Rough/Metal + Emissive)
    const megaAtlas = buildMapMegaAtlas(this.device, textures, heapU8, paletteRGBA);

    // Upload 4-channel RGBA8 Lightmap Atlas
    const lightmapTexture = this.device.createTexture({
      label: 'QuakeLightmapAtlas',
      size: [map.lmWidth, map.lmHeight],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const lmBytes = map.lmWidth * map.lmHeight * 4;
    this.device.queue.writeTexture(
      { texture: lightmapTexture },
      heapU8.subarray(map.lmRgbaPtr, map.lmRgbaPtr + lmBytes),
      { bytesPerRow: map.lmWidth * 4, rowsPerImage: map.lmHeight },
      [map.lmWidth, map.lmHeight]
    );

    // Build SAH BVH over world BSP triangles (submodel 0!)
    const worldTriCount = submodels.length > 0 ? submodels[0].triCount : Math.floor(map.numWorldVerts / 3);
    const worldF32 = new Float32Array(heapU8.buffer, map.worldVertsPtr, worldTriCount * 3 * 16);
    const worldU32 = new Uint32Array(heapU8.buffer, map.worldVertsPtr, worldTriCount * 3 * 16);
    const bvh = buildWorldBVH(this.device, worldF32, worldU32, worldTriCount, megaAtlas.avgEmissivePerTex);

    // Extract static lights from BSP entities + lava/slime/teleporter emissive geometry
    const entityLights = bridge.parseMapLights(map);
    const surfaceLights = extractEmissiveSurfaceLights(worldF32, worldU32, worldTriCount);
    const staticLights = [...entityLights, ...surfaceLights];

    const brushSceneBindGroup = this.device.createBindGroup({
      layout: this.brushSceneBGL,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: megaAtlas.albedoTexture.createView() },
        { binding: 2, resource: megaAtlas.normalRoughMetalTexture.createView() },
        { binding: 3, resource: megaAtlas.emissiveTexture.createView() },
        { binding: 4, resource: lightmapTexture.createView() },
        { binding: 5, resource: this.atlasSampler },
        { binding: 6, resource: this.linearSampler },
        { binding: 7, resource: { buffer: megaAtlas.texRectsBuffer } },
        { binding: 8, resource: { buffer: megaAtlas.texMetaBuffer } },
      ],
    });

    this.mapRes = {
      mapGen: map.mapGen,
      brushGen: map.brushGen,
      mapName: map.mapName || 'unknown',
      worldVertsBuffer,
      submodels,
      megaAtlas,
      lightmapTexture,
      bvh,
      staticLights,
      brushSceneBindGroup,
    };

    this.stats.mapName = map.mapName;
    this.stats.bvhTris = bvh.triCount;
    this.stats.bvhNodes = bvh.nodeCount;
    this.stats.bvhBuildMs = bvh.buildTimeMs;

    this.rebuildMapDependentBindGroups();
    this.hasPrevVP = false;
    this.gpuFrameIndex = 0;
  }

  private syncAliasModels(bridge: QuakeEngineBridge, map: QMapSnapshot, aliasGen: number): void {
    if (aliasGen === this.lastAliasGen && this.aliasCache.size === map.numAliasModels) return;
    this.lastAliasGen = aliasGen;

    const models = bridge.readAliasModels(map);
    const heapU8 = bridge.mod.HEAPU8;
    const paletteRGBA = heapU8.subarray(map.paletteRgbaPtr, map.paletteRgbaPtr + 256 * 4);

    for (const info of models) {
      const existing = this.aliasCache.get(info.id);
      if (existing) {
        if (existing.info.name === info.name && existing.info.numPoses === info.numPoses) {
          continue;
        }
        // Defensively replace stale GPU model if slot was reused
        existing.indexBuffer.destroy();
        existing.uvBuffer.destroy();
        existing.posesBuffer.destroy();
        for (const t of existing.skinTextures) t.destroy();
        this.aliasCache.delete(info.id);
      }

      const idxBytes = info.numTris * 3 * 4;
      const indexBuffer = this.device.createBuffer({
        label: `AliasIdx_${info.name}`,
        size: Math.max(16, idxBytes),
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(indexBuffer, 0, heapU8.subarray(info.indicesPtr, info.indicesPtr + idxBytes));

      const uvBytes = info.numVerts * 2 * 4;
      const uvBuffer = this.device.createBuffer({
        label: `AliasUV_${info.name}`,
        size: Math.max(16, uvBytes),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(uvBuffer, 0, heapU8.subarray(info.uvsPtr, info.uvsPtr + uvBytes));

      const poseBytes = info.numPoses * info.numVerts * 6 * 4;
      const posesBuffer = this.device.createBuffer({
        label: `AliasPoses_${info.name}`,
        size: Math.max(32, poseBytes),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(posesBuffer, 0, heapU8.subarray(info.posesPtr, info.posesPtr + poseBytes));

      // Classify weapon / armor / monster PBR response
      const lname = info.name.toLowerCase();
      const isMetallicItem =
        lname.includes('v_') ||
        lname.includes('g_') ||
        lname.includes('armor') ||
        lname.includes('knight') ||
        lname.includes('enforcer') ||
        lname.includes('key') ||
        lname.includes('quad') ||
        lname.includes('invul');
      const roughness = isMetallicItem ? 0.28 : 0.62;
      const metallic = isMetallicItem ? 0.72 : 0.08;
      const mat = classifyQuakeMaterial(isMetallicItem ? 'metal' : 'stone', 0);

      const skinTextures: GPUTexture[] = [];
      const skinBindGroups: GPUBindGroup[] = [];
      const sw = Math.max(1, info.skinWidth);
      const sh = Math.max(1, info.skinHeight);
      const skinSize = sw * sh;

      for (let s = 0; s < Math.max(1, info.numSkins); s++) {
        const ptr = info.skinsPtr + s * skinSize;
        const src = heapU8.subarray(ptr, ptr + skinSize);
        const pbr = synthesizePBRFromIndexed(src, sw, sh, paletteRGBA, mat, false);

        const mkTex = (data: Uint8Array<ArrayBuffer>, fmt: GPUTextureFormat) => {
          const tex = this.device.createTexture({
            size: [sw, sh],
            format: fmt,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          });
          this.device.queue.writeTexture(
            { texture: tex },
            data,
            { bytesPerRow: sw * 4, rowsPerImage: sh },
            [sw, sh]
          );
          skinTextures.push(tex);
          return tex;
        };

        const tAlb = mkTex(pbr.albedo, 'rgba8unorm-srgb');
        const tNrm = mkTex(pbr.nrm, 'rgba8unorm');
        const tEm = mkTex(pbr.emissive, 'rgba8unorm-srgb');

        const bg = this.device.createBindGroup({
          layout: this.aliasInstBGL,
          entries: [
            { binding: 0, resource: { buffer: this.aliasUniformBuffer, size: 96 } },
            { binding: 1, resource: { buffer: posesBuffer } },
            { binding: 2, resource: tAlb.createView() },
            { binding: 3, resource: tNrm.createView() },
            { binding: 4, resource: tEm.createView() },
          ],
        });
        skinBindGroups.push(bg);
      }

      this.aliasCache.set(info.id, {
        info,
        indexBuffer,
        uvBuffer,
        posesBuffer,
        skinBindGroups,
        skinTextures,
        roughness,
        metallic,
      });
    }
  }

  // Prioritize the top MAX_LIGHTS lights around the player:
  // ALL active dynamic lights (rockets/muzzle flashes/explosions/Quad) FIRST,
  // then closest/strongest static map lights & lava emitters!
  private uploadActiveLights(bridge: QuakeEngineBridge, frame: QFrameSnapshot): number {
    const dlights = bridge.readDlights(frame);
    const out = this.lightsData;
    let count = 0;

    // 1. Dynamic lights always get highest priority
    for (const dl of dlights) {
      if (count >= MAX_LIGHTS) break;
      const o = count * 12;
      out[o + 0] = dl.origin[0];
      out[o + 1] = dl.origin[1];
      out[o + 2] = dl.origin[2];
      out[o + 3] = dl.radius * 1.45;
      out[o + 4] = dl.color[0];
      out[o + 5] = dl.color[1];
      out[o + 6] = dl.color[2];
      out[o + 7] = dl.intensity;
      out[o + 8] = 8.0; // soft shadow source radius
      out[o + 9] = 1.0; // isDynamic
      out[o + 10] = 0;
      out[o + 11] = 0;
      count++;
    }

    // 2. Score and pick nearest/brightest static map lights + lava emitters
    if (this.mapRes && this.mapRes.staticLights.length > 0 && count < MAX_LIGHTS) {
      const vx = frame.vieworg[0];
      const vy = frame.vieworg[1];
      const vz = frame.vieworg[2];
      const fx = frame.vpn[0];
      const fy = frame.vpn[1];
      const fz = frame.vpn[2];

      const scored: { light: QMapLight; styleMul: number; score: number }[] = [];
      for (const l of this.mapRes.staticLights) {
        const styleMul = frame.lightstyles[l.style] ?? 1.0;
        if (styleMul <= 0.02) continue;
        const dx = l.origin[0] - vx;
        const dy = l.origin[1] - vy;
        const dz = l.origin[2] - vz;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 1450) continue;
        // Favor lights in front of camera and close to camera
        const fwdDot = dist > 1 ? (dx * fx + dy * fy + dz * fz) / dist : 1;
        const viewBias = fwdDot > -0.25 ? 1.35 : 0.72;
        const score = (l.intensity * styleMul * l.radius * viewBias) / (dist + 90);
        scored.push({ light: l, styleMul, score });
      }

      scored.sort((a, b) => b.score - a.score);

      for (const s of scored) {
        if (count >= MAX_LIGHTS) break;
        const l = s.light;
        const o = count * 12;
        out[o + 0] = l.origin[0];
        out[o + 1] = l.origin[1];
        out[o + 2] = l.origin[2];
        out[o + 3] = l.radius;
        out[o + 4] = l.color[0];
        out[o + 5] = l.color[1];
        out[o + 6] = l.color[2];
        out[o + 7] = l.intensity * s.styleMul;
        out[o + 8] = l.sourceRadius;
        out[o + 9] = 0.0;
        out[o + 10] = 0;
        out[o + 11] = 0;
        count++;
      }
    }

    if (count > 0) {
      this.device.queue.writeBuffer(this.lightsBuffer, 0, out.subarray(0, count * 12));
    }
    this.stats.activeLights = count;
    return count;
  }

  renderFrame(bridge: QuakeEngineBridge): void {
    const map = bridge.readMapSnapshot();
    const frame = bridge.readFrameSnapshot();

    this.uploadPaletteIfNeeded(bridge, map);

    // Sync HUD 2D overlay texture (480x270 RGBA8)
    if (frame.overlayWidth > 0 && frame.overlayHeight > 0 && frame.overlayRgbaPtr) {
      if (frame.overlayWidth !== this.hudWidth || frame.overlayHeight !== this.hudHeight) {
        this.createHudOverlayTexture(frame.overlayWidth, frame.overlayHeight);
        this.rebuildCompositeBindGroups();
      }
      const hudBytes = frame.overlayWidth * frame.overlayHeight * 4;
      this.device.queue.writeTexture(
        { texture: this.hudOverlayTex },
        bridge.mod.HEAPU8.subarray(frame.overlayRgbaPtr, frame.overlayRgbaPtr + hudBytes),
        { bytesPerRow: frame.overlayWidth * 4, rowsPerImage: frame.overlayHeight },
        [frame.overlayWidth, frame.overlayHeight]
      );
    }

    // Sync map BSP, PBR mega-atlas, lightmaps, BVH, and alias models
    if (map.mapGen > 0) {
      this.syncMapResources(bridge, map);
      this.syncAliasModels(bridge, map, frame.aliasGen);
    }

    const canRender3D = frame.viewRendered && this.mapRes !== null && this.rtSceneBindGroup !== null;
    const activeLights = canRender3D ? this.uploadActiveLights(bridge, frame) : 0;

    // Build camera matrices using modern Hor+ (vertical-locked) FOV!
    // Matches Quake 1's authentic 4:3 vertical FOV (~74 deg at fov=90) across 16:9, ultrawide, and portrait
    // so weapons never get clipped off the bottom of widescreen monitors or stretched in tall windows.
    const aspect = this.renderWidth / Math.max(1, this.renderHeight);
    const fovBase = frame.fovX > 10 && frame.fovX < 170 ? frame.fovX : 90;
    const fovYRad = 2 * Math.atan(Math.tan(((fovBase * Math.PI) / 180) * 0.5) * (3.0 / 4.0));
    const viewMat = mat4QuakeView(frame.vieworg, frame.vpn, frame.vright, frame.vup);
    const projMat = mat4PerspectiveWebGPU(fovYRad, aspect, 1.5, 4096.0);
    const viewProj = mat4Multiply(projMat, viewMat);
    const invViewProj = mat4Invert(viewProj);

    if (!this.hasPrevVP) {
      this.prevViewProj.set(viewProj);
      this.hasPrevVP = true;
    }

    // Pack SceneUniforms (576 bytes / 144 floats)
    this.gpuFrameIndex++;
    const su = this.sceneUniformData;
    su.set(viewProj, 0);
    su.set(invViewProj, 16);
    su.set(this.prevViewProj, 32);
    su[48] = frame.vieworg[0]; su[49] = frame.vieworg[1]; su[50] = frame.vieworg[2]; su[51] = frame.clTime;
    su[52] = frame.vpn[0];     su[53] = frame.vpn[1];     su[54] = frame.vpn[2];     su[55] = frame.realtime;
    su[56] = frame.vright[0];  su[57] = frame.vright[1];  su[58] = frame.vright[2];  su[59] = this.gpuFrameIndex;
    su[60] = frame.vup[0];     su[61] = frame.vup[1];     su[62] = frame.vup[2];     su[63] = activeLights;
    su[64] = this.renderWidth; su[65] = this.renderHeight;
    su[66] = 1 / this.renderWidth; su[67] = 1 / this.renderHeight;
    su[68] = this.settings.mode;
    su[69] = this.settings.splitX;
    su[70] = this.settings.giStrength;
    su[71] = this.settings.bloomStrength;
    su[72] = frame.cshift[0]; su[73] = frame.cshift[1]; su[74] = frame.cshift[2]; su[75] = frame.cshift[3];
    su[76] = frame.inWater;
    su[77] = canRender3D ? 1.0 : 0.0;
    su[78] = this.settings.fogDensity;
    su[79] = this.settings.exposure;
    su.set(frame.lightstyles, 80);
    this.device.queue.writeBuffer(this.sceneUniformBuffer, 0, su);

    const encoder = this.device.createCommandEncoder({ label: 'QuakeFrameEncoder' });

    const pong = 1 - this.ping;
    let brushDraws = 0;
    let aliasDraws = 0;

    if (canRender3D && this.mapRes) {
      // ----------------------------------------------------------------------
      // Prepare Brush & Alias Dynamic Uniforms
      // ----------------------------------------------------------------------
      const brushInsts = bridge.readBrushInstances(frame);
      const aliasInsts = bridge.readAliasInstances(frame);

      // Slot 0 = Static World BSP (identity transform)
      const idMat = mat4Identity();
      this.brushUniformData.set(idMat, 0);
      this.brushUniformData[16] = 0; this.brushUniformData[17] = 1; this.brushUniformData[18] = 0; this.brushUniformData[19] = 0;

      let brushSlotCount = 1;
      for (const bi of brushInsts) {
        if (brushSlotCount >= MAX_BRUSH_SLOTS) break;
        const m = mat4QuakeEntity(bi.origin, bi.angles, true, 1.0);
        const off = (brushSlotCount * UNIFORM_ALIGN) / 4;
        this.brushUniformData.set(m, off);
        this.brushUniformData[off + 16] = bi.frame;
        this.brushUniformData[off + 17] = 0;
        this.brushUniformData[off + 18] = bi.effects;
        this.brushUniformData[off + 19] = 0;
        brushSlotCount++;
      }
      this.device.queue.writeBuffer(
        this.brushUniformBuffer,
        0,
        this.brushUniformData.subarray(0, (brushSlotCount * UNIFORM_ALIGN) / 4)
      );

      // Prepare Alias Model instances + Viewmodel + Volumetric Fire Emitter list
      const aliasDrawList: { gpu: AliasModelGPU; skinIdx: number; slot: number }[] = [];
      const fireList: {
        x: number; y: number; z: number;
        seed: number; hw: number; hh: number; kind: number; intensity: number; dist2: number;
      }[] = [];
      let aliasSlotCount = 0;

      const pushAlias = (ai: QFrameSnapshot['viewmodel']) => {
        if (aliasSlotCount >= MAX_ALIAS_SLOTS) return;
        const gpu = this.aliasCache.get(ai.modelId);
        if (!gpu || gpu.info.numTris === 0) return;

        let flags = ai.flags;
        const lname = gpu.info.name.toLowerCase();
        const dx = ai.origin[0] - frame.vieworg[0];
        const dy = ai.origin[1] - frame.vieworg[1];
        const dz = ai.origin[2] - frame.vieworg[2];
        const dist2 = dx * dx + dy * dy + dz * dz;
        const seed = Math.abs(Math.sin(ai.origin[0] * 0.037 + ai.origin[1] * 0.071 + ai.origin[2] * 0.113));

        if (lname === 'progs/flame.mdl') {
          flags |= QALIAS_WALL_TORCH;
          if (fireList.length < MAX_FIRES) {
            fireList.push({
              x: ai.origin[0],
              y: ai.origin[1],
              z: ai.origin[2] + 0.5,
              seed,
              hw: 9.0,
              hh: 29.0,
              kind: 0,
              intensity: 1.12,
              dist2,
            });
          }
        } else if (lname === 'progs/flame2.mdl') {
          flags |= QALIAS_STANDING_FLAME;
          if (fireList.length < MAX_FIRES) {
            // frame 0 = 6 poses (small flame), frame 1 = 11 poses (large roaring brazier bonfire!)
            const isLarge = ai.frame0 >= 6;
            fireList.push({
              x: ai.origin[0],
              y: ai.origin[1],
              z: isLarge ? ai.origin[2] - 2.0 : ai.origin[2] - 5.0,
              seed,
              hw: isLarge ? 22.0 : 10.5,
              hh: isLarge ? 50.0 : 30.0,
              kind: isLarge ? 2 : 1,
              intensity: isLarge ? 1.22 : 1.1,
              dist2,
            });
          }
        } else if (lname === 'progs/lavaball.mdl') {
          flags |= QALIAS_LAVABALL;
          if (fireList.length < MAX_FIRES) {
            fireList.push({
              x: ai.origin[0],
              y: ai.origin[1],
              z: ai.origin[2],
              seed,
              hw: 10.5,
              hh: 21.0,
              kind: 3,
              intensity: 0.95,
              dist2,
            });
          }
        }

        const scale = (flags & QALIAS_DOUBLE_EYES) ? 2.0 : 1.0;
        const m = mat4QuakeEntity(ai.origin, ai.angles, false, scale);
        const off = (aliasSlotCount * UNIFORM_ALIGN) / 4;
        this.aliasUniformData.set(m, off);
        this.aliasUniformData[off + 16] = Math.min(ai.frame0, Math.max(0, gpu.info.numPoses - 1));
        this.aliasUniformData[off + 17] = Math.min(ai.frame1, Math.max(0, gpu.info.numPoses - 1));
        this.aliasUniformData[off + 18] = ai.lerp;
        this.aliasUniformData[off + 19] = gpu.info.numVerts;
        this.aliasUniformData[off + 20] = ai.ambientLight;
        this.aliasUniformData[off + 21] = flags;
        this.aliasUniformData[off + 22] = gpu.roughness;
        this.aliasUniformData[off + 23] = gpu.metallic;

        const skinIdx = Math.min(ai.skinId, Math.max(0, gpu.skinBindGroups.length - 1));
        aliasDrawList.push({ gpu, skinIdx, slot: aliasSlotCount });
        aliasSlotCount++;
      };

      for (const ai of aliasInsts) pushAlias(ai);
      if (frame.hasViewmodel) {
        // Lift viewmodel slightly so it sits cleanly above the slim Quake HUD on every aspect ratio
        const vmOrg: [number, number, number] = [
          frame.viewmodel.origin[0] + frame.vup[0] * 1.4 - frame.vpn[0] * 1.0,
          frame.viewmodel.origin[1] + frame.vup[1] * 1.4 - frame.vpn[1] * 1.0,
          frame.viewmodel.origin[2] + frame.vup[2] * 1.4 - frame.vpn[2] * 1.0,
        ];
        pushAlias({
          ...frame.viewmodel,
          origin: vmOrg,
          flags: frame.viewmodel.flags | QALIAS_VIEWMODEL,
        });
      }
      if (aliasSlotCount > 0) {
        this.device.queue.writeBuffer(
          this.aliasUniformBuffer,
          0,
          this.aliasUniformData.subarray(0, (aliasSlotCount * UNIFORM_ALIGN) / 4)
        );
      }

      // ----------------------------------------------------------------------
      // PASS 1: Deferred G-Buffer Rasterization (World BSP + Brushes + Alias)
      // ----------------------------------------------------------------------
      const gPass = encoder.beginRenderPass({
        label: 'GBufferPass',
        colorAttachments: [
          { view: this.gAlbedoFlags.createView(), clearValue: [0, 0, 0, 0.25], loadOp: 'clear', storeOp: 'store' },
          { view: this.gNormalRough.createView(), clearValue: [0, 0, 1, 1], loadOp: 'clear', storeOp: 'store' },
          { view: this.gEmissiveMetal.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' },
          { view: this.gClassicLM.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' },
        ],
        depthStencilAttachment: {
          view: this.gDepth.createView(),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });

      // Draw World BSP + Dynamic Brush Entities
      gPass.setPipeline(this.brushPipeline);
      gPass.setBindGroup(0, this.mapRes.brushSceneBindGroup);
      gPass.setVertexBuffer(0, this.mapRes.worldVertsBuffer);

      const worldRange = this.mapRes.submodels[0];
      if (worldRange && worldRange.vertCount > 0) {
        gPass.setBindGroup(1, this.brushInstBindGroup, [0]);
        gPass.draw(worldRange.vertCount, 1, worldRange.firstVert, 0);
        brushDraws++;
      }

      for (let i = 0; i < brushInsts.length && i + 1 < brushSlotCount; i++) {
        const range = this.mapRes.submodels[brushInsts[i].submodelId];
        if (!range || range.vertCount === 0) continue;
        gPass.setBindGroup(1, this.brushInstBindGroup, [(i + 1) * UNIFORM_ALIGN]);
        gPass.draw(range.vertCount, 1, range.firstVert, 0);
        brushDraws++;
      }

      // Draw Interpolated Alias Models (Monsters, Items, Torches, Viewmodel)
      if (aliasDrawList.length > 0) {
        gPass.setPipeline(this.aliasPipeline);
        gPass.setBindGroup(0, this.aliasSceneBindGroup);
        for (const item of aliasDrawList) {
          gPass.setBindGroup(1, item.gpu.skinBindGroups[item.skinIdx], [item.slot * UNIFORM_ALIGN]);
          gPass.setVertexBuffer(0, item.gpu.uvBuffer);
          gPass.setIndexBuffer(item.gpu.indexBuffer, 'uint32');
          gPass.drawIndexed(item.gpu.info.numTris * 3);
          aliasDraws++;
        }
      }
      gPass.end();

      // ----------------------------------------------------------------------
      // PASS 2: Forward HDR Particles (depth-tested against G-Buffer depth)
      // ----------------------------------------------------------------------
      const numParticles = Math.min(frame.numParticles, MAX_PARTICLES);
      this.stats.particles = numParticles;
      if (numParticles > 0 && frame.particlesPtr) {
        this.device.queue.writeBuffer(
          this.particleBuffer,
          0,
          bridge.mod.HEAPU8.subarray(frame.particlesPtr, frame.particlesPtr + numParticles * 16)
        );
      }
      const pPass = encoder.beginRenderPass({
        label: 'HDRParticlesPass',
        colorAttachments: [
          { view: this.particleTex.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' },
        ],
        depthStencilAttachment: {
          view: this.gDepth.createView(),
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
      });
      if (numParticles > 0) {
        pPass.setPipeline(this.particlePipeline);
        pPass.setBindGroup(0, this.particleBindGroup);
        pPass.setVertexBuffer(0, this.particleBuffer);
        pPass.draw(6, numParticles);
      }
      pPass.end();

      // ----------------------------------------------------------------------
      // PASS 2b: Volumetric Procedural GPU Fires & Quake .spr Explosion Sprites
      // (Soft depth-faded against gDepth into premultiplied-alpha particleTex)
      // ----------------------------------------------------------------------
      const spriteInsts = frame.numSpriteInstances > 0 ? bridge.readSpriteInstances(frame) : [];
      const spriteDrawList: { bindGroup: GPUBindGroup; slot: number; dist2: number }[] = [];
      let spriteSlotCount = 0;

      if (spriteInsts.length > 0) {
        const sortedSprites = spriteInsts
          .map((si) => {
            const dx = si.origin[0] - frame.vieworg[0];
            const dy = si.origin[1] - frame.vieworg[1];
            const dz = si.origin[2] - frame.vieworg[2];
            return { si, dist2: dx * dx + dy * dy + dz * dz };
          })
          .sort((a, b) => b.dist2 - a.dist2);

        for (const item of sortedSprites) {
          if (spriteSlotCount >= MAX_SPRITES) break;
          const gpuSpr = this.getOrCreateSpriteGPU(bridge, item.si.pixelPtr, item.si.width, item.si.height);
          if (!gpuSpr) continue;
          const off = (spriteSlotCount * UNIFORM_ALIGN) / 4;
          this.spriteUniformData[off + 0] = item.si.origin[0];
          this.spriteUniformData[off + 1] = item.si.origin[1];
          this.spriteUniformData[off + 2] = item.si.origin[2];
          this.spriteUniformData[off + 3] = item.si.spriteType;
          this.spriteUniformData[off + 4] = item.si.left;
          this.spriteUniformData[off + 5] = item.si.right;
          this.spriteUniformData[off + 6] = item.si.down;
          this.spriteUniformData[off + 7] = item.si.up;
          spriteDrawList.push({ bindGroup: gpuSpr.bindGroup, slot: spriteSlotCount, dist2: item.dist2 });
          spriteSlotCount++;
        }
        if (spriteSlotCount > 0) {
          this.device.queue.writeBuffer(
            this.spriteUniformBuffer,
            0,
            this.spriteUniformData.subarray(0, (spriteSlotCount * UNIFORM_ALIGN) / 4)
          );
        }
      }

      const drawFires = this.settings.mode !== 2 && fireList.length > 0;
      if (drawFires) {
        fireList.sort((a, b) => b.dist2 - a.dist2);
        for (let i = 0; i < fireList.length; i++) {
          const f = fireList[i];
          const o = i * 8;
          this.fireData[o + 0] = f.x;
          this.fireData[o + 1] = f.y;
          this.fireData[o + 2] = f.z;
          this.fireData[o + 3] = f.seed;
          this.fireData[o + 4] = f.hw;
          this.fireData[o + 5] = f.hh;
          this.fireData[o + 6] = f.kind;
          this.fireData[o + 7] = f.intensity;
        }
        this.device.queue.writeBuffer(this.fireBuffer, 0, this.fireData.subarray(0, fireList.length * 8));
      }

      if (spriteDrawList.length > 0 || drawFires) {
        const fxPass = encoder.beginRenderPass({
          label: 'VolumetricFireAndSpritesPass',
          colorAttachments: [
            { view: this.particleTex.createView(), loadOp: 'load', storeOp: 'store' },
          ],
        });

        if (spriteDrawList.length > 0) {
          fxPass.setPipeline(this.spritePipeline);
          fxPass.setBindGroup(0, this.spriteSceneBindGroup);
          for (const sp of spriteDrawList) {
            fxPass.setBindGroup(1, sp.bindGroup, [sp.slot * UNIFORM_ALIGN]);
            fxPass.draw(6);
          }
        }

        if (drawFires) {
          fxPass.setPipeline(this.firePipeline);
          fxPass.setBindGroup(0, this.fireBindGroup);
          fxPass.setVertexBuffer(0, this.fireBuffer);
          fxPass.draw(6, fireList.length);
        }

        fxPass.end();
      }

      // ----------------------------------------------------------------------
      // PASS 3: Half-Res Compute Ray-Tracing (2-Ray RIS Shadows + GI/Refl)
      // ----------------------------------------------------------------------
      const wgX = Math.ceil(this.rtWidth / 8);
      const wgY = Math.ceil(this.rtHeight / 8);

      const rtPass = encoder.beginComputePass({ label: 'ComputeRaytracePass' });
      rtPass.setPipeline(this.raytracePipeline);
      rtPass.setBindGroup(0, this.rtSceneBindGroup!);
      rtPass.setBindGroup(1, this.rtGeoBindGroup!);
      rtPass.dispatchWorkgroups(wgX, wgY);
      rtPass.end();

      // ----------------------------------------------------------------------
      // PASS 4: Half-Res Temporal Reprojection + 2-Pass Edge-Aware À-Trous
      // ----------------------------------------------------------------------
      const tempPass = encoder.beginComputePass({ label: 'TemporalDenoisePass' });
      tempPass.setPipeline(this.temporalPipeline);
      tempPass.setBindGroup(0, this.temporalInBG[this.ping]);
      tempPass.setBindGroup(1, this.temporalOutBG[pong]);
      tempPass.dispatchWorkgroups(wgX, wgY);
      tempPass.end();

      if (this.settings.denoiseEnabled && this.settings.mode !== 2) {
        const aPass = encoder.beginComputePass({ label: 'AtrousSpatialPass' });
        aPass.setPipeline(this.atrousPipeline);
        aPass.setBindGroup(0, this.atrousIn1BG[pong]);
        aPass.setBindGroup(1, this.atrousOut1BG);
        aPass.dispatchWorkgroups(wgX, wgY);

        aPass.setBindGroup(0, this.atrousIn2BG);
        aPass.setBindGroup(1, this.atrousOut2BG);
        aPass.dispatchWorkgroups(wgX, wgY);

        aPass.setBindGroup(0, this.atrousIn3BG);
        aPass.setBindGroup(1, this.atrousOut3BG);
        aPass.dispatchWorkgroups(wgX, wgY);
        aPass.end();
      } else if (this.settings.mode !== 2) {
        encoder.copyTextureToTexture(
          { texture: this.histDirect[pong] },
          { texture: this.rtFinalDirect },
          [this.rtWidth, this.rtHeight]
        );
        encoder.copyTextureToTexture(
          { texture: this.histIndirect[pong] },
          { texture: this.rtFinalIndirect },
          [this.rtWidth, this.rtHeight]
        );
      }

      // ----------------------------------------------------------------------
      // PASS 5: Multi-Pass HDR Bloom (Extract + H Blur + V Blur)
      // ----------------------------------------------------------------------
      if (this.settings.mode !== 2 && this.settings.bloomStrength > 0.005) {
        const bWgX = Math.ceil(this.bloomWidth / 8);
        const bWgY = Math.ceil(this.bloomHeight / 8);
        const bPass = encoder.beginComputePass({ label: 'BloomPass' });
        bPass.setPipeline(this.bloomExtractPipeline);
        bPass.setBindGroup(0, this.bloomExtractBG);
        bPass.dispatchWorkgroups(bWgX, bWgY);

        bPass.setPipeline(this.bloomBlurPipeline);
        bPass.setBindGroup(0, this.bloomBlurHBG);
        bPass.dispatchWorkgroups(bWgX, bWgY);

        bPass.setBindGroup(0, this.bloomBlurVBG);
        bPass.dispatchWorkgroups(bWgX, bWgY);
        bPass.end();
      }
    }

    // ------------------------------------------------------------------------
    // PASS 6: Final Composite + ACES Tone Map + Split Compare + Crisp 2D HUD
    // ------------------------------------------------------------------------
    const swapView = this.context.getCurrentTexture().createView();
    const cPass = encoder.beginRenderPass({
      label: 'CompositePass',
      colorAttachments: [
        { view: swapView, clearValue: [0.02, 0.015, 0.02, 1], loadOp: 'clear', storeOp: 'store' },
      ],
    });
    cPass.setPipeline(this.compositePipeline);
    const useDenoised = this.settings.denoiseEnabled && this.settings.mode !== 2;
    cPass.setBindGroup(0, useDenoised ? this.compositeDenoisedBG : this.compositeRawBG[pong]);
    cPass.draw(3);
    cPass.end();

    this.device.queue.submit([encoder.finish()]);

    // Swap history buffers & save viewProj for next frame's temporal reprojection
    if (canRender3D) {
      this.ping = pong;
      this.prevViewProj.set(viewProj);
    }
    this.stats.brushDraws = brushDraws;
    this.stats.aliasDraws = aliasDraws;
  }
}
