import {
  QSURF_LAVA,
  QSURF_SLIME,
  QSURF_TELEPORT,
  QSURF_WATER,
  type QTextureInfo,
  type QMapLight,
} from '../engine/quakeBridge';

export interface MaterialClass {
  roughness: number;
  metallic: number;
  normalStrength: number;
  emissiveBoost: number;
  emissiveTint: [number, number, number];
}

export interface MegaAtlasResult {
  width: number;
  height: number;
  albedoTexture: GPUTexture;
  normalRoughMetalTexture: GPUTexture;
  emissiveTexture: GPUTexture;
  // Per-texture UV rect in atlas: [u0, v0, du, dv] + [animNext, altAnim, flags, pad]
  texRectsData: Float32Array;
  texMetaData: Int32Array;
  texRectsBuffer: GPUBuffer;
  texMetaBuffer: GPUBuffer;
  avgEmissivePerTex: Float32Array; // vec4[numTextures]: rgb avg emissive, a = strength
}

export function classifyQuakeMaterial(name: string, flags: number): MaterialClass {
  const n = name.toLowerCase();
  if (flags & QSURF_LAVA) {
    return { roughness: 0.35, metallic: 0.0, normalStrength: 1.4, emissiveBoost: 3.4, emissiveTint: [1.0, 0.36, 0.06] };
  }
  if (flags & QSURF_SLIME) {
    return { roughness: 0.14, metallic: 0.05, normalStrength: 0.9, emissiveBoost: 2.2, emissiveTint: [0.35, 1.0, 0.18] };
  }
  if (flags & QSURF_TELEPORT) {
    return { roughness: 0.08, metallic: 0.25, normalStrength: 1.0, emissiveBoost: 3.0, emissiveTint: [0.75, 0.65, 1.0] };
  }
  if (flags & QSURF_WATER) {
    return { roughness: 0.05, metallic: 0.08, normalStrength: 0.8, emissiveBoost: 0.0, emissiveTint: [0, 0, 0] };
  }
  if (n.includes('window') || n.includes('glass') || n.includes('mirror')) {
    return { roughness: 0.12, metallic: 0.18, normalStrength: 0.7, emissiveBoost: 0.4, emissiveTint: [0.85, 0.92, 1.0] };
  }
  if (
    n.includes('metal') ||
    n.includes('cop') ||
    n.includes('plat') ||
    n.includes('door') ||
    n.includes('tech') ||
    n.includes('comp') ||
    n.includes('slip') ||
    n.includes('switch') ||
    n.startsWith('+')
  ) {
    return { roughness: 0.36, metallic: 0.68, normalStrength: 0.72, emissiveBoost: 1.4, emissiveTint: [1.0, 1.0, 1.0] };
  }
  if (n.includes('tlight') || n.includes('light') || n.includes('flame') || n.includes('exit')) {
    return { roughness: 0.22, metallic: 0.3, normalStrength: 1.0, emissiveBoost: 3.2, emissiveTint: [1.0, 0.95, 0.85] };
  }
  if (n.includes('wood') || n.includes('crate') || n.includes('box')) {
    return { roughness: 0.74, metallic: 0.02, normalStrength: 0.85, emissiveBoost: 0.4, emissiveTint: [1, 1, 1] };
  }
  if (n.includes('floor') || n.includes('tile') || n.includes('marble') || n.includes('city')) {
    return { roughness: 0.38, metallic: 0.12, normalStrength: 0.70, emissiveBoost: 0.8, emissiveTint: [1, 1, 1] };
  }
  // Classic Gothic stone / dungeon brick / wizard rock
  return { roughness: 0.60, metallic: 0.06, normalStrength: 0.90, emissiveBoost: 1.0, emissiveTint: [1, 1, 1] };
}

// Convert a single indexed Quake 8-bit texture into Albedo, Normal/Rough/Metal, and Emissive RGBA8 buffers
export function synthesizePBRFromIndexed(
  indices: Uint8Array,
  width: number,
  height: number,
  paletteRGBA: Uint8Array,
  mat: MaterialClass,
  isSpriteOrSkin = false
): {
  albedo: Uint8Array<ArrayBuffer>;
  nrm: Uint8Array<ArrayBuffer>;
  emissive: Uint8Array<ArrayBuffer>;
  avgEmissive: [number, number, number, number];
} {
  const count = width * height;
  const albedo = new Uint8Array(count * 4);
  const nrm = new Uint8Array(count * 4);
  const emissive = new Uint8Array(count * 4);
  const luma = new Float32Array(count);

  let sumEr = 0, sumEg = 0, sumEb = 0;

  for (let i = 0; i < count; i++) {
    const idx = indices[i];
    const pr = paletteRGBA[idx * 4 + 0];
    const pg = paletteRGBA[idx * 4 + 1];
    const pb = paletteRGBA[idx * 4 + 2];
    const pa = isSpriteOrSkin && idx === 255 ? 0 : 255;

    albedo[i * 4 + 0] = pr;
    albedo[i * 4 + 1] = pg;
    albedo[i * 4 + 2] = pb;
    albedo[i * 4 + 3] = pa;

    const L = (0.299 * pr + 0.587 * pg + 0.114 * pb) / 255.0;
    luma[i] = L;

    // Quake palette indices 224..254 are authentic fullbright / self-illuminated pixels!
    const isFullbright = idx >= 224 && idx < 255;
    let er = 0, eg = 0, eb = 0;
    if (mat.emissiveBoost > 2.0 && !isSpriteOrSkin) {
      // Whole-surface emitters like lava, slime, teleport, ceiling light panels
      const mask = isFullbright ? 1.0 : Math.pow(Math.max(0.25, L), 1.2);
      er = Math.min(255, Math.round(pr * mask * mat.emissiveTint[0]));
      eg = Math.min(255, Math.round(pg * mask * mat.emissiveTint[1]));
      eb = Math.min(255, Math.round(pb * mask * mat.emissiveTint[2]));
    } else if (isFullbright) {
      er = pr;
      eg = pg;
      eb = pb;
    }
    emissive[i * 4 + 0] = er;
    emissive[i * 4 + 1] = eg;
    emissive[i * 4 + 2] = eb;
    emissive[i * 4 + 3] = isFullbright || mat.emissiveBoost > 2.0 ? 255 : 0;

    sumEr += er / 255;
    sumEg += eg / 255;
    sumEb += eb / 255;
  }

  // Sobel 3x3 height-to-normal + luminance-modulated roughness
  const strength = mat.normalStrength;
  for (let y = 0; y < height; y++) {
    const ym = (y - 1 + height) % height;
    const yp = (y + 1) % height;
    for (let x = 0; x < width; x++) {
      const xm = (x - 1 + width) % width;
      const xp = (x + 1) % width;

      const tl = luma[ym * width + xm];
      const tc = luma[ym * width + x];
      const tr = luma[ym * width + xp];
      const ml = luma[y * width + xm];
      const mc = luma[y * width + x];
      const mr = luma[y * width + xp];
      const bl = luma[yp * width + xm];
      const bc = luma[yp * width + x];
      const br = luma[yp * width + xp];

      const gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
      const gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);

      let nx = -gx * strength;
      let ny = -gy * strength;
      let nz = 1.0;
      const invLen = 1.0 / Math.sqrt(nx * nx + ny * ny + nz * nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      // Dark cracks/grout are rougher, raised smooth surfaces are glossier
      const roughVar = mat.roughness + (0.45 - mc) * 0.34;
      const rough = Math.max(0.05, Math.min(0.96, roughVar));
      const metal = Math.max(0.0, Math.min(1.0, mat.metallic * (0.75 + 0.35 * mc)));

      const i4 = (y * width + x) * 4;
      nrm[i4 + 0] = Math.round((nx * 0.5 + 0.5) * 255);
      nrm[i4 + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      nrm[i4 + 2] = Math.round(rough * 255);
      nrm[i4 + 3] = Math.round(metal * 255);
    }
  }

  const invCount = 1.0 / Math.max(1, count);
  return {
    albedo,
    nrm,
    emissive,
    avgEmissive: [
      sumEr * invCount * mat.emissiveBoost,
      sumEg * invCount * mat.emissiveBoost,
      sumEb * invCount * mat.emissiveBoost,
      mat.emissiveBoost,
    ],
  };
}

// Shelf-pack all map textures into a 2048x2048 Mega-Atlas with 4px wrapped padding
// so both the rasterizer and compute raytracer can sample every texture in 1 bind!
export function buildMapMegaAtlas(
  device: GPUDevice,
  textures: QTextureInfo[],
  heapU8: Uint8Array,
  paletteRGBA: Uint8Array
): MegaAtlasResult {
  const ATLAS_W = 2048;
  const ATLAS_H = 2048;
  const PAD = 4;

  const albedoData = new Uint8Array(ATLAS_W * ATLAS_H * 4);
  const nrmData = new Uint8Array(ATLAS_W * ATLAS_H * 4);
  const emissiveData = new Uint8Array(ATLAS_W * ATLAS_H * 4);

  // Default normal (0, 0, 1) and roughness 0.6
  for (let i = 0; i < ATLAS_W * ATLAS_H; i++) {
    nrmData[i * 4 + 0] = 128;
    nrmData[i * 4 + 1] = 128;
    nrmData[i * 4 + 2] = 153;
    nrmData[i * 4 + 3] = 0;
  }

  const count = Math.max(1, textures.length);
  const texRectsData = new Float32Array(count * 4);
  const texMetaData = new Int32Array(count * 4);
  const avgEmissivePerTex = new Float32Array(count * 4);

  // Sort placement order by height descending for tight shelf packing
  const order = textures.map((t, i) => i).sort((a, b) => textures[b].height - textures[a].height);

  let curX = 0;
  let curY = 0;
  let rowH = 0;

  for (const idx of order) {
    const t = textures[idx];
    const w = Math.max(1, Math.min(512, t.width));
    const h = Math.max(1, Math.min(512, t.height));
    const pw = w + PAD * 2;
    const ph = h + PAD * 2;

    if (curX + pw > ATLAS_W) {
      curX = 0;
      curY += rowH;
      rowH = 0;
    }
    if (curY + ph > ATLAS_H) {
      // Fallback: place at (0,0) if absurdly huge custom texture pack
      texRectsData[idx * 4 + 0] = PAD / ATLAS_W;
      texRectsData[idx * 4 + 1] = PAD / ATLAS_H;
      texRectsData[idx * 4 + 2] = 16 / ATLAS_W;
      texRectsData[idx * 4 + 3] = 16 / ATLAS_H;
      continue;
    }

    const ox = curX + PAD;
    const oy = curY + PAD;
    curX += pw;
    if (ph > rowH) rowH = ph;

    const src = heapU8.subarray(t.pixelPtr, t.pixelPtr + w * h);
    const mat = classifyQuakeMaterial(t.name, t.flags);
    const pbr = synthesizePBRFromIndexed(src, w, h, paletteRGBA, mat, false);

    avgEmissivePerTex[idx * 4 + 0] = pbr.avgEmissive[0];
    avgEmissivePerTex[idx * 4 + 1] = pbr.avgEmissive[1];
    avgEmissivePerTex[idx * 4 + 2] = pbr.avgEmissive[2];
    avgEmissivePerTex[idx * 4 + 3] = pbr.avgEmissive[3];

    // Copy tile + wrapped 4px border padding for seamless fract(uv) tiling & filtering
    for (let py = -PAD; py < h + PAD; py++) {
      const sy = ((py % h) + h) % h;
      const dy = oy + py;
      for (let px = -PAD; px < w + PAD; px++) {
        const sx = ((px % w) + w) % w;
        const dx = ox + px;
        const s4 = (sy * w + sx) * 4;
        const d4 = (dy * ATLAS_W + dx) * 4;

        albedoData[d4 + 0] = pbr.albedo[s4 + 0];
        albedoData[d4 + 1] = pbr.albedo[s4 + 1];
        albedoData[d4 + 2] = pbr.albedo[s4 + 2];
        albedoData[d4 + 3] = 255;

        nrmData[d4 + 0] = pbr.nrm[s4 + 0];
        nrmData[d4 + 1] = pbr.nrm[s4 + 1];
        nrmData[d4 + 2] = pbr.nrm[s4 + 2];
        nrmData[d4 + 3] = pbr.nrm[s4 + 3];

        emissiveData[d4 + 0] = pbr.emissive[s4 + 0];
        emissiveData[d4 + 1] = pbr.emissive[s4 + 1];
        emissiveData[d4 + 2] = pbr.emissive[s4 + 2];
        emissiveData[d4 + 3] = pbr.emissive[s4 + 3];
      }
    }

    texRectsData[idx * 4 + 0] = ox / ATLAS_W;
    texRectsData[idx * 4 + 1] = oy / ATLAS_H;
    texRectsData[idx * 4 + 2] = w / ATLAS_W;
    texRectsData[idx * 4 + 3] = h / ATLAS_H;

    texMetaData[idx * 4 + 0] = t.animNext;
    texMetaData[idx * 4 + 1] = t.altAnim;
    texMetaData[idx * 4 + 2] = t.flags;
    texMetaData[idx * 4 + 3] = Math.round(mat.emissiveBoost * 100);
  }

  // Generate 3 wrapped mip levels (2048 -> 1024 -> 512).
  // Because every tile has PAD=4 wrapped border pixels, 2x2 and 4x4 downsampling stays strictly
  // inside each tile's wrapped border (zero cross-tile bleeding!) while killing distant/oblique shimmer.
  const MIP_LEVELS = 3;

  const downsampleSRGB = (src: Uint8Array, sw: number, sh: number): Uint8Array<ArrayBuffer> => {
    const dw = sw >> 1;
    const dh = sh >> 1;
    const dst = new Uint8Array(dw * dh * 4);
    for (let y = 0; y < dh; y++) {
      const sy = y * 2;
      for (let x = 0; x < dw; x++) {
        const sx = x * 2;
        const i00 = (sy * sw + sx) * 4;
        const i10 = (sy * sw + sx + 1) * 4;
        const i01 = ((sy + 1) * sw + sx) * 4;
        const i11 = ((sy + 1) * sw + sx + 1) * 4;
        const d = (y * dw + x) * 4;
        for (let c = 0; c < 3; c++) {
          const lin =
            0.25 *
            (Math.pow(src[i00 + c] / 255, 2.2) +
              Math.pow(src[i10 + c] / 255, 2.2) +
              Math.pow(src[i01 + c] / 255, 2.2) +
              Math.pow(src[i11 + c] / 255, 2.2));
          dst[d + c] = Math.min(255, Math.round(Math.pow(lin, 1 / 2.2) * 255));
        }
        dst[d + 3] = Math.round(0.25 * (src[i00 + 3] + src[i10 + 3] + src[i01 + 3] + src[i11 + 3]));
      }
    }
    return dst;
  };

  // Toksvig normal-variance mipmap downsample: averages normals & widens roughness where normals vary!
  const downsampleNRM = (src: Uint8Array, sw: number, sh: number): Uint8Array<ArrayBuffer> => {
    const dw = sw >> 1;
    const dh = sh >> 1;
    const dst = new Uint8Array(dw * dh * 4);
    for (let y = 0; y < dh; y++) {
      const sy = y * 2;
      for (let x = 0; x < dw; x++) {
        const sx = x * 2;
        const idxs = [
          (sy * sw + sx) * 4,
          (sy * sw + sx + 1) * 4,
          ((sy + 1) * sw + sx) * 4,
          ((sy + 1) * sw + sx + 1) * 4,
        ];
        let ax = 0, ay = 0, az = 0, rSum = 0, mSum = 0;
        for (const i of idxs) {
          const nx = (src[i + 0] / 255) * 2 - 1;
          const ny = (src[i + 1] / 255) * 2 - 1;
          const nz = Math.sqrt(Math.max(0.01, 1 - nx * nx - ny * ny));
          ax += nx;
          ay += ny;
          az += nz;
          rSum += src[i + 2] / 255;
          mSum += src[i + 3] / 255;
        }
        ax *= 0.25;
        ay *= 0.25;
        az *= 0.25;
        const avgLen = Math.min(1.0, Math.sqrt(ax * ax + ay * ay + az * az));
        const invLen = avgLen > 0.001 ? 1 / avgLen : 1;
        const nx = ax * invLen;
        const ny = ay * invLen;
        const baseR = rSum * 0.25;
        // Toksvig roughness widening kills distant normal-map specular sparkle
        const toksvigVar = Math.max(0, 1 - avgLen);
        const rough = Math.min(0.96, Math.sqrt(baseR * baseR + toksvigVar * 1.4));
        const d = (y * dw + x) * 4;
        dst[d + 0] = Math.max(0, Math.min(255, Math.round((nx * 0.5 + 0.5) * 255)));
        dst[d + 1] = Math.max(0, Math.min(255, Math.round((ny * 0.5 + 0.5) * 255)));
        dst[d + 2] = Math.round(rough * 255);
        dst[d + 3] = Math.round((mSum * 0.25) * 255);
      }
    }
    return dst;
  };

  const makeMipTex = (
    baseData: Uint8Array<ArrayBuffer>,
    format: GPUTextureFormat,
    label: string,
    isNrm: boolean
  ) => {
    const tex = device.createTexture({
      label,
      size: [ATLAS_W, ATLAS_H],
      mipLevelCount: MIP_LEVELS,
      format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    let cur = baseData;
    let cw = ATLAS_W;
    let ch = ATLAS_H;
    for (let mip = 0; mip < MIP_LEVELS; mip++) {
      device.queue.writeTexture(
        { texture: tex, mipLevel: mip },
        cur,
        { bytesPerRow: cw * 4, rowsPerImage: ch },
        [cw, ch]
      );
      if (mip + 1 < MIP_LEVELS) {
        cur = isNrm ? downsampleNRM(cur, cw, ch) : downsampleSRGB(cur, cw, ch);
        cw >>= 1;
        ch >>= 1;
      }
    }
    return tex;
  };

  const albedoTexture = makeMipTex(albedoData, 'rgba8unorm-srgb', 'QuakeAlbedoMegaAtlas', false);
  const normalRoughMetalTexture = makeMipTex(nrmData, 'rgba8unorm', 'QuakeNRMMegaAtlas', true);
  const emissiveTexture = makeMipTex(emissiveData, 'rgba8unorm-srgb', 'QuakeEmissiveMegaAtlas', false);

  const texRectsBuffer = device.createBuffer({
    label: 'TexRectsBuffer',
    size: Math.max(64, texRectsData.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(texRectsBuffer, 0, texRectsData);

  const texMetaBuffer = device.createBuffer({
    label: 'TexMetaBuffer',
    size: Math.max(64, texMetaData.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(texMetaBuffer, 0, texMetaData);

  return {
    width: ATLAS_W,
    height: ATLAS_H,
    albedoTexture,
    normalRoughMetalTexture,
    emissiveTexture,
    texRectsData,
    texMetaData,
    texRectsBuffer,
    texMetaBuffer,
    avgEmissivePerTex,
  };
}

// Synthesize extra area-emitter point lights directly from lava, slime, and teleporter geometry
// so molten lava pits and slipgate portals cast fiery / cyan real-time ray-traced light & shadows!
export function extractEmissiveSurfaceLights(
  worldVertsF32: Float32Array,
  worldVertsU32: Uint32Array,
  worldTriCount: number
): QMapLight[] {
  const candidates: QMapLight[] = [];
  const stride = 16; // 64 bytes = 16 f32/u32 per QWorldVertex

  for (let t = 0; t < worldTriCount; t++) {
    const i0 = (t * 3 + 0) * stride;
    const i1 = (t * 3 + 1) * stride;
    const i2 = (t * 3 + 2) * stride;
    const flags = worldVertsU32[i0 + 7];
    if (!(flags & (QSURF_LAVA | QSURF_SLIME | QSURF_TELEPORT))) continue;

    const cx = (worldVertsF32[i0 + 0] + worldVertsF32[i1 + 0] + worldVertsF32[i2 + 0]) / 3;
    const cy = (worldVertsF32[i0 + 1] + worldVertsF32[i1 + 1] + worldVertsF32[i2 + 1]) / 3;
    const cz = (worldVertsF32[i0 + 2] + worldVertsF32[i1 + 2] + worldVertsF32[i2 + 2]) / 3;
    const nx = worldVertsF32[i0 + 4];
    const ny = worldVertsF32[i0 + 5];
    const nz = worldVertsF32[i0 + 6];

    // Offset slightly off the surface so shadow rays don't self-occlude
    const ox = cx + nx * 18;
    const oy = cy + ny * 18;
    const oz = cz + nz * 18;

    // Spatial deduplication within 140 Quake units so lava pools get clean evenly spaced emitters
    let tooClose = false;
    for (const c of candidates) {
      const dx = c.origin[0] - ox;
      const dy = c.origin[1] - oy;
      const dz = c.origin[2] - oz;
      if (dx * dx + dy * dy + dz * dz < 140 * 140) {
        tooClose = true;
        break;
      }
    }
    if (tooClose) continue;

    if (flags & QSURF_LAVA) {
      candidates.push({
        origin: [ox, oy, oz],
        radius: 340,
        color: [1.0, 0.32, 0.05],
        intensity: 1.9,
        style: 0,
        sourceRadius: 28,
      });
    } else if (flags & QSURF_SLIME) {
      candidates.push({
        origin: [ox, oy, oz],
        radius: 260,
        color: [0.3, 1.0, 0.16],
        intensity: 1.35,
        style: 0,
        sourceRadius: 24,
      });
    } else if (flags & QSURF_TELEPORT) {
      candidates.push({
        origin: [ox, oy, oz],
        radius: 300,
        color: [0.55, 0.65, 1.0],
        intensity: 1.8,
        style: 0,
        sourceRadius: 20,
      });
    }
    if (candidates.length >= 48) break;
  }

  return candidates;
}
