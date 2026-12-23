// World BSP & Brush Model G-Buffer Raster Pass
// Outputs 4 G-Buffer targets + depth32float for our Compute Ray-Tracing & PBR pipeline.

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  prevViewProj: mat4x4<f32>,
  viewOrg: vec4<f32>,       // xyz = camera world pos, w = cl_time
  viewFwd: vec4<f32>,       // xyz = vpn, w = realtime
  viewRight: vec4<f32>,     // xyz = vright, w = frameIndex (as f32)
  viewUp: vec4<f32>,        // xyz = vup, w = numLights (as f32)
  screenInfo: vec4<f32>,    // xy = width, height, zw = invWidth, invHeight
  renderParams: vec4<f32>,  // x = mode (0..3), y = splitX, z = rtBounceStrength, w = bloomStrength
  cshift: vec4<f32>,        // rgba screen tint
  extra: vec4<f32>,         // x = inWater, y = sunIntensity, z = fogDensity, w = classicMix
  lightstyles: array<vec4<f32>, 16>, // 64 lightstyle floats packed into 16 vec4s
};

struct BrushUniform {
  modelMat: mat4x4<f32>,
  frameInfo: vec4<f32>,     // x = entity frame (for alt_anim), y = isWorld, z = effects, w = pad
};

struct TexMeta {
  animNext: i32,
  altAnim: i32,
  flags: u32,
  emissiveBoost100: i32,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var albedoAtlas: texture_2d<f32>;
@group(0) @binding(2) var nrmAtlas: texture_2d<f32>;
@group(0) @binding(3) var emissiveAtlas: texture_2d<f32>;
@group(0) @binding(4) var lightmapAtlas: texture_2d<f32>;
@group(0) @binding(5) var atlasSampler: sampler;
@group(0) @binding(6) var lmSampler: sampler;
@group(0) @binding(7) var<storage, read> texRects: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> texMeta: array<TexMeta>;

@group(1) @binding(0) var<uniform> brush: BrushUniform;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) texId: u32,
  @location(2) normal: vec3<f32>,
  @location(3) surfFlags: u32,
  @location(4) tangent: vec3<f32>,
  @location(5) stylesPacked: u32,
  @location(6) uv: vec2<f32>,
  @location(7) lmUv: vec2<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) worldTangent: vec3<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) lmUv: vec2<f32>,
  @location(5) @interpolate(flat) texId: u32,
  @location(6) @interpolate(flat) surfFlags: u32,
  @location(7) @interpolate(flat) stylesPacked: u32,
};

struct GBufferOut {
  @location(0) albedoFlags: vec4<f32>,
  @location(1) normalRough: vec4<f32>,
  @location(2) emissiveMetal: vec4<f32>,
  @location(3) classicLM: vec4<f32>,
};

fn getLightstyle(idx: u32) -> f32 {
  if (idx >= 64u) {
    return 0.0;
  }
  let v = scene.lightstyles[idx >> 2u];
  let c = idx & 3u;
  if (c == 0u) { return v.x; }
  if (c == 1u) { return v.y; }
  if (c == 2u) { return v.z; }
  return v.w;
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
  var out: VertexOut;
  let wp = (brush.modelMat * vec4<f32>(in.pos, 1.0)).xyz;
  let wn = normalize((brush.modelMat * vec4<f32>(in.normal, 0.0)).xyz);
  let wt = normalize((brush.modelMat * vec4<f32>(in.tangent, 0.0)).xyz);

  out.clipPos = scene.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = wn;
  out.worldTangent = wt;
  out.uv = in.uv;
  out.lmUv = in.lmUv;
  out.texId = in.texId;
  out.surfFlags = in.surfFlags;
  out.stylesPacked = in.stylesPacked;
  return out;
}

fn resolveAnimatedTex(baseId: u32) -> u32 {
  var tid = baseId;
  let meta0 = texMeta[tid];
  if (brush.frameInfo.x > 0.5 && meta0.altAnim >= 0) {
    tid = u32(meta0.altAnim);
  }
  // Quake texture animation cycles at 5 Hz through anim_next chain
  let steps = u32(max(0.0, floor(scene.viewOrg.w * 5.0))) % 10u;
  var cur = tid;
  for (var i = 0u; i < 10u; i = i + 1u) {
    if (i >= steps) { break; }
    let nxt = texMeta[cur].animNext;
    if (nxt < 0) { break; }
    cur = u32(nxt);
  }
  return cur;
}

@fragment
fn fs_main(in: VertexOut) -> GBufferOut {
  var out: GBufferOut;
  let t = scene.viewOrg.w;
  let flags = in.surfFlags;

  // Compute screen-space derivatives in uniform control flow BEFORE branches
  let rawDdx = dpdx(in.uv);
  let rawDdy = dpdy(in.uv);

  let tid = resolveAnimatedTex(in.texId);
  let rect = texRects[tid];
  let tMeta = texMeta[tid];

  // Turbulent water/lava/slime/teleporter UV warp
  var uv = in.uv;
  let isSky = (flags & 1u) != 0u;
  let isWater = (flags & 2u) != 0u;
  let isLava = (flags & 4u) != 0u;
  let isSlime = (flags & 8u) != 0u;
  let isTele = (flags & 16u) != 0u;
  let isTurb = (flags & 32u) != 0u;

  if (isTurb) {
    let phase = t * 2.2;
    let warp = vec2<f32>(
      sin(uv.y * 6.28318 + phase) * 0.065,
      cos(uv.x * 6.28318 + phase * 1.13) * 0.065
    );
    uv = uv + warp;
  }

  let tiledUv = fract(uv);
  let atlasUv = rect.xy + tiledUv * rect.zw;
  let gradX = rawDdx * rect.zw;
  let gradY = rawDdy * rect.zw;

  let albedo = textureSampleGrad(albedoAtlas, atlasSampler, atlasUv, gradX, gradY).rgb;
  let nrmSample = textureSampleGrad(nrmAtlas, atlasSampler, atlasUv, gradX, gradY);
  let emissiveTex = textureSampleGrad(emissiveAtlas, atlasSampler, atlasUv, gradX, gradY);
  let lmSample = textureSample(lightmapAtlas, lmSampler, in.lmUv);

  if (isSky) {
    out.albedoFlags = vec4<f32>(albedo, 0.25); // 0.25 = SKY marker
    out.normalRough = vec4<f32>(normalize(in.worldNormal), 1.0);
    out.emissiveMetal = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.classicLM = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    return out;
  }

  // Reconstruct tangent-space normal and transform to world space
  let N = normalize(in.worldNormal);
  let T = normalize(in.worldTangent - N * dot(in.worldTangent, N));
  let B = normalize(cross(N, T));

  // Smoothly damp high-frequency tangent normal perturbation with distance to prevent oblique shimmer
  let camDist = length(in.worldPos - scene.viewOrg.xyz);
  let nrmFade = clamp(1.0 - (camDist - 120.0) / 700.0, 0.22, 1.0);
  var tsN = vec3<f32>((nrmSample.x * 2.0 - 1.0) * nrmFade, (nrmSample.y * 2.0 - 1.0) * nrmFade, 1.0);
  tsN.z = sqrt(max(0.05, 1.0 - dot(tsN.xy, tsN.xy)));

  // Animated water/slime surface ripples
  if (isWater || isSlime) {
    let w1 = sin(in.worldPos.x * 0.08 + t * 2.6) * cos(in.worldPos.y * 0.08 - t * 2.1);
    let w2 = cos((in.worldPos.x + in.worldPos.y) * 0.11 - t * 3.1);
    tsN.x = tsN.x * 0.4 + w1 * 0.14;
    tsN.y = tsN.y * 0.4 + w2 * 0.14;
    tsN = normalize(tsN);
  }

  let worldN = normalize(T * tsN.x + B * tsN.y + N * tsN.z);
  let roughness = clamp(nrmSample.z, 0.04, 0.98);
  let metallic = clamp(nrmSample.w, 0.0, 1.0);

  // Evaluate 4-channel animated Quake lightmap
  var lm = 0.0;
  let noLM = (flags & 128u) != 0u;
  if (noLM) {
    lm = 1.0;
  } else {
    let s0 = in.stylesPacked & 255u;
    let s1 = (in.stylesPacked >> 8u) & 255u;
    let s2 = (in.stylesPacked >> 16u) & 255u;
    let s3 = (in.stylesPacked >> 24u) & 255u;
    lm = lmSample.r * getLightstyle(s0)
       + lmSample.g * getLightstyle(s1)
       + lmSample.b * getLightstyle(s2)
       + lmSample.a * getLightstyle(s3);
    // Quake software renderer overbright scale (2x lightmap boost)
    lm = lm * 1.9;
  }

  // Emissive radiance (fullbright palette pixels 224..254 + glowing surfaces)
  let boost = max(1.0, f32(tMeta.emissiveBoost100) * 0.01);
  var emissive = emissiveTex.rgb * emissiveTex.a * boost * 1.65;
  if (isLava) {
    let pulse = 0.85 + 0.25 * sin(t * 3.4 + in.worldPos.x * 0.04 + in.worldPos.y * 0.04);
    emissive = max(emissive, albedo * vec3<f32>(3.6, 1.35, 0.25) * pulse);
  } else if (isSlime) {
    let pulse = 0.85 + 0.2 * sin(t * 2.5 + in.worldPos.x * 0.05);
    emissive = max(emissive, albedo * vec3<f32>(0.5, 2.2, 0.3) * pulse);
  } else if (isTele) {
    let pulse = 0.9 + 0.3 * sin(t * 5.0 + in.worldPos.z * 0.06);
    emissive = max(emissive, albedo * vec3<f32>(1.4, 1.2, 2.8) * pulse);
  }

  // Flag alpha encoding: 0.0 = standard solid, 0.5 = liquid/turb
  let flagVal = select(0.0, 0.5, isWater || isLava || isSlime || isTele);

  out.albedoFlags = vec4<f32>(albedo, flagVal);
  out.normalRough = vec4<f32>(worldN, roughness);
  out.emissiveMetal = vec4<f32>(emissive, metallic);
  out.classicLM = vec4<f32>(vec3<f32>(lm), select(0.0, 1.0, isWater));
  return out;
}
