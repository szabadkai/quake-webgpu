// Smoothly Interpolated Alias Model (.mdl) G-Buffer Pass
// Handles monsters, pickups, torch sconces, rockets, lavaballs, and the first-person viewmodel weapon.
// Flag bits in inst.params1.y:
//   1 = QALIAS_FULLBRIGHT (bolts, lasers, classic flames)
//   2 = QALIAS_VIEWMODEL (first-person weapon)
//   4 = WALL_TORCH (progs/flame.mdl -> sconce at localZ <= 2.2 stays metallic iron, flame > 2.2 replaced by volumetric fire in RTX!)
//   8 = STANDING_FLAME (progs/flame2.mdl -> replaced by roaring volumetric fire in RTX, intact in Classic!)
//  16 = LAVABALL (progs/lavaball.mdl -> molten basalt crust + rich magma glow)

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  prevViewProj: mat4x4<f32>,
  viewOrg: vec4<f32>,
  viewFwd: vec4<f32>,
  viewRight: vec4<f32>,
  viewUp: vec4<f32>,
  screenInfo: vec4<f32>,
  renderParams: vec4<f32>, // x = mode, y = splitX
  cshift: vec4<f32>,
  extra: vec4<f32>,
  lightstyles: array<vec4<f32>, 16>,
};

struct AliasUniform {
  modelMat: mat4x4<f32>,
  params0: vec4<f32>, // x = frame0, y = frame1, z = lerp, w = numVerts
  params1: vec4<f32>, // x = ambientLight, y = flags, z = roughness, w = metallic
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var skinSampler: sampler;

@group(1) @binding(0) var<uniform> inst: AliasUniform;
@group(1) @binding(1) var<storage, read> poses: array<f32>; // numPoses * numVerts * 6 floats (pos3, norm3)
@group(1) @binding(2) var skinAlbedo: texture_2d<f32>;
@group(1) @binding(3) var skinNRM: texture_2d<f32>;
@group(1) @binding(4) var skinEmissive: texture_2d<f32>;

struct VertexIn {
  @builtin(vertex_index) vid: u32,
  @location(0) uv: vec2<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) localZ: f32,
};

struct GBufferOut {
  @location(0) albedoFlags: vec4<f32>,
  @location(1) normalRough: vec4<f32>,
  @location(2) emissiveMetal: vec4<f32>,
  @location(3) classicLM: vec4<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
  var out: VertexOut;
  let numVerts = u32(inst.params0.w);
  let f0 = u32(inst.params0.x);
  let f1 = u32(inst.params0.y);
  let lerpT = inst.params0.z;

  let base0 = (f0 * numVerts + in.vid) * 6u;
  let base1 = (f1 * numVerts + in.vid) * 6u;

  let p0 = vec3<f32>(poses[base0 + 0u], poses[base0 + 1u], poses[base0 + 2u]);
  let n0 = vec3<f32>(poses[base0 + 3u], poses[base0 + 4u], poses[base0 + 5u]);

  let p1 = vec3<f32>(poses[base1 + 0u], poses[base1 + 1u], poses[base1 + 2u]);
  let n1 = vec3<f32>(poses[base1 + 3u], poses[base1 + 4u], poses[base1 + 5u]);

  let localPos = mix(p0, p1, lerpT);
  let localNorm = normalize(mix(n0, n1, lerpT) + vec3<f32>(0.0, 0.0, 0.0001));

  let wp = (inst.modelMat * vec4<f32>(localPos, 1.0)).xyz;
  let wn = normalize((inst.modelMat * vec4<f32>(localNorm, 0.0)).xyz);

  var cp = scene.viewProj * vec4<f32>(wp, 1.0);

  // Compress viewmodel depth into [0, 0.14] so the player weapon never clips through walls
  let flags = u32(inst.params1.y);
  if ((flags & 2u) != 0u) {
    cp.z = cp.z * 0.14;
  }

  out.clipPos = cp;
  out.worldPos = wp;
  out.worldNormal = wn;
  out.uv = in.uv;
  out.localZ = localPos.z;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> GBufferOut {
  // Sample all textures in uniform control flow BEFORE any discard branches
  let albedo = textureSample(skinAlbedo, skinSampler, in.uv).rgb;
  let nrm = textureSample(skinNRM, skinSampler, in.uv);
  let emTex = textureSample(skinEmissive, skinSampler, in.uv);

  let flags = u32(inst.params1.y);
  let isWallTorch = (flags & 4u) != 0u;
  let isStandingFlame = (flags & 8u) != 0u;
  let isLavaball = (flags & 16u) != 0u;

  let mode = u32(scene.renderParams.x);
  let screenUv = in.clipPos.xy * scene.screenInfo.zw;
  let isRtxSide = (mode == 0u) || (mode == 1u) || (mode == 3u && screenUv.x >= scene.renderParams.y);

  // In RTX modes, replace the spiky 1996 flame polygons with our Volumetric GPU Fire pass
  // while keeping the crisp metallic iron wall sconce (localZ <= 2.2) intact!
  if (isRtxSide && (isStandingFlame || (isWallTorch && in.localZ > 2.2))) {
    discard;
  }

  var out: GBufferOut;
  let N = normalize(in.worldNormal);
  let isSconce = isWallTorch && in.localZ <= 2.2;
  let isFullbright = ((flags & 1u) != 0u) && !isSconce;
  let isViewmodel = (flags & 2u) != 0u;

  // Classic Quake directional shading fallback for classic mode & ambient floor
  let sunDir = normalize(vec3<f32>(0.4, 0.3, 0.85));
  let baseAmb = select(inst.params1.x, 0.95, isSconce);
  let classicShade = baseAmb * (0.65 + 0.55 * max(dot(N, sunDir), 0.0));

  var emissive = emTex.rgb * emTex.a * 2.2;
  var outAlbedo = albedo;
  var roughness = clamp(mix(nrm.z, inst.params1.z, 0.45), 0.14, 0.92);
  var metallic = clamp(mix(nrm.w, inst.params1.w, 0.5), 0.0, 0.95);

  if (isSconce) {
    // Dark forged iron/bronze wall torch sconce — NEVER glows like a lightbulb!
    emissive = vec3<f32>(0.0);
    roughness = 0.44;
    metallic = 0.65;
  } else if (isLavaball) {
    // Molten volcanic boulder: cracked dark crust + saturated glowing magma veins (no whiteout!)
    let luma = dot(albedo, vec3<f32>(0.3, 0.59, 0.11));
    let vein = smoothstep(0.10, 0.55, luma);
    outAlbedo = albedo * 0.45;
    emissive = pow(max(albedo, vec3<f32>(0.001)), vec3<f32>(0.88, 1.32, 1.85)) * mix(0.45, 2.1, vein);
  } else if (isFullbright) {
    // Saturated fullbright (bolts, lasers, classic flames) without blowing out to white
    emissive = max(emissive, pow(max(albedo, vec3<f32>(0.001)), vec3<f32>(0.95, 1.08, 1.2)) * 1.85);
  }

  var flagVal = 0.0;
  if (isViewmodel) {
    flagVal = 0.75; // Viewmodel marker: skip world shadow self-occlusion
  } else if (isFullbright) {
    flagVal = 1.0;  // Self-luminous model (bolt/laser/lavaball)
  }

  out.albedoFlags = vec4<f32>(outAlbedo, flagVal);
  out.normalRough = vec4<f32>(N, roughness);
  out.emissiveMetal = vec4<f32>(emissive, metallic);
  out.classicLM = vec4<f32>(vec3<f32>(classicShade), 0.0);
  return out;
}
