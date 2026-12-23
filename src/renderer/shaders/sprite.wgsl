// Quake 1 Sprite (.spr) Billboard Pass (progs/s_explod.spr, progs/s_bubble.spr, progs/s_light.spr)
// Renders Classic pixel-art sprites in Classic mode, and HDR glowing fiery blasts with soft depth fade in RTX modes!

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

struct SpriteUniform {
  originType: vec4<f32>, // xyz = world origin, w = spriteType
  bounds: vec4<f32>,     // x = left, y = right, z = down, w = up
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) worldPos: vec3<f32>,
  @location(2) @interpolate(flat) halfSpan: f32,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var gDepth: texture_depth_2d;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var nearestSampler: sampler;

@group(1) @binding(0) var<uniform> spr: SpriteUniform;
@group(1) @binding(1) var spriteTex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
  var out: VertexOut;

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 0.0)
  );
  let uv = corners[vid % 6u];

  // Quake sprite bounds: left..right along vright, down..up along vup
  let xOff = mix(spr.bounds.x, spr.bounds.y, uv.x);
  let yOff = mix(spr.bounds.w, spr.bounds.z, uv.y);

  let wp = spr.originType.xyz
         + scene.viewRight.xyz * xOff
         + scene.viewUp.xyz * yOff;

  out.clipPos = scene.viewProj * vec4<f32>(wp, 1.0);
  out.uv = uv;
  out.worldPos = wp;
  out.halfSpan = max(abs(spr.bounds.y - spr.bounds.x), abs(spr.bounds.w - spr.bounds.z)) * 0.5;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let mode = u32(scene.renderParams.x);
  let screenUv = in.clipPos.xy * scene.screenInfo.zw;
  let isClassic = (mode == 2u) || (mode == 3u && screenUv.x < scene.renderParams.y);

  // Sample BOTH in uniform control flow
  let linSample = textureSampleLevel(spriteTex, linearSampler, in.uv, 0.0);
  let nearSample = textureSampleLevel(spriteTex, nearestSampler, in.uv, 0.0);
  let tex = select(linSample, nearSample, isClassic);

  // Analytical depth test + soft intersection fade against walls/floors
  let px = vec2<i32>(clamp(in.clipPos.xy, vec2<f32>(0.0), scene.screenInfo.xy - vec2<f32>(1.0)));
  let sceneDepth = textureLoad(gDepth, px, 0);
  let sprDist = length(in.worldPos - scene.viewOrg.xyz);

  var depthVis = 1.0;
  if (sceneDepth < 0.99995) {
    let ndc = vec4<f32>(screenUv.x * 2.0 - 1.0, (1.0 - screenUv.y) * 2.0 - 1.0, sceneDepth, 1.0);
    let wp4 = scene.invViewProj * ndc;
    let sceneDist = length(wp4.xyz / wp4.w - scene.viewOrg.xyz);
    let thick = select(min(in.halfSpan * 0.65, 22.0), 4.0, isClassic);
    let delta = sceneDist - sprDist;
    if (delta < -thick * 0.35) { discard; }
    depthVis = select(smoothstep(-thick * 0.35, thick * 0.65, delta), 1.0, isClassic);
  }

  if (isClassic) {
    if (tex.a < 0.5) { discard; }
    return vec4<f32>(tex.rgb * 1.15, 1.0);
  }

  // RTX-Lite HDR Fire/Explosion & Bubble Sprite Enhancement
  let radial = length((in.uv - vec2<f32>(0.5)) * 2.0);
  let luma = dot(tex.rgb, vec3<f32>(0.3, 0.59, 0.11));
  let isFiery = (tex.r >= tex.b * 1.10) && (luma > 0.07);

  if (isFiery && tex.a > 0.05) {
    // Rich incandescent orange-gold fireblast + subtle smoky edge attenuation
    let hotFactor = smoothstep(0.08, 0.65, luma);
    let richFire = pow(max(tex.rgb, vec3<f32>(0.001)), vec3<f32>(0.88, 1.16, 1.55)) * mix(1.3, 2.35, hotFactor);
    let blastHalo = vec3<f32>(1.25, 0.34, 0.03) * exp(-radial * radial * 3.6) * tex.a * 0.55;
    // Additive fire core (low alpha) + gentle smoky opacity at cooler edges
    let smokeAlpha = (1.0 - hotFactor) * tex.a * 0.38 * depthVis;
    return vec4<f32>((richFire + blastHalo) * tex.a * depthVis, smokeAlpha);
  }

  if (tex.a < 0.08) { discard; }

  // Smoke puffs (late frames of s_explod.spr) or bubbles (s_bubble.spr)
  let softA = tex.a * smoothstep(1.0, 0.78, radial) * 0.62 * depthVis;
  let col = tex.rgb * mix(0.45, 1.15, smoothstep(0.35, 0.9, luma));
  return vec4<f32>(col * softA, softA);
}
