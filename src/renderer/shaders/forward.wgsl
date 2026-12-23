// Premultiplied-Alpha HDR Particle Pass (Sparks, Fire Trails, Dark Smoke, Blood, Teleporter Swirl)
// Outputs premultiplied HDR RGBA into particleTex:
// - Hot fire/sparks/explosions: alpha = 0.0 (pure luminous additive fire/embers, crisp small size)
// - Smoke & blood: alpha > 0.0 (realistic dark obscuring smoke/blood — NEVER glowing white cotton!)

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

struct ParticleIn {
  @location(0) worldPos: vec3<f32>,
  @location(1) colorIdx: u32,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) localUv: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) @interpolate(flat) pKind: f32, // 0=smoke, 1=hot fire/spark, 2=blood, 3=other/magic
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<storage, read> palette: array<vec4<f32>>;

@vertex
fn vs_main(
  @builtin(vertex_index) vid: u32,
  inst: ParticleIn
) -> VertexOut {
  var out: VertexOut;

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
  );
  let c = corners[vid % 6u];
  let idx = inst.colorIdx & 255u;

  // Classify particle by authentic Quake r_part.c palette ramps:
  // Smoke: ramp3 tail (0..15)
  // Fire/explosion/sparks: ramp1/ramp2 (96..111), gold (192..207), fullbright (224..254)
  // Blood: 64..79
  let isSmoke = idx <= 15u;
  let isHot = (idx >= 96u && idx <= 111u) ||
              (idx >= 192u && idx <= 207u) ||
              (idx >= 224u && idx < 255u);
  let isBlood = (idx >= 64u && idx <= 79u);

  var pKind = 3.0;
  if (isSmoke) { pKind = 0.0; }
  else if (isHot) { pKind = 1.0; }
  else if (isBlood) { pKind = 2.0; }

  let dist = max(12.0, length(inst.worldPos - scene.viewOrg.xyz));
  let mode = u32(scene.renderParams.x);

  // Tight, crisp spark/ember sizing (no giant glowing tennis balls!)
  var size = clamp(0.85 + dist * 0.0020, 0.8, 2.2);
  if (mode != 2u) {
    if (isSmoke) {
      size = clamp(1.5 + dist * 0.0038, 1.4, 4.4);
    } else if (isHot) {
      size = clamp(0.85 + dist * 0.0021, 0.8, 2.3);
    } else if (isBlood) {
      size = clamp(0.90 + dist * 0.0020, 0.85, 2.1);
    }
  } else {
    size = clamp(0.85 + dist * 0.0024, 0.8, 2.2);
  }

  let wp = inst.worldPos
         + scene.viewRight.xyz * (c.x * size)
         + scene.viewUp.xyz * (c.y * size);

  out.clipPos = scene.viewProj * vec4<f32>(wp, 1.0);
  out.localUv = c;
  out.color = palette[idx].rgb;
  out.pKind = pKind;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let mode = u32(scene.renderParams.x);
  let screenUv = in.clipPos.xy * scene.screenInfo.zw;
  let isClassic = (mode == 2u) || (mode == 3u && screenUv.x < scene.renderParams.y);

  if (isClassic) {
    // Classic Quake crisp tiny square dots
    if (abs(in.localUv.x) > 0.72 || abs(in.localUv.y) > 0.72) { discard; }
    let a = 0.90;
    return vec4<f32>(in.color * 1.15 * a, a);
  }

  let r2 = dot(in.localUv, in.localUv);
  if (r2 > 1.0) { discard; }

  if (in.pKind < 0.5) {
    // Realistic dark wispy rocket/explosion smoke (NOT glowing white!)
    let puff = pow(1.0 - r2, 1.85);
    let alpha = puff * 0.26;
    let smokeCol = mix(vec3<f32>(0.05, 0.048, 0.046), in.color * 0.22, 0.5);
    return vec4<f32>(smokeCol * alpha, alpha);
  } else if (in.pKind < 1.5) {
    // Crisp incandescent fire sparks & embers: hot golden-orange core + tight fiery rim
    let core = pow(1.0 - r2, 3.2);
    let rim  = pow(1.0 - r2, 1.5) * 0.22;
    let rich = pow(max(in.color, vec3<f32>(0.001)), vec3<f32>(0.92, 1.18, 1.48));
    let rgb = rich * (core * 2.15 + rim * 0.95) + vec3<f32>(1.1, 0.34, 0.03) * rim * 0.45;
    // Alpha = 0.0 -> pure luminous additive spark
    return vec4<f32>(rgb, 0.0);
  } else if (in.pKind < 2.5) {
    // Crisp dark crimson blood droplets
    let drop = pow(1.0 - r2, 1.4);
    let alpha = drop * 0.78;
    let bloodCol = in.color * vec3<f32>(0.68, 0.35, 0.30);
    return vec4<f32>(bloodCol * alpha, alpha);
  } else {
    // Teleporter swirl, wizard/hellknight tracers, dust sparks
    let spark = pow(1.0 - r2, 2.2);
    return vec4<f32>(in.color * spark * 1.25, 0.0);
  }
}
