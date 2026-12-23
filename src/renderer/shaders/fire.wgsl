// Volumetric Procedural GPU Fire & Rising Embers Pass (Quake 1 RTX-Lite)
// Renders animated domain-warped turbulent fire plumes & sparks for wall torches,
// standing braziers, and lava fireballs with soft depth fade (zero polygon clip seams).
// Uses premultiplied-alpha HDR output (alpha = 0.0 -> pure luminous additive fire).

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  prevViewProj: mat4x4<f32>,
  viewOrg: vec4<f32>,       // xyz = camera pos, w = cl_time
  viewFwd: vec4<f32>,
  viewRight: vec4<f32>,
  viewUp: vec4<f32>,
  screenInfo: vec4<f32>,
  renderParams: vec4<f32>,  // x = mode, y = splitX, z = giStrength, w = bloomStrength
  cshift: vec4<f32>,
  extra: vec4<f32>,
  lightstyles: array<vec4<f32>, 16>,
};

struct FireInstanceIn {
  @location(0) worldBase: vec3<f32>,
  @location(1) seed: f32,
  @location(2) sizeXY: vec2<f32>,   // x = halfWidth, y = fullHeight
  @location(3) kindInt: vec2<f32>,  // x = kind (0=torch, 1=small, 2=large brazier, 3=fireball), y = intensity
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) localUv: vec2<f32>,  // x in [-1, 1], y in [0, 1]
  @location(1) worldPos: vec3<f32>,
  @location(2) @interpolate(flat) seed: f32,
  @location(3) @interpolate(flat) kind: f32,
  @location(4) @interpolate(flat) intensity: f32,
  @location(5) @interpolate(flat) halfWidth: f32,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var gDepth: texture_depth_2d;

@vertex
fn vs_main(
  @builtin(vertex_index) vid: u32,
  inst: FireInstanceIn
) -> VertexOut {
  var out: VertexOut;

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, 0.0),
    vec2<f32>( 1.0, 0.0),
    vec2<f32>( 1.0, 1.0),
    vec2<f32>(-1.0, 0.0),
    vec2<f32>( 1.0, 1.0),
    vec2<f32>(-1.0, 1.0)
  );
  let c = corners[vid % 6u];

  let hw = inst.sizeXY.x;
  let hh = inst.sizeXY.y;
  let kind = inst.kindInt.x;

  var wp = inst.worldBase;
  if (kind > 2.5) {
    // Full spherical camera-facing billboard for flying lava fireballs
    wp = inst.worldBase
       + scene.viewRight.xyz * (c.x * hw)
       + scene.viewUp.xyz * ((c.y - 0.5) * hh);
  } else {
    // Cylindrical upright billboard: faces camera horizontally, always rises straight up (+Z)
    let toCam = scene.viewOrg.xyz - inst.worldBase;
    let hLen = length(toCam.xy);
    let rightAxis = select(
      scene.viewRight.xyz,
      normalize(vec3<f32>(-toCam.y, toCam.x, 0.0)),
      hLen > 0.01
    );
    wp = inst.worldBase
       + rightAxis * (c.x * hw)
       + vec3<f32>(0.0, 0.0, c.y * hh);
  }

  out.clipPos = scene.viewProj * vec4<f32>(wp, 1.0);
  out.localUv = c;
  out.worldPos = wp;
  out.seed = inst.seed;
  out.kind = kind;
  out.intensity = inst.kindInt.y;
  out.halfWidth = hw;
  return out;
}

fn hash21(p: vec2<f32>) -> f32 {
  let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
  let d = dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * d);
}

fn vNoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fireFbm(p: vec2<f32>) -> f32 {
  var v = 0.0;
  var a = 0.56;
  var q = p;
  for (var i = 0; i < 3; i = i + 1) {
    v = v + a * vNoise(q);
    q = mat2x2<f32>(1.68, -1.12, 1.12, 1.68) * q + vec2<f32>(13.1, 7.7);
    a = a * 0.48;
  }
  return v;
}

// ACES-friendly rich blackbody fire ramp: preserves swirling red -> orange -> molten gold detail
// inside the flame core instead of clipping flat white-yellow!
fn evalBlackbodyFire(heat: f32) -> vec3<f32> {
  let h = clamp(heat, 0.0, 1.0);
  let cDeep   = vec3<f32>(0.72, 0.045, 0.004);
  let cOrange = vec3<f32>(1.45, 0.28, 0.015);
  let cGold   = vec3<f32>(2.05, 0.88, 0.08);
  let cCore   = vec3<f32>(2.35, 1.55, 0.42);

  var col = mix(vec3<f32>(0.0), cDeep, smoothstep(0.0, 0.26, h));
  col = mix(col, cOrange, smoothstep(0.22, 0.58, h));
  col = mix(col, cGold, smoothstep(0.54, 0.85, h));
  col = mix(col, cCore, smoothstep(0.84, 1.0, h));
  return col;
}

// Evaluates a single turbulent curling flame plume centered at uCenter with given width/height
fn evalFlamePlume(u: f32, v: f32, uCenter: f32, widthScale: f32, heightScale: f32, t: f32, seed: f32) -> f32 {
  let lv = v / max(heightScale, 0.01);
  if (lv <= 0.0 || lv >= 1.02 || abs(u - uCenter) > widthScale * 1.45) { return 0.0; }

  // Gentle organic sway that grows toward the upper flame tongues
  let sway = sin(t * 4.4 + lv * 5.2 + seed * 6.283) * 0.14 * pow(lv, 1.25)
           + cos(t * 7.1 - lv * 8.5 + seed * 11.3) * 0.06 * lv;
  let lu = (u - uCenter - sway) / max(widthScale, 0.05);

  // Domain-warped upward-advected turbulent FBM
  let flow = vec2<f32>(lu * 1.85 + seed * 5.3, lv * 2.4 - t * 3.15);
  let n1 = fireFbm(flow);
  let n2 = fireFbm(flow * 2.15 + vec2<f32>(n1 * 1.45 - 0.72, -t * 2.1 + seed * 2.9));

  // Tapered teardrop envelope: fuller warm base, flickering pinched licking tips
  let baseRound = smoothstep(0.0, 0.16, lv);
  let widthProfile = mix(0.85, 0.14, pow(clamp(lv, 0.0, 1.0), 0.78)) * (0.78 + 0.44 * baseRound);
  let warpedU = lu + (n1 - 0.5) * 0.68 * pow(lv, 0.65);
  let radial = abs(warpedU) / max(widthProfile, 0.05);

  // Sculpt licking flame tongues out of the envelope with turbulent noise
  let shape = (1.0 - radial * radial) * baseRound * (1.0 - smoothstep(0.42, 1.0, lv));
  let turbulence = (n2 - 0.34) * mix(0.28, 0.92, lv);
  let density = shape + turbulence * smoothstep(0.05, 0.35, lv) * (1.0 - smoothstep(0.55, 1.02, lv));

  // Smooth fade to zero near lateral quad boundaries (guarantees zero hard box edges)
  let edgeGuard = smoothstep(1.0, 0.72, abs(u)) * smoothstep(1.0, 0.80, v);
  return clamp(density * 1.45 * edgeGuard, 0.0, 1.0);
}

// Procedural rising ember sparks drifting upward out of the fire
fn evalRisingEmbers(u: f32, v: f32, t: f32, seed: f32, count: i32) -> vec3<f32> {
  var sparkCol = vec3<f32>(0.0);
  for (var i = 0; i < count; i = i + 1) {
    let fi = f32(i);
    let h1 = hash21(vec2<f32>(seed * 17.3 + fi * 3.1, fi * 9.7 + 1.2));
    let h2 = hash21(vec2<f32>(fi * 5.9 + 2.3, seed * 23.1 + fi * 4.7));
    let speed = 0.55 + h1 * 0.55;
    let life = fract(t * speed + h2);
    let sy = mix(0.18, 0.96, life);
    let sx = (h1 - 0.5) * 0.75 + sin(t * (3.5 + h2 * 3.0) + fi * 4.1 + seed * 8.0) * 0.22 * life;

    let du = (u - sx) * 1.0;
    let dv = (v - sy) * 2.1; // slightly elongated vertically for motion-streaked embers
    let d2 = du * du + dv * dv;
    let radius2 = mix(0.0014, 0.0005, life);
    let spark = exp(-d2 / radius2);
    let fade = smoothstep(0.0, 0.15, life) * (1.0 - smoothstep(0.55, 1.0, life));
    let flicker = 0.65 + 0.35 * sin(t * 22.0 + fi * 7.3);
    let col = mix(vec3<f32>(2.4, 1.25, 0.2), vec3<f32>(1.4, 0.28, 0.03), life);
    sparkCol = sparkCol + col * spark * fade * flicker * 1.15;
  }
  return sparkCol;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let mode = u32(scene.renderParams.x);
  if (mode == 2u) { discard; }

  let screenUv = in.clipPos.xy * scene.screenInfo.zw;
  if (mode == 3u && screenUv.x < scene.renderParams.y) {
    discard;
  }

  // Analytical depth test + soft volumetric depth fade against gDepth
  let px = vec2<i32>(clamp(in.clipPos.xy, vec2<f32>(0.0), scene.screenInfo.xy - vec2<f32>(1.0)));
  let sceneDepth = textureLoad(gDepth, px, 0);
  let fireDist = length(in.worldPos - scene.viewOrg.xyz);

  var depthVis = 1.0;
  if (sceneDepth < 0.99995) {
    let ndc = vec4<f32>(screenUv.x * 2.0 - 1.0, (1.0 - screenUv.y) * 2.0 - 1.0, sceneDepth, 1.0);
    let wp4 = scene.invViewProj * ndc;
    let sceneDist = length(wp4.xyz / wp4.w - scene.viewOrg.xyz);
    let thick = select(min(in.halfWidth * 0.48, 5.5), min(in.halfWidth * 0.72, 14.0), in.kind > 1.5);
    let delta = sceneDist - fireDist;
    if (delta < -thick * 0.30) { discard; }
    depthVis = smoothstep(-thick * 0.30, thick * 0.70, delta);
  }

  let t = scene.viewOrg.w;
  let u = in.localUv.x;
  let v = in.localUv.y;
  let seed = in.seed;
  let kind = in.kind;

  // Natural per-torch flicker modulation
  let flicker = 0.91 + 0.09 * sin(t * 11.3 + seed * 19.0) * cos(t * 6.7 + seed * 7.0);

  var fireCol = vec3<f32>(0.0);

  if (kind > 2.5) {
    // Lava fireball glowing turbulent corona
    let p = vec2<f32>(u, (v - 0.5) * 2.0);
    let r = length(p);
    if (r > 1.0) { discard; }
    let n = fireFbm(p * 2.6 - vec2<f32>(0.0, t * 4.5) + vec2<f32>(seed * 7.0, 0.0));
    let corona = clamp((1.0 - r * r) * (0.65 + 0.65 * n), 0.0, 1.0);
    let heat = pow(corona, 1.35);
    fireCol = evalBlackbodyFire(heat * 0.92) * smoothstep(0.04, 0.30, corona) * 0.95;
  } else if (kind > 1.5) {
    // LARGE BRAZIER BONFIRE (light_flame_large_yellow): 3 roaring layered flame tongues + glowing coal base + 7 embers!
    let pMain  = evalFlamePlume(u, v,  0.00, 0.56, 0.98, t * 1.05, seed + 0.13);
    let pLeft  = evalFlamePlume(u, v, -0.34, 0.40, 0.78, t * 1.18, seed + 2.41);
    let pRight = evalFlamePlume(u, v,  0.34, 0.40, 0.80, t * 1.12, seed + 5.17);
    // Carve richer swirling flame tongues & cooler crimson crevices inside the bonfire
    let swirl = fireFbm(vec2<f32>(u * 4.2 + seed * 3.1, v * 4.8 - t * 4.6));
    let combined = clamp(max(pMain, max(pLeft * 0.90, pRight * 0.90)) + (pLeft * pRight) * 0.22, 0.0, 1.0);

    // Hot ember bed at base of brazier
    let coalDist = length(vec2<f32>(u * 1.25, (v - 0.10) * 4.4));
    let coalGlow = exp(-coalDist * coalDist * 2.8) * 0.52;

    // Modulate internal heat with turbulent wisps so the fire shows rich orange/gold structure inside!
    let heat = clamp(combined * (0.68 + 0.42 * swirl) + coalGlow * 0.35 - v * 0.18, 0.0, 1.0);
    let alphaMask = smoothstep(0.07, 0.34, combined + coalGlow * 0.45);
    fireCol = evalBlackbodyFire(heat) * alphaMask;

    // Warm atmospheric fire halo right around the flames
    let haloDist = length(vec2<f32>(u * 1.15, (v - 0.32) * 1.8));
    let halo = exp(-haloDist * haloDist * 2.8) * smoothstep(1.0, 0.55, abs(u)) * smoothstep(0.0, 0.12, v) * smoothstep(1.0, 0.6, v);
    fireCol = fireCol + vec3<f32>(0.50, 0.11, 0.01) * halo;

    // Rising embers
    fireCol = fireCol + evalRisingEmbers(u, v, t, seed, 8) * 1.35;
  } else {
    // WALL TORCH (kind 0) & SMALL STANDING FLAME (kind 1): crisp fierce flame + secondary lick + 4 rising embers!
    let pMain = evalFlamePlume(u, v,  0.00, 0.50, 0.94, t * 1.12, seed + 0.37);
    let pSide = evalFlamePlume(u, v,  0.14 * sin(t * 3.1 + seed * 9.0), 0.36, 0.74, t * 1.28, seed + 3.83);
    let combined = clamp(max(pMain, pSide * 0.85) + pMain * pSide * 0.25, 0.0, 1.0);

    // Hot golden heart right above the torch cup
    let heartDist = length(vec2<f32>(u * 2.1, (v - 0.18) * 3.4));
    let heart = exp(-heartDist * heartDist * 3.2) * 0.55;

    let heat = clamp(combined * 0.96 + heart * 0.38, 0.0, 1.0);
    let alphaMask = smoothstep(0.06, 0.32, combined + heart * 0.4);
    fireCol = evalBlackbodyFire(heat) * alphaMask;

    // Subtle localized warm glow halo
    let haloDist = length(vec2<f32>(u * 1.25, (v - 0.28) * 1.9));
    let halo = exp(-haloDist * haloDist * 3.4) * smoothstep(1.0, 0.55, abs(u)) * smoothstep(0.0, 0.10, v) * smoothstep(1.0, 0.65, v);
    fireCol = fireCol + vec3<f32>(0.42, 0.11, 0.012) * halo;

    // Rising embers
    fireCol = fireCol + evalRisingEmbers(u, v, t, seed, 4);
  }

  let outRgb = fireCol * flicker * in.intensity * depthVis;
  if (max(outRgb.r, max(outRgb.g, outRgb.b)) < 0.004) {
    discard;
  }

  // Alpha = 0.0 -> pure luminous additive fire in premultiplied-alpha HDR buffer!
  return vec4<f32>(outRgb, 0.0);
}
