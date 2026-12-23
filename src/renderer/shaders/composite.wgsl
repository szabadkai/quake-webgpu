// Final Composite with Full-Resolution Albedo Re-Modulation, Crisp Full-Res GGX Specular,
// Joint Bilateral Upsample of Half-Res RT Shadows/GI/Reflections, Submerged Liquid Fog,
// ACES Tone Mapping, Split Compare, and 1:1 Crisp 2D Quake HUD.

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  prevViewProj: mat4x4<f32>,
  viewOrg: vec4<f32>,
  viewFwd: vec4<f32>,
  viewRight: vec4<f32>,
  viewUp: vec4<f32>,
  screenInfo: vec4<f32>,
  renderParams: vec4<f32>,  // x = mode (0=RTX, 1=PBR+RT, 2=Classic, 3=Split), y = splitX, z = giStrength, w = bloomStrength
  cshift: vec4<f32>,
  extra: vec4<f32>,         // x = inWater, y = viewRendered, z = fogDensity, w = exposure
  lightstyles: array<vec4<f32>, 16>,
};

struct GPULight {
  posRadius: vec4<f32>,
  colorInt: vec4<f32>,
  lightInfo: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var gAlbedoFlags: texture_2d<f32>;
@group(0) @binding(2) var gNormalRough: texture_2d<f32>;
@group(0) @binding(3) var gEmissiveMetal: texture_2d<f32>;
@group(0) @binding(4) var gClassicLM: texture_2d<f32>;
@group(0) @binding(5) var gDepth: texture_depth_2d;
@group(0) @binding(6) var rtDirect: texture_2d<f32>;
@group(0) @binding(7) var rtIndirect: texture_2d<f32>;
@group(0) @binding(8) var bloomTex: texture_2d<f32>;
@group(0) @binding(9) var particleTex: texture_2d<f32>;
@group(0) @binding(10) var hudOverlayTex: texture_2d<f32>;
@group(0) @binding(11) var linearSampler: sampler;
@group(0) @binding(12) var nearestSampler: sampler;
@group(0) @binding(13) var<storage, read> lights: array<GPULight>;

const PI: f32 = 3.14159265359;

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
  var out: VertexOut;
  let x = f32((vid & 1u) << 2u) - 1.0;
  let y = f32((vid & 2u) << 1u) - 1.0;
  out.clipPos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

fn hash21(p: vec2<f32>) -> f32 {
  let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
  let d = dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * d);
}

fn valueNoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbmClouds(p: vec2<f32>) -> f32 {
  var v = 0.0;
  var a = 0.5;
  var q = p;
  for (var i = 0; i < 4; i = i + 1) {
    v = v + a * valueNoise(q);
    q = q * 2.04 + vec2<f32>(17.3, 9.2);
    a = a * 0.5;
  }
  return v;
}

fn renderModernQuakeSky(uv: vec2<f32>) -> vec3<f32> {
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, 1.0, 1.0);
  let wp = scene.invViewProj * ndc;
  let dir = normalize(wp.xyz / wp.w - scene.viewOrg.xyz);

  let up = clamp(dir.z, 0.0, 1.0);
  let t = scene.viewOrg.w;

  let horizon = vec3<f32>(0.28, 0.14, 0.19);
  let midSky = vec3<f32>(0.11, 0.08, 0.16);
  let zenith = vec3<f32>(0.035, 0.04, 0.09);
  var sky = mix(horizon, midSky, smoothstep(0.0, 0.35, up));
  sky = mix(sky, zenith, smoothstep(0.25, 0.85, up));

  let domeUv = dir.xy / (abs(dir.z) + 0.32);
  let c1 = fbmClouds(domeUv * 1.45 + vec2<f32>(t * 0.045, t * 0.025));
  let c2 = fbmClouds(domeUv * 2.9 - vec2<f32>(t * 0.085, -t * 0.04));
  let cloudMask = smoothstep(0.32, 0.78, c1 * 0.65 + c2 * 0.45);
  let cloudColor = mix(vec3<f32>(0.18, 0.10, 0.15), vec3<f32>(0.55, 0.30, 0.24), c2);
  sky = mix(sky, cloudColor, cloudMask * 0.75 * smoothstep(-0.05, 0.22, dir.z));

  let sunDir = normalize(vec3<f32>(0.42, 0.34, 0.84));
  let sd = max(dot(dir, sunDir), 0.0);
  sky = sky + vec3<f32>(1.1, 0.65, 0.35) * pow(sd, 14.0) * (1.1 - cloudMask * 0.55);
  sky = sky + vec3<f32>(1.6, 1.2, 0.85) * pow(sd, 160.0);

  return sky;
}

fn acesTonemap(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn evalFullResSpecular(
  worldPos: vec3<f32>,
  N: vec3<f32>,
  V: vec3<f32>,
  albedo: vec3<f32>,
  roughness: f32,
  metallic: f32,
  shadowVis: f32
) -> vec3<f32> {
  if (roughness > 0.86 && metallic < 0.05) { return vec3<f32>(0.0); }
  let numLights = min(min(u32(scene.viewUp.w), arrayLength(&lights)), 8u);
  let NdotV = max(dot(N, V), 0.001);
  let a = roughness * roughness;
  let a2 = max(a * a, 0.004);
  let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
  let gV = NdotV / (NdotV * (1.0 - k) + k);
  let F0 = mix(vec3<f32>(0.04), albedo, metallic);

  var specSum = vec3<f32>(0.0);
  for (var i = 0u; i < numLights; i = i + 1u) {
    let L = lights[i];
    let toL = L.posRadius.xyz - worldPos;
    let dist2 = dot(toL, toL);
    let maxR = L.posRadius.w;
    if (dist2 >= maxR * maxR || dist2 < 1.0) { continue; }
    let dist = sqrt(dist2);
    let lDir = toL / dist;
    let NdotL = dot(N, lDir);
    if (NdotL <= 0.0) { continue; }

    let H = normalize(V + lDir);
    let NdotH = max(dot(N, H), 0.0);
    let VdotH = max(dot(V, H), 0.0);
    let denomD = NdotH * NdotH * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * denomD * denomD + 0.0001);
    let gL = NdotL / (NdotL * (1.0 - k) + k);
    let omh = 1.0 - VdotH;
    let omh2 = omh * omh;
    let F = F0 + (vec3<f32>(1.0) - F0) * (omh2 * omh2 * omh);

    let edgeFade = clamp(1.0 - dist / maxR, 0.0, 1.0);
    let atten = (edgeFade * edgeFade) * (150.0 / (dist + 44.0));
    let spec = ((D * gV * gL * F) / max(4.0 * NdotV * NdotL, 0.001)) * NdotL;
    specSum = specSum + spec * L.colorInt.rgb * L.colorInt.w * atten * 1.35;
  }

  return min(specSum * mix(0.25, 1.0, shadowVis), vec3<f32>(4.5));
}

struct UpsampleOut {
  direct: vec3<f32>,
  shadowVis: f32,
  indirect: vec3<f32>,
};

fn bilateralUpsampleRT(fullPx: vec2<i32>, fullDepth: f32, fullN: vec3<f32>, fullFlag: f32) -> UpsampleOut {
  let rtW = i32(u32(scene.screenInfo.x) >> 1u);
  let rtH = i32(u32(scene.screenInfo.y) >> 1u);
  let maxRt = vec2<i32>(rtW - 1, rtH - 1);

  let rtCoord = vec2<f32>(fullPx) * 0.5;
  let base = vec2<i32>(floor(rtCoord));
  let f = fract(rtCoord);

  let o00 = clamp(base, vec2<i32>(0), maxRt);
  let o10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), maxRt);
  let o01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), maxRt);
  let o11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), maxRt);

  var offsets = array<vec2<i32>, 4>(o00, o10, o01, o11);
  var bWeights = array<f32, 4>(
    (1.0 - f.x) * (1.0 - f.y),
    f.x * (1.0 - f.y),
    (1.0 - f.x) * f.y,
    f.x * f.y
  );

  var sumD = vec3<f32>(0.0);
  var sumVis = 0.0;
  var sumI = vec3<f32>(0.0);
  var sumW = 0.0;

  for (var i = 0; i < 4; i = i + 1) {
    let sp = offsets[i];
    let sFull = sp * 2;
    let sDepth = textureLoad(gDepth, sFull, 0);
    let sFlag = textureLoad(gAlbedoFlags, sFull, 0).a;
    let flagMatch = select(0.0, 1.0, abs(sFlag - fullFlag) < 0.12);
    let sN = normalize(textureLoad(gNormalRough, sFull, 0).xyz);
    let nd = max(dot(fullN, sN), 0.0);
    let nd2 = nd * nd;
    let nd4 = nd2 * nd2;
    let nd8 = nd4 * nd4;
    let nW = nd8 * nd8;
    let dDiff = abs(fullDepth - sDepth) * 600.0;
    let dW = 1.0 / (1.0 + dDiff * dDiff);
    let w = bWeights[i] * flagMatch * max(0.001, nW * dW);
    let dSample = textureLoad(rtDirect, sp, 0);
    sumD = sumD + dSample.rgb * w;
    sumVis = sumVis + dSample.a * w;
    sumI = sumI + textureLoad(rtIndirect, sp, 0).rgb * w;
    sumW = sumW + w;
  }

  var res: UpsampleOut;
  if (sumW < 0.0001) {
    let nearestSp = clamp(fullPx / 2, vec2<i32>(0), maxRt);
    let dS = textureLoad(rtDirect, nearestSp, 0);
    res.direct = dS.rgb;
    res.shadowVis = dS.a;
    res.indirect = textureLoad(rtIndirect, nearestSp, 0).rgb;
  } else {
    let invW = 1.0 / sumW;
    res.direct = sumD * invW;
    res.shadowVis = sumVis * invW;
    res.indirect = sumI * invW;
  }
  return res;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  var uv = in.uv;
  let viewRendered = scene.extra.y > 0.5;
  let inWater = u32(scene.extra.x);

  var sceneUv = uv;
  if (inWater > 0u && viewRendered) {
    let t = scene.viewOrg.w;
    sceneUv.x = clamp(sceneUv.x + sin(sceneUv.y * 14.0 + t * 4.0) * 0.006, 0.0, 1.0);
    sceneUv.y = clamp(sceneUv.y + cos(sceneUv.x * 14.0 + t * 3.5) * 0.006, 0.0, 1.0);
  }

  var finalCol = vec3<f32>(0.025, 0.02, 0.028);

  if (viewRendered) {
    let mode = u32(scene.renderParams.x);
    let splitX = scene.renderParams.y;
    let bloomStrength = scene.renderParams.w;
    let exposure = max(0.5, scene.extra.w);

    let px = vec2<i32>(clamp(sceneUv * scene.screenInfo.xy, vec2<f32>(0.0), scene.screenInfo.xy - vec2<f32>(1.0)));
    let depth = textureLoad(gDepth, px, 0);
    let albedoFlags = textureLoad(gAlbedoFlags, px, 0);
    let flagVal = albedoFlags.a;
    let isSky = depth >= 0.99995 || (flagVal > 0.15 && flagVal < 0.35);
    let isViewmodel = flagVal > 0.65 && flagVal < 0.85;

    let showClassic = (mode == 2u) || (mode == 3u && uv.x < splitX);

    if (showClassic) {
      let pt = textureSampleLevel(particleTex, linearSampler, sceneUv, 0.0);
      if (isSky) {
        let skyC = mix(albedoFlags.rgb * 1.15, renderModernQuakeSky(sceneUv) * 0.7, 0.35);
        finalCol = clamp(skyC * (1.0 - pt.a) + pt.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
      } else {
        let classicLM = textureLoad(gClassicLM, px, 0).rgb;
        let em = textureLoad(gEmissiveMetal, px, 0).rgb;
        var lin = albedoFlags.rgb * max(classicLM, vec3<f32>(0.05)) + em * 0.45;
        lin = lin * (1.0 - pt.a) + pt.rgb;
        finalCol = pow(clamp(lin, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
      }
    } else {
      let bloom = textureSampleLevel(bloomTex, linearSampler, sceneUv, 0.0).rgb;
      let pt = textureSampleLevel(particleTex, linearSampler, sceneUv, 0.0);

      var hdr = vec3<f32>(0.0);
      if (isSky) {
        hdr = renderModernQuakeSky(sceneUv) * (1.0 - pt.a) + pt.rgb;
      } else {
        let isFullbright = flagVal > 0.9;
        let nrmRough = textureLoad(gNormalRough, px, 0);
        let fullN = normalize(nrmRough.xyz);
        // Kaplanyan geometric normal-derivative specular anti-aliasing via neighbor texels
        // (100% uniform-control-flow safe in WGSL and zero 2x2 quad artifacts!)
        let maxFull = vec2<i32>(i32(scene.screenInfo.x) - 1, i32(scene.screenInfo.y) - 1);
        let nR = normalize(textureLoad(gNormalRough, min(px + vec2<i32>(1, 0), maxFull), 0).xyz);
        let nD = normalize(textureLoad(gNormalRough, min(px + vec2<i32>(0, 1), maxFull), 0).xyz);
        let dNdx = nR - fullN;
        let dNdy = nD - fullN;
        let nVar = min(dot(dNdx, dNdx) + dot(dNdy, dNdy), 0.35);
        let roughness = clamp(sqrt(nrmRough.w * nrmRough.w + nVar * 0.65), 0.16, 0.96);
        let rt = bilateralUpsampleRT(px, depth, fullN, flagVal);
        let emMetal = textureLoad(gEmissiveMetal, px, 0);
        let em = emMetal.rgb;
        let metallic = emMetal.w;

        // Reconstruct exact full-res worldPos for razor-sharp per-pixel GGX specular & fog!
        let ndc = vec4<f32>(sceneUv.x * 2.0 - 1.0, (1.0 - sceneUv.y) * 2.0 - 1.0, select(depth, 0.5, isViewmodel), 1.0);
        let wp4 = scene.invViewProj * ndc;
        var worldPos = wp4.xyz / wp4.w;
        if (isViewmodel) {
          worldPos = scene.viewOrg.xyz + normalize(worldPos - scene.viewOrg.xyz) * 18.0;
        }

        if (isFullbright) {
          // Pure self-luminous models (lavaball, lightning bolt, laser) — never double-expose with crispSpec!
          hdr = em + albedoFlags.rgb * 0.22;
        } else {
          let V = normalize(scene.viewOrg.xyz - worldPos);
          let crispSpec = evalFullResSpecular(worldPos, fullN, V, albedoFlags.rgb, roughness, metallic, select(rt.shadowVis, 1.0, isViewmodel));

          // 100% full-res crisp albedo * denoised RT diffuse/GI + full-res crisp specular + RT reflections + emissive
          let kD = mix(1.0, 0.35, metallic);
          hdr = albedoFlags.rgb * kD * rt.direct + crispSpec + rt.indirect + em;
        }

        // Atmospheric dungeon fog OR dense submerged liquid absorption
        if (!isViewmodel) {
          let worldDist = length(worldPos - scene.viewOrg.xyz);
          if (inWater > 0u) {
            var liqDens = 0.0045;
            var liqColor = vec3<f32>(0.03, 0.14, 0.18);
            if (inWater == 2u) {
              liqDens = 0.0085;
              liqColor = vec3<f32>(0.05, 0.24, 0.03);
            } else if (inWater == 3u) {
              liqDens = 0.016;
              liqColor = vec3<f32>(0.95, 0.20, 0.02);
            }
            let liqFog = 1.0 - exp(-worldDist * liqDens);
            hdr = mix(hdr, liqColor, clamp(liqFog, 0.0, 0.94));
          } else {
            let fogDist = max(0.0, worldDist - 220.0);
            let fogFactor = 1.0 - exp(-fogDist * scene.extra.z);
            hdr = mix(hdr, vec3<f32>(0.016, 0.014, 0.020), clamp(fogFactor, 0.0, 0.72));
          }
        }

        // Premultiplied-alpha composite of volumetric fires, explosion sprites, sparks, and dark smoke!
        hdr = hdr * (1.0 - pt.a) + pt.rgb;
      }

      hdr = hdr + bloom * bloomStrength;
      let mapped = acesTonemap(hdr * exposure);
      finalCol = pow(mapped, vec3<f32>(1.0 / 2.2));
    }

    if (mode == 3u) {
      let distPx = abs(uv.x - splitX) * scene.screenInfo.x;
      if (distPx < 1.5) {
        finalCol = vec3<f32>(1.0, 0.65, 0.22);
      } else if (distPx < 4.5) {
        finalCol = mix(finalCol, vec3<f32>(1.0, 0.55, 0.15), 0.35 * (1.0 - distPx / 4.5));
      }
    }

    if (scene.cshift.a > 0.001) {
      finalCol = mix(finalCol, scene.cshift.rgb, clamp(scene.cshift.a, 0.0, 0.65));
    }
  }

  let hud = textureSampleLevel(hudOverlayTex, nearestSampler, uv, 0.0);
  finalCol = mix(finalCol, hud.rgb, hud.a);

  return vec4<f32>(finalCol, 1.0);
}
