// Low-Variance Zero-Buzz Half-Res Compute Ray-Tracing Kernel (Quake 1 RTX-Lite)
// - Deterministic Top-2 shadowed lights + smooth fill for distant lights (NO 5x RIS flicker!)
// - Interleaved Gradient Noise (IGN) + 16-frame Halton/R2 low-discrepancy sequence (NO white-noise boil!)
// - ZERO 60Hz checkerboard sun/GI strobing
// - Albedo-free diffuse irradiance in outDirect (rgb = irr, a = shadowVis), glossy RT reflections in outIndirect

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  prevViewProj: mat4x4<f32>,
  viewOrg: vec4<f32>,
  viewFwd: vec4<f32>,
  viewRight: vec4<f32>,
  viewUp: vec4<f32>,
  screenInfo: vec4<f32>,
  renderParams: vec4<f32>,
  cshift: vec4<f32>,
  extra: vec4<f32>,
  lightstyles: array<vec4<f32>, 16>,
};

struct BVHNode {
  minB: vec3<f32>,
  leftOrFirst: u32,
  maxB: vec3<f32>,
  triCount: u32,
};

struct RTriangle {
  v0: vec3<f32>,
  u0: f32,
  e1: vec3<f32>,
  v0_uv: f32,
  e2: vec3<f32>,
  du1: f32,
  normal: vec3<f32>,
  dv1: f32,
  texId: u32,
  surfFlags: u32,
  du2: f32,
  dv2: f32,
  emissive: vec3<f32>,
  emissiveBoost: f32,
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
@group(0) @binding(6) var albedoAtlas: texture_2d<f32>;
@group(0) @binding(7) var emissiveAtlas: texture_2d<f32>;
@group(0) @binding(8) var atlasSampler: sampler;

@group(1) @binding(0) var<storage, read> bvhNodes: array<BVHNode>;
@group(1) @binding(1) var<storage, read> rtTris: array<RTriangle>;
@group(1) @binding(2) var<storage, read> lights: array<GPULight>;
@group(1) @binding(3) var<storage, read> texRects: array<vec4<f32>>;
@group(1) @binding(4) var outDirect: texture_storage_2d<rgba16float, write>;
@group(1) @binding(5) var outIndirect: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;

// Spatiotemporal Interleaved Gradient Noise + R2 Quasi-Random sequence
// Pushes sample variance into ultra-high spatial frequencies that À-Trous erases cleanly!
fn ign(px: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn r2Sample(px: vec2<f32>, frameIdx: u32, salt: f32) -> vec2<f32> {
  let base = ign(px + vec2<f32>(salt * 13.7, salt * 29.3));
  let f = f32(frameIdx & 1023u);
  // Golden-ratio R2 plastic constant sequence (no 32-frame periodic beat!)
  let u = fract(base + f * 0.7548776662);
  let v = fract(ign(px.yx + vec2<f32>(salt * 19.1, salt * 7.3)) + f * 0.5698402910);
  return vec2<f32>(u, v);
}

fn reconstructWorldPos(fullPx: vec2<u32>, depth: f32) -> vec3<f32> {
  let uv = (vec2<f32>(fullPx) + vec2<f32>(0.5)) * scene.screenInfo.zw;
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
  let wp = scene.invViewProj * ndc;
  return wp.xyz / wp.w;
}

fn intersectAABB(ro: vec3<f32>, invRd: vec3<f32>, minB: vec3<f32>, maxB: vec3<f32>, maxT: f32) -> f32 {
  let t0 = (minB - ro) * invRd;
  let t1 = (maxB - ro) * invRd;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  let nearT = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
  let farT = min(min(tmax.x, tmax.y), min(tmax.z, maxT));
  return select(1e30, nearT, farT >= nearT);
}

fn traceShadowRay(ro: vec3<f32>, rd: vec3<f32>, maxT: f32) -> bool {
  let nodeCount = arrayLength(&bvhNodes);
  if (nodeCount == 0u) { return false; }

  let invRd = vec3<f32>(
    select(1.0 / rd.x, 1e12, abs(rd.x) < 1e-8),
    select(1.0 / rd.y, 1e12, abs(rd.y) < 1e-8),
    select(1.0 / rd.z, 1e12, abs(rd.z) < 1e-8)
  );

  // Test root AABB once; children are already tested before pushing (eliminates 50% redundant AABB tests!)
  if (intersectAABB(ro, invRd, bvhNodes[0].minB, bvhNodes[0].maxB, maxT) >= maxT) {
    return false;
  }

  var stack: array<u32, 32>;
  var sp: i32 = 1;
  stack[0] = 0u;

  while (sp > 0) {
    sp = sp - 1;
    let node = bvhNodes[stack[sp]];

    if (node.triCount > 0u) {
      let first = node.leftOrFirst;
      for (var i = 0u; i < node.triCount; i = i + 1u) {
        let tri = rtTris[first + i];
        let pvec = cross(rd, tri.e2);
        let det = dot(tri.e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = ro - tri.v0;
        let u = dot(tvec, pvec) * invDet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qvec = cross(tvec, tri.e1);
        let v = dot(rd, qvec) * invDet;
        if (v < 0.0 || (u + v) > 1.0) { continue; }
        let tHit = dot(tri.e2, qvec) * invDet;
        if (tHit > 0.5 && tHit < maxT) { return true; }
      }
    } else {
      let left = node.leftOrFirst;
      let right = left + 1u;
      let dL = intersectAABB(ro, invRd, bvhNodes[left].minB, bvhNodes[left].maxB, maxT);
      let dR = intersectAABB(ro, invRd, bvhNodes[right].minB, bvhNodes[right].maxB, maxT);
      if (dL < maxT && dR < maxT) {
        if (dL < dR) {
          if (sp < 30) { stack[sp] = right; sp = sp + 1; stack[sp] = left; sp = sp + 1; }
        } else {
          if (sp < 30) { stack[sp] = left; sp = sp + 1; stack[sp] = right; sp = sp + 1; }
        }
      } else if (dL < maxT) {
        if (sp < 31) { stack[sp] = left; sp = sp + 1; }
      } else if (dR < maxT) {
        if (sp < 31) { stack[sp] = right; sp = sp + 1; }
      }
    }
  }
  return false;
}

struct HitInfo {
  hit: bool,
  t: f32,
  triIdx: u32,
  u: f32,
  v: f32,
};

fn traceClosestHit(ro: vec3<f32>, rd: vec3<f32>, maxT: f32) -> HitInfo {
  var best: HitInfo;
  best.hit = false;
  best.t = maxT;
  best.triIdx = 0u;
  best.u = 0.0;
  best.v = 0.0;

  let nodeCount = arrayLength(&bvhNodes);
  if (nodeCount == 0u) { return best; }

  let invRd = vec3<f32>(
    select(1.0 / rd.x, 1e12, abs(rd.x) < 1e-8),
    select(1.0 / rd.y, 1e12, abs(rd.y) < 1e-8),
    select(1.0 / rd.z, 1e12, abs(rd.z) < 1e-8)
  );

  let rootD = intersectAABB(ro, invRd, bvhNodes[0].minB, bvhNodes[0].maxB, best.t);
  if (rootD >= best.t) { return best; }

  // Store cached child tNear alongside node index -> 1-compare pop cull instead of redundant AABB re-test!
  var stack: array<u32, 32>;
  var tStack: array<f32, 32>;
  var sp: i32 = 1;
  stack[0] = 0u;
  tStack[0] = rootD;

  while (sp > 0) {
    sp = sp - 1;
    if (tStack[sp] >= best.t) { continue; }
    let node = bvhNodes[stack[sp]];

    if (node.triCount > 0u) {
      let first = node.leftOrFirst;
      for (var i = 0u; i < node.triCount; i = i + 1u) {
        let idx = first + i;
        let tri = rtTris[idx];
        let pvec = cross(rd, tri.e2);
        let det = dot(tri.e1, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = ro - tri.v0;
        let u = dot(tvec, pvec) * invDet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qvec = cross(tvec, tri.e1);
        let v = dot(rd, qvec) * invDet;
        if (v < 0.0 || (u + v) > 1.0) { continue; }
        let tHit = dot(tri.e2, qvec) * invDet;
        if (tHit > 0.75 && tHit < best.t) {
          best.hit = true;
          best.t = tHit;
          best.triIdx = idx;
          best.u = u;
          best.v = v;
        }
      }
    } else {
      let left = node.leftOrFirst;
      let right = left + 1u;
      let dL = intersectAABB(ro, invRd, bvhNodes[left].minB, bvhNodes[left].maxB, best.t);
      let dR = intersectAABB(ro, invRd, bvhNodes[right].minB, bvhNodes[right].maxB, best.t);
      if (dL < best.t && dR < best.t) {
        if (dL < dR) {
          if (sp < 30) { stack[sp] = right; tStack[sp] = dR; sp = sp + 1; stack[sp] = left; tStack[sp] = dL; sp = sp + 1; }
        } else {
          if (sp < 30) { stack[sp] = left; tStack[sp] = dL; sp = sp + 1; stack[sp] = right; tStack[sp] = dR; sp = sp + 1; }
        }
      } else if (dL < best.t) {
        if (sp < 31) { stack[sp] = left; tStack[sp] = dL; sp = sp + 1; }
      } else if (dR < best.t) {
        if (sp < 31) { stack[sp] = right; tStack[sp] = dR; sp = sp + 1; }
      }
    }
  }
  return best;
}

fn evalSkyRadiance(dir: vec3<f32>) -> vec3<f32> {
  let up = clamp(dir.z * 0.5 + 0.5, 0.0, 1.0);
  let horizon = vec3<f32>(0.26, 0.18, 0.23);
  let zenith = vec3<f32>(0.08, 0.10, 0.19);
  let sunDir = normalize(vec3<f32>(0.45, 0.35, 0.82));
  let sunDot = max(dot(dir, sunDir), 0.0);
  return mix(horizon, zenith, pow(up, 0.7)) + vec3<f32>(1.0, 0.68, 0.40) * pow(sunDot, 14.0) * 1.1;
}

fn buildONB(n: vec3<f32>) -> mat3x3<f32> {
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3<f32>(t, b, n);
}

fn sampleCosineHemisphere(n: vec3<f32>, xi: vec2<f32>) -> vec3<f32> {
  let r = sqrt(xi.x);
  let phi = 2.0 * PI * xi.y;
  let local = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - xi.x)));
  return normalize(buildONB(n) * local);
}

fn shadeSecondaryHit(hit: HitInfo, ro: vec3<f32>, rd: vec3<f32>, numLights: u32) -> vec3<f32> {
  if (!hit.hit) {
    return evalSkyRadiance(rd);
  }
  let tri = rtTris[hit.triIdx];
  let hitPos = ro + rd * hit.t;
  var hitN = tri.normal;
  if (dot(hitN, rd) > 0.0) { hitN = -hitN; }

  let uv = vec2<f32>(
    tri.u0 + hit.u * tri.du1 + hit.v * tri.du2,
    tri.v0_uv + hit.u * tri.dv1 + hit.v * tri.dv2
  );
  let rect = texRects[tri.texId];
  let atlasUv = rect.xy + fract(uv) * rect.zw;

  let hitAlbedo = textureSampleLevel(albedoAtlas, atlasSampler, atlasUv, 0.0).rgb;
  let hitEmissiveTex = textureSampleLevel(emissiveAtlas, atlasSampler, atlasUv, 0.0);
  var hitEmissive = hitEmissiveTex.rgb * hitEmissiveTex.a * max(1.0, tri.emissiveBoost) * 1.8;
  hitEmissive = max(hitEmissive, tri.emissive * 1.2);

  var lit = vec3<f32>(0.10, 0.095, 0.105);
  let maxCheck = min(numLights, 6u);
  for (var i = 0u; i < maxCheck; i = i + 1u) {
    let L = lights[i];
    let toL = L.posRadius.xyz - hitPos;
    let dist2 = dot(toL, toL);
    let r = L.posRadius.w;
    if (dist2 >= r * r || dist2 < 1.0) { continue; }
    let dist = sqrt(dist2);
    let ndl = max(dot(hitN, toL / dist), 0.0);
    if (ndl <= 0.0) { continue; }
    let ef = max(0.0, 1.0 - dist / r);
    let atten = (ef * ef) * (155.0 / (dist + 52.0));
    lit = lit + L.colorInt.rgb * L.colorInt.w * atten * ndl;
  }

  return min(hitAlbedo * lit + hitEmissive, vec3<f32>(3.5));
}

// Smooth disk-jittered soft shadow ray using low-discrepancy R2 sample
fn testLightShadow(rayOrigin: vec3<f32>, L: GPULight, xi: vec2<f32>) -> f32 {
  let toL = L.posRadius.xyz - rayOrigin;
  let baseDist = length(toL);
  if (baseDist <= 3.0) { return 1.0; }
  let lDir = toL / baseDist;

  // Compact disk orthogonal to light direction for clean soft penumbras without wild Z jitter
  let onb = buildONB(lDir);
  let r = sqrt(xi.x) * min(L.lightInfo.x, 8.0) * 0.65;
  let phi = 2.0 * PI * xi.y;
  let diskOffset = onb[0] * (r * cos(phi)) + onb[1] * (r * sin(phi));

  let sVec = (L.posRadius.xyz + diskOffset) - rayOrigin;
  let sDist = length(sVec);
  if (sDist <= 2.5) { return 1.0; }
  return select(1.0, 0.0, traceShadowRay(rayOrigin, sVec / sDist, sDist - 2.0));
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let fullW = u32(scene.screenInfo.x);
  let fullH = u32(scene.screenInfo.y);
  let rtW = fullW >> 1u;
  let rtH = fullH >> 1u;
  if (gid.x >= rtW || gid.y >= rtH) { return; }

  let rtPx = vec2<i32>(gid.xy);
  let rtPxF = vec2<f32>(gid.xy);
  let fullPxU = gid.xy * 2u;
  let fullPx = vec2<i32>(fullPxU);

  let mode = u32(scene.renderParams.x);
  if (mode == 2u) {
    textureStore(outDirect, rtPx, vec4<f32>(0.0));
    textureStore(outIndirect, rtPx, vec4<f32>(0.0));
    return;
  }

  let depth = textureLoad(gDepth, fullPx, 0);
  let albedoFlags = textureLoad(gAlbedoFlags, fullPx, 0);
  let flagVal = albedoFlags.a;

  if (depth >= 0.99995 || (flagVal > 0.15 && flagVal < 0.35)) {
    textureStore(outDirect, rtPx, vec4<f32>(0.0));
    textureStore(outIndirect, rtPx, vec4<f32>(0.0));
    return;
  }

  let albedo = albedoFlags.rgb;
  let normalRough = textureLoad(gNormalRough, fullPx, 0);
  let N = normalize(normalRough.xyz);
  let roughness = normalRough.w;
  let metallic = textureLoad(gEmissiveMetal, fullPx, 0).w;
  let classicLM = textureLoad(gClassicLM, fullPx, 0).rgb;

  let isViewmodel = flagVal > 0.65 && flagVal < 0.85;
  let isFullbrightModel = flagVal > 0.9;

  var worldPos = reconstructWorldPos(fullPxU, depth);
  if (isViewmodel) {
    let uv = (vec2<f32>(fullPxU) + vec2<f32>(0.5)) * scene.screenInfo.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, 0.5, 1.0);
    let farP = scene.invViewProj * ndc;
    worldPos = scene.viewOrg.xyz + normalize(farP.xyz / farP.w - scene.viewOrg.xyz) * 18.0;
  }

  let toCam = scene.viewOrg.xyz - worldPos;
  let camDist = length(toCam);
  let V = toCam / max(camDist, 0.001);
  let frameIdx = u32(scene.viewRight.w);

  let numLights = min(min(u32(scene.viewUp.w), arrayLength(&lights)), 32u);
  let rayOrigin = worldPos + N * 1.25;

  // -------------------------------------------------------------------------
  // 1. Deterministic Top-2 Shadowed Lights + Smooth Ambient Fill (ZERO RIS Buzz!)
  // -------------------------------------------------------------------------
  var diffuseIrr = vec3<f32>(0.0);
  var reflRad = vec3<f32>(0.0);
  var shadowVis = 1.0;

  if (isViewmodel || isFullbrightModel) {
    for (var i = 0u; i < numLights; i = i + 1u) {
      let L = lights[i];
      let toLight = L.posRadius.xyz - worldPos;
      let dist2 = dot(toLight, toLight);
      let maxR = L.posRadius.w;
      if (dist2 >= maxR * maxR || dist2 < 0.5) { continue; }
      let dist = sqrt(dist2);
      let lDir = toLight / dist;
      let ndl = max(dot(N, lDir), 0.0);
      if (ndl <= 0.0) { continue; }
      let edgeFade = clamp(1.0 - dist / maxR, 0.0, 1.0);
      let atten = (edgeFade * edgeFade) * (155.0 / (dist + 46.0));
      diffuseIrr = diffuseIrr + L.colorInt.rgb * L.colorInt.w * atten * ndl * 0.90;
    }
  } else {
    var top0Idx: i32 = -1;
    var top0W: f32 = 0.0;
    var top0Diff = vec3<f32>(0.0);

    var top1Idx: i32 = -1;
    var top1W: f32 = 0.0;
    var top1Diff = vec3<f32>(0.0);

    var restDiff = vec3<f32>(0.0);

    for (var i = 0u; i < numLights; i = i + 1u) {
      let L = lights[i];
      let toLight = L.posRadius.xyz - worldPos;
      let dist2 = dot(toLight, toLight);
      let maxR = L.posRadius.w;
      if (dist2 >= maxR * maxR || dist2 < 0.5) { continue; }
      let dist = sqrt(dist2);
      let lDir = toLight / dist;
      let ndl = max(dot(N, lDir), 0.0);
      if (ndl <= 0.0) { continue; }

      let edgeFade = clamp(1.0 - dist / maxR, 0.0, 1.0);
      let atten = (edgeFade * edgeFade) * (170.0 / (dist + 46.0));
      let dTerm = L.colorInt.rgb * L.colorInt.w * atten * ndl * 0.92;
      let w = dot(dTerm, vec3<f32>(0.3, 0.59, 0.11));
      if (w < 0.004) { continue; }

      let priority = w * select(1.0, 2.5, L.lightInfo.y > 0.5);
      if (priority > top0W) {
        if (top1Idx >= 0) { restDiff = restDiff + top1Diff; }
        top1Idx = top0Idx; top1W = top0W; top1Diff = top0Diff;
        top0Idx = i32(i); top0W = priority; top0Diff = dTerm;
      } else if (priority > top1W) {
        if (top1Idx >= 0) { restDiff = restDiff + top1Diff; }
        top1Idx = i32(i); top1W = priority; top1Diff = dTerm;
      } else {
        restDiff = restDiff + dTerm;
      }
    }

    var visNum = 0.0;
    var visDen = 0.0;
    if (top0Idx >= 0) {
      let xi0 = r2Sample(rtPxF, frameIdx, 1.0);
      let vis = testLightShadow(rayOrigin, lights[u32(top0Idx)], xi0);
      diffuseIrr = diffuseIrr + top0Diff * vis;
      visNum = visNum + vis * 2.0;
      visDen = visDen + 2.0;
    }
    if (top1Idx >= 0) {
      if (top1W > top0W * 0.32 && camDist < 680.0) {
        let xi1 = r2Sample(rtPxF, frameIdx, 2.0);
        let vis = testLightShadow(rayOrigin, lights[u32(top1Idx)], xi1);
        diffuseIrr = diffuseIrr + top1Diff * vis;
        visNum = visNum + vis;
        visDen = visDen + 1.0;
      } else {
        restDiff = restDiff + top1Diff;
      }
    }
    if (visDen > 0.0) {
      shadowVis = visNum / visDen;
    }
    // Smooth, buzz-free contribution from minor distant lights attenuated by local visibility
    diffuseIrr = diffuseIrr + restDiff * mix(0.12, 0.42, shadowVis);

    // Deterministic outdoor skylight (distance-capped to avoid tracing 2400-unit rays in far fog)
    let sunDir = normalize(vec3<f32>(0.42, 0.34, 0.84));
    let sunNdotL = dot(N, sunDir);
    if (sunNdotL > 0.12 && camDist < 1100.0) {
      let xiSun = r2Sample(rtPxF, frameIdx, 3.0);
      let skyRd = normalize(sunDir + vec3<f32>((xiSun.x - 0.5) * 0.04, (xiSun.y - 0.5) * 0.04, 0.0));
      if (!traceShadowRay(rayOrigin, skyRd, 1500.0)) {
        diffuseIrr = diffuseIrr + vec3<f32>(0.95, 0.82, 0.72) * max(dot(N, skyRd), 0.0) * 0.72;
      }
    }
  }

  // Balanced Quake lightmap artistic floor
  let bakedFill = select(0.76, 0.56, mode == 0u || mode == 3u);
  diffuseIrr = diffuseIrr + classicLM * bakedFill;

  // -------------------------------------------------------------------------
  // 2. Smooth Low-Discrepancy 1-Bounce RT GI + Clean Glossy RT Reflections (NO Strobe!)
  // -------------------------------------------------------------------------
  if (!isViewmodel && !isFullbrightModel) {
    let giStrength = scene.renderParams.z;
    let isWater = (flagVal > 0.4 && flagVal < 0.6);

    // Every near/mid pixel gets a smooth R2/IGN cosine GI ray (firefly-clamped & fog-culled for high FPS!)
    if (giStrength > 0.01 && (mode == 0u || mode == 3u) && !isWater) {
      if (camDist < 720.0) {
        let xiGI = r2Sample(rtPxF, frameIdx, 4.0);
        let giDir = sampleCosineHemisphere(N, xiGI);
        let giHit = traceClosestHit(rayOrigin, giDir, 240.0);
        let bounceLight = min(shadeSecondaryHit(giHit, rayOrigin, giDir, numLights), vec3<f32>(1.55));
        diffuseIrr = diffuseIrr + bounceLight * giStrength * 0.42;
      } else {
        diffuseIrr = diffuseIrr + (classicLM * 0.25 + vec3<f32>(0.045, 0.04, 0.045)) * giStrength;
      }
    }

    // Tight, clean glossy RT reflections ONLY on genuinely glossy surfaces (water / polished metal / wet tile)
    if (roughness < 0.34 || (metallic > 0.55 && roughness < 0.39) || isWater) {
      let R = reflect(-V, N);
      let NdotV = max(dot(N, V), 0.01);
      let F0 = mix(vec3<f32>(0.04), albedo, metallic);
      let omv = 1.0 - NdotV;
      let omv2 = omv * omv;
      let fresnel = F0 + (vec3<f32>(1.0) - F0) * (omv2 * omv2 * omv);
      let smoothBoost = (1.0 - roughness) * sqrt(max(0.0, 1.0 - roughness));
      let reflWeight = select(smoothBoost, max(0.75, smoothBoost), isWater);

      if (camDist < 620.0 || isWater) {
        let xiRefl = r2Sample(rtPxF, frameIdx, 5.0);
        let lobeSpread = roughness * roughness * 0.16;
        let randDir = sampleCosineHemisphere(N, xiRefl);
        let reflDir = normalize(mix(R, randDir, lobeSpread));
        if (dot(reflDir, N) > 0.02) {
          let rHit = traceClosestHit(rayOrigin, reflDir, 420.0);
          let reflCol = shadeSecondaryHit(rHit, rayOrigin, reflDir, numLights);
          reflRad = reflCol * fresnel * reflWeight * 0.85;
        }
      } else {
        reflRad = evalSkyRadiance(R) * 0.28 * fresnel * reflWeight;
      }
    }
  } else if (isViewmodel) {
    let R = reflect(-V, N);
    let envCol = evalSkyRadiance(R) * 0.42 + vec3<f32>(0.18, 0.15, 0.13);
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);
    reflRad = envCol * F0 * (1.0 - roughness) * 0.65;
  }

  diffuseIrr = min(diffuseIrr, vec3<f32>(6.0));
  reflRad = min(reflRad, vec3<f32>(4.0));

  textureStore(outDirect, rtPx, vec4<f32>(diffuseIrr, shadowVis));
  textureStore(outIndirect, rtPx, vec4<f32>(reflRad, 1.0));
}
