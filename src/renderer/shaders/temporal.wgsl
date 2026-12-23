// True SVGF-Style Temporal Accumulation Compute Pass
// Uses per-pixel history sample count (stored in outIndirect.a, 1..24) + mean/sigma variance clamp
// and exact pixel load when camera is stationary -> converges smoothly with ZERO pixel buzz!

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

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var curDirect: texture_2d<f32>;
@group(0) @binding(2) var curIndirect: texture_2d<f32>;
@group(0) @binding(3) var histDirect: texture_2d<f32>;
@group(0) @binding(4) var histIndirect: texture_2d<f32>;
@group(0) @binding(5) var gDepth: texture_depth_2d;
@group(0) @binding(6) var gNormalRough: texture_2d<f32>;
@group(0) @binding(7) var gAlbedoFlags: texture_2d<f32>;
@group(0) @binding(8) var prevGeoInfo: texture_2d<f32>;
@group(0) @binding(9) var linearSampler: sampler;

@group(1) @binding(0) var outDirect: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var outIndirect: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var outGeoInfo: texture_storage_2d<rgba16float, write>;

fn reconstructWorldPos(fullPx: vec2<u32>, depth: f32) -> vec3<f32> {
  let uv = (vec2<f32>(fullPx) + vec2<f32>(0.5)) * scene.screenInfo.zw;
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
  let wp = scene.invViewProj * ndc;
  return wp.xyz / wp.w;
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let rtW = u32(scene.screenInfo.x) >> 1u;
  let rtH = u32(scene.screenInfo.y) >> 1u;
  if (gid.x >= rtW || gid.y >= rtH) { return; }

  let px = vec2<i32>(gid.xy);
  let fullPxU = gid.xy * 2u;
  let fullPx = vec2<i32>(fullPxU);

  let depth = textureLoad(gDepth, fullPx, 0);
  let cDir = textureLoad(curDirect, px, 0);
  let cInd = textureLoad(curIndirect, px, 0);
  let nrmR = textureLoad(gNormalRough, fullPx, 0);
  let flagVal = textureLoad(gAlbedoFlags, fullPx, 0).a;

  let isSky = depth >= 0.99995 || (flagVal > 0.15 && flagVal < 0.35);
  let isViewmodel = flagVal > 0.65 && flagVal < 0.85;
  let mode = u32(scene.renderParams.x);

  if (isSky || isViewmodel || mode == 2u || u32(scene.viewRight.w) <= 1u) {
    textureStore(outDirect, px, cDir);
    textureStore(outIndirect, px, vec4<f32>(cInd.rgb, 1.0));
    textureStore(outGeoInfo, px, vec4<f32>(nrmR.xyz, select(0.0, 9999.0, isSky)));
    return;
  }

  let worldPos = reconstructWorldPos(fullPxU, depth);
  let curDist = length(worldPos - scene.viewOrg.xyz);
  let curN = normalize(nrmR.xyz);

  textureStore(outGeoInfo, px, vec4<f32>(curN, curDist));

  let prevClip = scene.prevViewProj * vec4<f32>(worldPos, 1.0);
  if (prevClip.w <= 0.001) {
    textureStore(outDirect, px, cDir);
    textureStore(outIndirect, px, vec4<f32>(cInd.rgb, 1.0));
    return;
  }
  let prevNdc = prevClip.xyz / prevClip.w;
  let prevUv = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);

  if (prevUv.x < 0.002 || prevUv.x > 0.998 || prevUv.y < 0.002 || prevUv.y > 0.998) {
    textureStore(outDirect, px, cDir);
    textureStore(outIndirect, px, vec4<f32>(cInd.rgb, 1.0));
    return;
  }

  let rtSizeF = vec2<f32>(f32(rtW), f32(rtH));
  let curUv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / rtSizeF;
  let prevPx = vec2<i32>(clamp(prevUv * rtSizeF, vec2<f32>(0.0), rtSizeF - vec2<f32>(1.0)));
  let prevGeo = textureLoad(prevGeoInfo, prevPx, 0);
  let prevN = prevGeo.xyz;
  let prevDist = prevGeo.w;

  let normalOk = dot(curN, prevN) > 0.88;
  let distDelta = abs(curDist - prevDist) / max(curDist, 16.0);
  let distOk = distDelta < 0.12;

  if (!normalOk || !distOk) {
    textureStore(outDirect, px, cDir);
    textureStore(outIndirect, px, vec4<f32>(cInd.rgb, 1.0));
    return;
  }

  // Use exact texel fetch when camera is stationary to prevent bilinear drift/buzz
  let motion = length((prevUv - curUv) * rtSizeF);
  let isStill = motion < 0.15;

  let hDirRaw = select(
    textureSampleLevel(histDirect, linearSampler, prevUv, 0.0),
    textureLoad(histDirect, px, 0),
    isStill
  );
  let hIndRaw = select(
    textureSampleLevel(histIndirect, linearSampler, prevUv, 0.0),
    textureLoad(histIndirect, px, 0),
    isStill
  );

  // Mean + 2.5*sigma variance clamp over 3x3 neighborhood (prevents ghosting without injecting boiling noise!)
  var dM1 = vec3<f32>(0.0);
  var dM2 = vec3<f32>(0.0);
  var iM1 = vec3<f32>(0.0);
  var iM2 = vec3<f32>(0.0);
  let maxPx = vec2<i32>(i32(rtW) - 1, i32(rtH) - 1);
  for (var oy = -1; oy <= 1; oy = oy + 1) {
    for (var ox = -1; ox <= 1; ox = ox + 1) {
      let sp = clamp(px + vec2<i32>(ox, oy), vec2<i32>(0), maxPx);
      let nd = textureLoad(curDirect, sp, 0).rgb;
      let ni = textureLoad(curIndirect, sp, 0).rgb;
      dM1 = dM1 + nd;
      dM2 = dM2 + nd * nd;
      iM1 = iM1 + ni;
      iM2 = iM2 + ni * ni;
    }
  }
  let inv9 = 1.0 / 9.0;
  let dMean = dM1 * inv9;
  let dStd = sqrt(max(vec3<f32>(0.0), dM2 * inv9 - dMean * dMean));
  let iMean = iM1 * inv9;
  let iStd = sqrt(max(vec3<f32>(0.0), iM2 * inv9 - iMean * iMean));

  // Wide clamp when stationary so history converges cleanly to dead-still zero-buzz irradiance
  // without single-frame 3x3 misses snapping accumulated penumbras down
  let sigmaScale = select(2.2, 4.5, isStill);
  let padDir = select(0.08, 0.16, isStill);
  let padInd = select(0.06, 0.12, isStill);
  let hDirRgb = clamp(hDirRaw.rgb, max(vec3<f32>(0.0), dMean - dStd * sigmaScale - vec3<f32>(padDir)), dMean + dStd * sigmaScale + vec3<f32>(padDir));
  let hIndRgb = clamp(hIndRaw.rgb, max(vec3<f32>(0.0), iMean - iStd * sigmaScale - vec3<f32>(padInd)), iMean + iStd * sigmaScale + vec3<f32>(padInd));

  let prevCount = clamp(hIndRaw.a, 1.0, 36.0);
  let maxCount = select(12.0, 36.0, isStill);
  let newCount = min(prevCount + 1.0, maxCount);
  let alpha = max(1.0 / newCount, select(0.09, 0.028, isStill));

  let blendDir = mix(hDirRgb, cDir.rgb, alpha);
  let blendVis = mix(hDirRaw.a, cDir.a, alpha);
  let blendInd = mix(hIndRgb, cInd.rgb, alpha);

  textureStore(outDirect, px, vec4<f32>(blendDir, blendVis));
  textureStore(outIndirect, px, vec4<f32>(blendInd, newCount));
}
