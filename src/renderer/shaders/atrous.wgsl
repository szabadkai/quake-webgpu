// Half-Resolution Geometry-Guided À-Trous Wavelet Spatial Denoiser (3 Passes: step 1, 2, 4)
// Smooths irradiance & GI grain completely while preserving razor-sharp normal/depth/viewmodel boundaries.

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

struct AtrousParams {
  stepSize: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<uniform> params: AtrousParams;
@group(0) @binding(2) var inDirect: texture_2d<f32>;
@group(0) @binding(3) var inIndirect: texture_2d<f32>;
@group(0) @binding(4) var gDepth: texture_depth_2d;
@group(0) @binding(5) var gNormalRough: texture_2d<f32>;
@group(0) @binding(6) var gAlbedoFlags: texture_2d<f32>;

@group(1) @binding(0) var dstDirect: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var dstIndirect: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let rtW = u32(scene.screenInfo.x) >> 1u;
  let rtH = u32(scene.screenInfo.y) >> 1u;
  if (gid.x >= rtW || gid.y >= rtH) { return; }

  let px = vec2<i32>(gid.xy);
  let fullPx = px * 2;
  let centerDir = textureLoad(inDirect, px, 0);
  let centerInd = textureLoad(inIndirect, px, 0);
  let centerDepth = textureLoad(gDepth, fullPx, 0);
  let flagVal = textureLoad(gAlbedoFlags, fullPx, 0).a;
  let mode = u32(scene.renderParams.x);

  let isSky = centerDepth >= 0.99995 || (flagVal > 0.15 && flagVal < 0.35);
  let isViewmodelOrFullbright = flagVal > 0.65;
  if (isSky || isViewmodelOrFullbright || mode == 2u) {
    textureStore(dstDirect, px, centerDir);
    textureStore(dstIndirect, px, centerInd);
    return;
  }

  let centerN = normalize(textureLoad(gNormalRough, fullPx, 0).xyz);
  let step = i32(params.stepSize);

  var sumDir = centerDir.rgb;
  var sumVis = centerDir.a;
  var sumInd = centerInd.rgb;
  var wDir = 1.0;
  var wInd = 1.0;
  let maxPx = vec2<i32>(i32(rtW) - 1, i32(rtH) - 1);

  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      if (dx == 0 && dy == 0) { continue; }
      let sp = clamp(px + vec2<i32>(dx * step, dy * step), vec2<i32>(0), maxPx);
      let sFullPx = sp * 2;
      let sDepth = textureLoad(gDepth, sFullPx, 0);
      let sFlag = textureLoad(gAlbedoFlags, sFullPx, 0).a;
      if (sDepth >= 0.99995 || abs(sFlag - flagVal) > 0.12) { continue; }

      let sN = normalize(textureLoad(gNormalRough, sFullPx, 0).xyz);
      let nd = max(dot(centerN, sN), 0.0);
      let nd2 = nd * nd;
      let nd4 = nd2 * nd2;
      let nd8 = nd4 * nd4;
      let nW = nd8 * nd8 * nd8;
      let dDiff = abs(centerDepth - sDepth) * 420.0;
      let dW = 1.0 / (1.0 + dDiff * dDiff);

      let kW = select(0.5, 0.25, dx != 0 && dy != 0);
      let geoW = kW * nW * dW;

      let sDirFull = textureLoad(inDirect, sp, 0);
      let sInd = textureLoad(inIndirect, sp, 0).rgb;

      // Gentle luma weight prevents noise-locking while keeping hard shadow borders crisp
      let lumaDiff = abs(dot(centerDir.rgb - sDirFull.rgb, vec3<f32>(0.3, 0.59, 0.11)));
      let dirW = geoW / (1.0 + lumaDiff * 0.65);

      sumDir = sumDir + sDirFull.rgb * dirW;
      sumVis = sumVis + sDirFull.a * dirW;
      wDir = wDir + dirW;
      sumInd = sumInd + sInd * geoW;
      wInd = wInd + geoW;
    }
  }

  textureStore(dstDirect, px, vec4<f32>(sumDir / wDir, sumVis / wDir));
  textureStore(dstIndirect, px, vec4<f32>(sumInd / wInd, 1.0));
}
