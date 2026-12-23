// Separable 9-Tap Gaussian Bloom Blur Compute Shader

struct BlurUniforms {
  dstSize: vec2<f32>,
  dir: vec2<f32>, // (radius/w, 0) for H or (0, radius/h) for V
};

@group(0) @binding(0) var<uniform> params: BlurUniforms;
@group(0) @binding(1) var blurSrc: texture_2d<f32>;
@group(0) @binding(2) var blurSampler: sampler;
@group(0) @binding(3) var blurDst: texture_storage_2d<rgba16float, write>;

const W0: f32 = 0.22702703;
const W1: f32 = 0.19459459;
const W2: f32 = 0.12162162;
const W3: f32 = 0.05405405;
const W4: f32 = 0.01621622;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dw = u32(params.dstSize.x);
  let dh = u32(params.dstSize.y);
  if (gid.x >= dw || gid.y >= dh) { return; }

  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / params.dstSize;
  let d = params.dir;

  var acc = textureSampleLevel(blurSrc, blurSampler, uv, 0.0).rgb * W0;
  acc = acc + (textureSampleLevel(blurSrc, blurSampler, uv + d * 1.0, 0.0).rgb + textureSampleLevel(blurSrc, blurSampler, uv - d * 1.0, 0.0).rgb) * W1;
  acc = acc + (textureSampleLevel(blurSrc, blurSampler, uv + d * 2.0, 0.0).rgb + textureSampleLevel(blurSrc, blurSampler, uv - d * 2.0, 0.0).rgb) * W2;
  acc = acc + (textureSampleLevel(blurSrc, blurSampler, uv + d * 3.0, 0.0).rgb + textureSampleLevel(blurSrc, blurSampler, uv - d * 3.0, 0.0).rgb) * W3;
  acc = acc + (textureSampleLevel(blurSrc, blurSampler, uv + d * 4.0, 0.0).rgb + textureSampleLevel(blurSrc, blurSampler, uv - d * 4.0, 0.0).rgb) * W4;

  textureStore(blurDst, vec2<i32>(gid.xy), vec4<f32>(acc, 1.0));
}
