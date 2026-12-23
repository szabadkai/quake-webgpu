// Clean HDR Bloom Extract — blooms ONLY true emitters (lava, torches, runes, lamps),
// glowing HDR particles, and ultra-bright specular peaks. Never blurs regular lit walls!

struct BloomUniforms {
  srcSize: vec2<f32>,
  dstSize: vec2<f32>,
  threshold: f32,
  knee: f32,
  radius: f32,
  pad: f32,
};

@group(0) @binding(0) var<uniform> params: BloomUniforms;
@group(0) @binding(1) var directTex: texture_2d<f32>;
@group(0) @binding(2) var indirectTex: texture_2d<f32>;
@group(0) @binding(3) var emissiveTex: texture_2d<f32>;
@group(0) @binding(4) var particleTex: texture_2d<f32>;
@group(0) @binding(5) var linearSampler: sampler;
@group(0) @binding(6) var outBloom: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dw = u32(params.dstSize.x);
  let dh = u32(params.dstSize.y);
  if (gid.x >= dw || gid.y >= dh) { return; }

  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / params.dstSize;
  let _unusedDir = textureSampleLevel(directTex, linearSampler, uv, 0.0).a;
  let refl = textureSampleLevel(indirectTex, linearSampler, uv, 0.0).rgb;
  let em = textureSampleLevel(emissiveTex, linearSampler, uv, 0.0).rgb;
  let pt = textureSampleLevel(particleTex, linearSampler, uv, 0.0).rgb;

  // Only genuine emitters, genuinely hot fire/sparks/explosions (never dark smoke!), and bright reflection peaks bloom
  let brightRefl = max(refl - vec3<f32>(params.threshold), vec3<f32>(0.0));
  let hotPt = max(pt - vec3<f32>(0.65), vec3<f32>(0.0));
  let res = em * 0.55 + hotPt * 0.72 + brightRefl * 0.38 + vec3<f32>(_unusedDir * 0.0);

  textureStore(outBloom, vec2<i32>(gid.xy), vec4<f32>(min(res, vec3<f32>(6.0)), 1.0));
}
