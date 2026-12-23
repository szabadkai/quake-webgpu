// Column-major 4x4 matrix math for Quake 1 right-handed Z-up world coordinates
// and WebGPU clip space (Z in [0, 1]).

export type Mat4 = Float32Array;

export function mat4Identity(): Mat4 {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

export function mat4Multiply(a: Mat4, b: Mat4, out: Mat4 = new Float32Array(16)): Mat4 {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4 + 0];
    const b1 = b[c * 4 + 1];
    const b2 = b[c * 4 + 2];
    const b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

export function mat4Invert(m: Mat4, out: Mat4 = new Float32Array(16)): Mat4 {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) {
    return mat4Identity();
  }
  det = 1.0 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

// Right-handed WebGPU perspective matrix (NDC Z in [0, 1], camera looks along -Z)
export function mat4PerspectiveWebGPU(
  fovYRad: number,
  aspect: number,
  near: number,
  far: number,
  out: Mat4 = new Float32Array(16)
): Mat4 {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1.0;
  out[14] = near * far * nf;
  return out;
}

// View matrix from Quake's camera basis (vright = +X, vup = +Y, -vpn = +Z)
export function mat4QuakeView(
  vieworg: readonly [number, number, number],
  vpn: readonly [number, number, number],
  vright: readonly [number, number, number],
  vup: readonly [number, number, number],
  out: Mat4 = new Float32Array(16)
): Mat4 {
  const rx = vright[0], ry = vright[1], rz = vright[2];
  const ux = vup[0], uy = vup[1], uz = vup[2];
  const bx = -vpn[0], by = -vpn[1], bz = -vpn[2]; // +Z camera axis = -forward
  const ox = vieworg[0], oy = vieworg[1], oz = vieworg[2];

  // Column-major: rows are (right, up, back)
  out[0] = rx; out[4] = ry; out[8] = rz; out[12] = -(rx * ox + ry * oy + rz * oz);
  out[1] = ux; out[5] = uy; out[9] = uz; out[13] = -(ux * ox + uy * oy + uz * oz);
  out[2] = bx; out[6] = by; out[10] = bz; out[14] = -(bx * ox + by * oy + bz * oz);
  out[3] = 0;  out[7] = 0;  out[11] = 0;  out[15] = 1;
  return out;
}

// Build Quake entity model matrix: Translate(origin) * Rz(yaw) * Ry(pitchSigned) * Rx(roll)
// Alias models use pitchSigned = -angles[0]; Brush models use pitchSigned = +angles[0].
export function mat4QuakeEntity(
  origin: readonly [number, number, number],
  anglesDeg: readonly [number, number, number],
  isBrush: boolean,
  scale = 1.0,
  out: Mat4 = new Float32Array(16)
): Mat4 {
  const deg = Math.PI / 180;
  const pitch = (isBrush ? anglesDeg[0] : -anglesDeg[0]) * deg;
  const yaw = anglesDeg[1] * deg;
  const roll = anglesDeg[2] * deg;

  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);

  // R = Rz(yaw) * Ry(pitch) * Rx(roll)
  const r00 = cy * cp;
  const r01 = cy * sp * sr - sy * cr;
  const r02 = cy * sp * cr + sy * sr;

  const r10 = sy * cp;
  const r11 = sy * sp * sr + cy * cr;
  const r12 = sy * sp * cr - cy * sr;

  const r20 = -sp;
  const r21 = cp * sr;
  const r22 = cp * cr;

  out[0] = r00 * scale; out[4] = r01 * scale; out[8] = r02 * scale; out[12] = origin[0];
  out[1] = r10 * scale; out[5] = r11 * scale; out[9] = r12 * scale; out[13] = origin[1];
  out[2] = r20 * scale; out[6] = r21 * scale; out[10] = r22 * scale; out[14] = origin[2];
  out[3] = 0;           out[7] = 0;           out[11] = 0;           out[15] = 1;
  return out;
}
