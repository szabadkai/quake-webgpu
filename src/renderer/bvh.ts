import { QSURF_SKY, QSURF_WATER } from '../engine/quakeBridge';

// Compact GPU-friendly SAH BVH for real-time WebGPU Compute Ray-Tracing of Quake 1 BSP worlds.
// BVHNode: 32 bytes (2 x vec4<f32>)
//   [0..2] minBounds.xyz, [3] leftOrFirst (bitcast u32)
//   [4..6] maxBounds.xyz, [7] triCount (bitcast u32: >0 = leaf, 0 = internal)
//
// RTriangle: 96 bytes (6 x vec4<f32>)
//   [0..2]  v0.xyz,     [3] u0
//   [4..6]  e1.xyz,     [7] v0_uv
//   [8..10] e2.xyz,     [11] du1
//   [12..14] normal.xyz, [15] dv1
//   [16] texId (u32), [17] surfFlags (u32), [18] du2 (f32), [19] dv2 (f32)
//   [20..22] emissive.xyz, [23] lmScale (f32)

export interface WorldBVHResult {
  nodeCount: number;
  triCount: number;
  nodesBuffer: GPUBuffer;
  trisBuffer: GPUBuffer;
  buildTimeMs: number;
}

const MAX_LEAF_TRIS = 4;
const SAH_BINS = 12;

export function buildWorldBVH(
  device: GPUDevice,
  worldVertsF32: Float32Array,
  worldVertsU32: Uint32Array,
  worldTriCount: number,
  avgEmissivePerTex: Float32Array
): WorldBVHResult {
  const tStart = performance.now();
  const stride = 16; // 16 words per QWorldVertex

  // Filter triangles: exclude SKY surfaces (let skylight pass through) and WATER (translucent)
  const validTris: number[] = [];
  for (let t = 0; t < worldTriCount; t++) {
    const i0 = (t * 3) * stride;
    const flags = worldVertsU32[i0 + 7];
    if (flags & (QSURF_SKY | QSURF_WATER)) continue;

    // Skip degenerate zero-area triangles
    const i1 = (t * 3 + 1) * stride;
    const i2 = (t * 3 + 2) * stride;
    const e1x = worldVertsF32[i1] - worldVertsF32[i0];
    const e1y = worldVertsF32[i1 + 1] - worldVertsF32[i0 + 1];
    const e1z = worldVertsF32[i1 + 2] - worldVertsF32[i0 + 2];
    const e2x = worldVertsF32[i2] - worldVertsF32[i0];
    const e2y = worldVertsF32[i2 + 1] - worldVertsF32[i0 + 1];
    const e2z = worldVertsF32[i2 + 2] - worldVertsF32[i0 + 2];
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    if (cx * cx + cy * cy + cz * cz < 1e-6) continue;

    validTris.push(t);
  }

  const N = validTris.length;
  if (N === 0) {
    const dummyNode = new Float32Array(8);
    const dummyTri = new Float32Array(24);
    const nodesBuffer = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const trisBuffer = device.createBuffer({
      size: 96,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(nodesBuffer, 0, dummyNode);
    device.queue.writeBuffer(trisBuffer, 0, dummyTri);
    return { nodeCount: 1, triCount: 0, nodesBuffer, trisBuffer, buildTimeMs: 0 };
  }

  // Precompute per-triangle AABBs & centroids
  const triMinX = new Float32Array(N);
  const triMinY = new Float32Array(N);
  const triMinZ = new Float32Array(N);
  const triMaxX = new Float32Array(N);
  const triMaxY = new Float32Array(N);
  const triMaxZ = new Float32Array(N);
  const centX = new Float32Array(N);
  const centY = new Float32Array(N);
  const centZ = new Float32Array(N);
  const triOrder = new Uint32Array(N);

  for (let k = 0; k < N; k++) {
    triOrder[k] = k;
    const t = validTris[k];
    const i0 = (t * 3 + 0) * stride;
    const i1 = (t * 3 + 1) * stride;
    const i2 = (t * 3 + 2) * stride;

    const x0 = worldVertsF32[i0], y0 = worldVertsF32[i0 + 1], z0 = worldVertsF32[i0 + 2];
    const x1 = worldVertsF32[i1], y1 = worldVertsF32[i1 + 1], z1 = worldVertsF32[i1 + 2];
    const x2 = worldVertsF32[i2], y2 = worldVertsF32[i2 + 1], z2 = worldVertsF32[i2 + 2];

    triMinX[k] = Math.min(x0, x1, x2);
    triMinY[k] = Math.min(y0, y1, y2);
    triMinZ[k] = Math.min(z0, z1, z2);
    triMaxX[k] = Math.max(x0, x1, x2);
    triMaxY[k] = Math.max(y0, y1, y2);
    triMaxZ[k] = Math.max(z0, z1, z2);
    centX[k] = (x0 + x1 + x2) * (1 / 3);
    centY[k] = (y0 + y1 + y2) * (1 / 3);
    centZ[k] = (z0 + z1 + z2) * (1 / 3);
  }

  const maxNodes = N * 2 + 2;
  const nodeBuf = new ArrayBuffer(maxNodes * 32);
  const nodeF32 = new Float32Array(nodeBuf);
  const nodeU32 = new Uint32Array(nodeBuf);
  let nodesUsed = 1; // Root = node 0

  const updateBounds = (nodeIdx: number, first: number, count: number) => {
    let minx = Infinity, miny = Infinity, minz = Infinity;
    let maxx = -Infinity, maxy = -Infinity, maxz = -Infinity;
    for (let i = first; i < first + count; i++) {
      const k = triOrder[i];
      if (triMinX[k] < minx) minx = triMinX[k];
      if (triMinY[k] < miny) miny = triMinY[k];
      if (triMinZ[k] < minz) minz = triMinZ[k];
      if (triMaxX[k] > maxx) maxx = triMaxX[k];
      if (triMaxY[k] > maxy) maxy = triMaxY[k];
      if (triMaxZ[k] > maxz) maxz = triMaxZ[k];
    }
    const o = nodeIdx * 8;
    nodeF32[o + 0] = minx - 0.01;
    nodeF32[o + 1] = miny - 0.01;
    nodeF32[o + 2] = minz - 0.01;
    nodeF32[o + 4] = maxx + 0.01;
    nodeF32[o + 5] = maxy + 0.01;
    nodeF32[o + 6] = maxz + 0.01;
  };

  // Scratch bin arrays for binned SAH
  const binCount = new Int32Array(SAH_BINS);
  const binMinX = new Float32Array(SAH_BINS);
  const binMinY = new Float32Array(SAH_BINS);
  const binMinZ = new Float32Array(SAH_BINS);
  const binMaxX = new Float32Array(SAH_BINS);
  const binMaxY = new Float32Array(SAH_BINS);
  const binMaxZ = new Float32Array(SAH_BINS);
  const leftArea = new Float32Array(SAH_BINS - 1);
  const leftCount = new Int32Array(SAH_BINS - 1);
  const rightArea = new Float32Array(SAH_BINS - 1);
  const rightCount = new Int32Array(SAH_BINS - 1);

  const area = (minx: number, miny: number, minz: number, maxx: number, maxy: number, maxz: number) => {
    const dx = Math.max(0, maxx - minx);
    const dy = Math.max(0, maxy - miny);
    const dz = Math.max(0, maxz - minz);
    return dx * dy + dy * dz + dz * dx;
  };

  const subdivide = (nodeIdx: number, first: number, count: number) => {
    updateBounds(nodeIdx, first, count);
    const o = nodeIdx * 8;
    nodeU32[o + 3] = first;
    nodeU32[o + 7] = count;

    if (count <= MAX_LEAF_TRIS) return;

    const parentArea = area(
      nodeF32[o + 0], nodeF32[o + 1], nodeF32[o + 2],
      nodeF32[o + 4], nodeF32[o + 5], nodeF32[o + 6]
    );
    let bestCost = count * parentArea;
    let bestAxis = -1;
    let bestSplitPos = 0;

    const cents = [centX, centY, centZ];

    for (let axis = 0; axis < 3; axis++) {
      const cArr = cents[axis];
      let bMin = Infinity, bMax = -Infinity;
      for (let i = first; i < first + count; i++) {
        const c = cArr[triOrder[i]];
        if (c < bMin) bMin = c;
        if (c > bMax) bMax = c;
      }
      if (bMax - bMin < 1e-4) continue;

      binCount.fill(0);
      binMinX.fill(Infinity); binMinY.fill(Infinity); binMinZ.fill(Infinity);
      binMaxX.fill(-Infinity); binMaxY.fill(-Infinity); binMaxZ.fill(-Infinity);

      const scale = SAH_BINS / (bMax - bMin);
      for (let i = first; i < first + count; i++) {
        const k = triOrder[i];
        let b = Math.floor((cArr[k] - bMin) * scale);
        if (b >= SAH_BINS) b = SAH_BINS - 1;
        if (b < 0) b = 0;
        binCount[b]++;
        if (triMinX[k] < binMinX[b]) binMinX[b] = triMinX[k];
        if (triMinY[k] < binMinY[b]) binMinY[b] = triMinY[k];
        if (triMinZ[k] < binMinZ[b]) binMinZ[b] = triMinZ[k];
        if (triMaxX[k] > binMaxX[b]) binMaxX[b] = triMaxX[k];
        if (triMaxY[k] > binMaxY[b]) binMaxY[b] = triMaxY[k];
        if (triMaxZ[k] > binMaxZ[b]) binMaxZ[b] = triMaxZ[k];
      }

      // Sweep left-to-right
      let lx0 = Infinity, ly0 = Infinity, lz0 = Infinity;
      let lx1 = -Infinity, ly1 = -Infinity, lz1 = -Infinity;
      let lc = 0;
      for (let b = 0; b < SAH_BINS - 1; b++) {
        lc += binCount[b];
        leftCount[b] = lc;
        if (binCount[b] > 0) {
          if (binMinX[b] < lx0) lx0 = binMinX[b];
          if (binMinY[b] < ly0) ly0 = binMinY[b];
          if (binMinZ[b] < lz0) lz0 = binMinZ[b];
          if (binMaxX[b] > lx1) lx1 = binMaxX[b];
          if (binMaxY[b] > ly1) ly1 = binMaxY[b];
          if (binMaxZ[b] > lz1) lz1 = binMaxZ[b];
        }
        leftArea[b] = lc > 0 ? area(lx0, ly0, lz0, lx1, ly1, lz1) : 0;
      }

      // Sweep right-to-left
      let rx0 = Infinity, ry0 = Infinity, rz0 = Infinity;
      let rx1 = -Infinity, ry1 = -Infinity, rz1 = -Infinity;
      let rc = 0;
      for (let b = SAH_BINS - 2; b >= 0; b--) {
        const rb = b + 1;
        rc += binCount[rb];
        rightCount[b] = rc;
        if (binCount[rb] > 0) {
          if (binMinX[rb] < rx0) rx0 = binMinX[rb];
          if (binMinY[rb] < ry0) ry0 = binMinY[rb];
          if (binMinZ[rb] < rz0) rz0 = binMinZ[rb];
          if (binMaxX[rb] > rx1) rx1 = binMaxX[rb];
          if (binMaxY[rb] > ry1) ry1 = binMaxY[rb];
          if (binMaxZ[rb] > rz1) rz1 = binMaxZ[rb];
        }
        rightArea[b] = rc > 0 ? area(rx0, ry0, rz0, rx1, ry1, rz1) : 0;
      }

      const binStep = (bMax - bMin) / SAH_BINS;
      for (let b = 0; b < SAH_BINS - 1; b++) {
        if (leftCount[b] === 0 || rightCount[b] === 0) continue;
        const cost = leftCount[b] * leftArea[b] + rightCount[b] * rightArea[b];
        if (cost < bestCost) {
          bestCost = cost;
          bestAxis = axis;
          bestSplitPos = bMin + (b + 1) * binStep;
        }
      }
    }

    if (bestAxis < 0) return;

    // Partition triOrder[first .. first+count) in-place
    const cArr = cents[bestAxis];
    let i = first;
    let j = first + count - 1;
    while (i <= j) {
      if (cArr[triOrder[i]] < bestSplitPos) {
        i++;
      } else {
        const tmp = triOrder[i];
        triOrder[i] = triOrder[j];
        triOrder[j] = tmp;
        j--;
      }
    }

    const leftN = i - first;
    if (leftN === 0 || leftN === count) return;

    const leftChild = nodesUsed;
    nodesUsed += 2;
    nodeU32[o + 3] = leftChild;
    nodeU32[o + 7] = 0; // internal node

    subdivide(leftChild, first, leftN);
    subdivide(leftChild + 1, i, count - leftN);
  };

  subdivide(0, 0, N);

  // Pack ordered triangles into compact 96-byte GPU RTriangle array
  const triBuf = new ArrayBuffer(N * 96);
  const triF32 = new Float32Array(triBuf);
  const triU32 = new Uint32Array(triBuf);

  for (let k = 0; k < N; k++) {
    const origIdx = validTris[triOrder[k]];
    const i0 = (origIdx * 3 + 0) * stride;
    const i1 = (origIdx * 3 + 1) * stride;
    const i2 = (origIdx * 3 + 2) * stride;
    const dst = k * 24;

    const x0 = worldVertsF32[i0], y0 = worldVertsF32[i0 + 1], z0 = worldVertsF32[i0 + 2];
    const x1 = worldVertsF32[i1], y1 = worldVertsF32[i1 + 1], z1 = worldVertsF32[i1 + 2];
    const x2 = worldVertsF32[i2], y2 = worldVertsF32[i2 + 1], z2 = worldVertsF32[i2 + 2];

    const u0 = worldVertsF32[i0 + 12], v0 = worldVertsF32[i0 + 13];
    const u1 = worldVertsF32[i1 + 12], v1 = worldVertsF32[i1 + 13];
    const u2 = worldVertsF32[i2 + 12], v2 = worldVertsF32[i2 + 13];

    const texId = worldVertsU32[i0 + 3];
    const surfFlags = worldVertsU32[i0 + 7];

    // v0, u0
    triF32[dst + 0] = x0;
    triF32[dst + 1] = y0;
    triF32[dst + 2] = z0;
    triF32[dst + 3] = u0;

    // e1 = v1 - v0, v0_uv
    triF32[dst + 4] = x1 - x0;
    triF32[dst + 5] = y1 - y0;
    triF32[dst + 6] = z1 - z0;
    triF32[dst + 7] = v0;

    // e2 = v2 - v0, du1
    triF32[dst + 8] = x2 - x0;
    triF32[dst + 9] = y2 - y0;
    triF32[dst + 10] = z2 - z0;
    triF32[dst + 11] = u1 - u0;

    // normal, dv1
    triF32[dst + 12] = worldVertsF32[i0 + 4];
    triF32[dst + 13] = worldVertsF32[i0 + 5];
    triF32[dst + 14] = worldVertsF32[i0 + 6];
    triF32[dst + 15] = v1 - v0;

    // texId, surfFlags, du2, dv2
    triU32[dst + 16] = texId;
    triU32[dst + 17] = surfFlags;
    triF32[dst + 18] = u2 - u0;
    triF32[dst + 19] = v2 - v0;

    // emissive RGB + boost
    const eBase = texId * 4;
    triF32[dst + 20] = avgEmissivePerTex[eBase + 0] || 0;
    triF32[dst + 21] = avgEmissivePerTex[eBase + 1] || 0;
    triF32[dst + 22] = avgEmissivePerTex[eBase + 2] || 0;
    triF32[dst + 23] = avgEmissivePerTex[eBase + 3] || 0;
  }

  const nodeBytes = nodesUsed * 32;
  const nodesBuffer = device.createBuffer({
    label: 'WorldBVHNodes',
    size: nodeBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(nodesBuffer, 0, nodeBuf, 0, nodeBytes);

  const trisBuffer = device.createBuffer({
    label: 'WorldRTriangles',
    size: triBuf.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(trisBuffer, 0, triBuf);

  return {
    nodeCount: nodesUsed,
    triCount: N,
    nodesBuffer,
    trisBuffer,
    buildTimeMs: performance.now() - tStart,
  };
}
