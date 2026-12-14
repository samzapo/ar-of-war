import * as THREE from 'three';
import { INCH_TO_M, SupportPlane } from '../types/game';

const SH_C0 = 0.2820947917738781;

/**
 * Metric Gaussian Splat asset in object-local Board Z-up coordinates
 * (X/Y centered around 0, lowest splat base around Z = 0).
 */
export interface GaussianSplatModelData {
  count: number;
  /** Interleaved XYZ centers [x, y, z, ...], length = count * 3 (meters). */
  centers: Float32Array;
  /** Interleaved linear Gaussian standard deviations [sx, sy, sz, ...], length = count * 3 (meters). */
  scales: Float32Array;
  /** Interleaved normalized quaternions [qx, qy, qz, qw, ...], length = count * 4. */
  rotations: Float32Array;
  /** Linear opacity in [0, 1], length = count. */
  opacities: Float32Array;
  /** Interleaved linear RGB in [0, 1] [r, g, b, ...], length = count * 3. */
  colorsLinear: Float32Array;
  /** Optional SH degree-1 coefficients in glTF Y-up space, length = count * 9 (3 VEC3 per splat). */
  sh1?: Float32Array;
  /** Optional SH degree-2 coefficients in glTF Y-up space, length = count * 15 (5 VEC3 per splat). */
  sh2?: Float32Array;
  /** Bounding metric extent [sizeX, sizeY, sizeZ] in meters. */
  sizeM: [number, number, number];
}

/**
 * Encodes a Board Z-up `GaussianSplatModelData` into a binary glTF 2.0 `.glb` using the
 * `KHR_gaussian_splatting` extension (`three/examples/jsm/loaders/GLTFGaussianSplatLoaderExtension.js`).
 *
 * Transforms coordinates from Board Z-up `(x, y, z)` to glTF Y-up `(x, z, -y)` so
 * `parseGlbToBoardObject`'s `+90°` X rotation restores exact Board Z-up orientation.
 */
export function encodeGaussianSplatGlb(
  model: GaussianSplatModelData,
  name = 'scanned-splat',
): ArrayBuffer {
  const n = Math.max(1, model.count);
  const posYUp = new Float32Array(n * 3);
  const scaleArr = new Float32Array(n * 3);
  const rotYUp = new Float32Array(n * 4);
  const opacityArr = new Float32Array(n);
  const sh0Arr = new Float32Array(n * 3);

  const minPos: [number, number, number] = [Infinity, Infinity, Infinity];
  const maxPos: [number, number, number] = [-Infinity, -Infinity, -Infinity];

  // q_rx(-90 deg) transforms Z-up orientations into glTF Y-up so parseGlb's +90 deg X restores them.
  const qRxNeg90 = new THREE.Quaternion(-Math.SQRT1_2, 0, 0, Math.SQRT1_2);
  const qTmp = new THREE.Quaternion();

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const i4 = i * 4;

    const gx = model.centers[i3];
    const gy = model.centers[i3 + 2];
    const gz = -model.centers[i3 + 1];

    posYUp[i3] = gx;
    posYUp[i3 + 1] = gy;
    posYUp[i3 + 2] = gz;

    if (gx < minPos[0]) minPos[0] = gx;
    if (gx > maxPos[0]) maxPos[0] = gx;
    if (gy < minPos[1]) minPos[1] = gy;
    if (gy > maxPos[1]) maxPos[1] = gy;
    if (gz < minPos[2]) minPos[2] = gz;
    if (gz > maxPos[2]) maxPos[2] = gz;

    scaleArr[i3] = Math.max(1e-4, model.scales[i3]);
    scaleArr[i3 + 1] = Math.max(1e-4, model.scales[i3 + 1]);
    scaleArr[i3 + 2] = Math.max(1e-4, model.scales[i3 + 2]);

    qTmp.set(
      model.rotations[i4],
      model.rotations[i4 + 1],
      model.rotations[i4 + 2],
      model.rotations[i4 + 3],
    );
    if (qTmp.lengthSq() < 1e-8) qTmp.set(0, 0, 0, 1);
    else qTmp.normalize();
    qTmp.premultiply(qRxNeg90).normalize();
    rotYUp[i4] = qTmp.x;
    rotYUp[i4 + 1] = qTmp.y;
    rotYUp[i4 + 2] = qTmp.z;
    rotYUp[i4 + 3] = qTmp.w;

    opacityArr[i] = Math.max(0, Math.min(1, model.opacities[i]));

    const r = Math.max(0, Math.min(1, model.colorsLinear[i3]));
    const g = Math.max(0, Math.min(1, model.colorsLinear[i3 + 1]));
    const b = Math.max(0, Math.min(1, model.colorsLinear[i3 + 2]));
    sh0Arr[i3] = (r - 0.5) / SH_C0;
    sh0Arr[i3 + 1] = (g - 0.5) / SH_C0;
    sh0Arr[i3 + 2] = (b - 0.5) / SH_C0;
  }

  const posBytes = new Uint8Array(posYUp.buffer);
  const scaleBytes = new Uint8Array(scaleArr.buffer);
  const rotBytes = new Uint8Array(rotYUp.buffer);
  const opBytes = new Uint8Array(opacityArr.buffer);
  const sh0Bytes = new Uint8Array(sh0Arr.buffer);

  const hasSh1 = Boolean(model.sh1 && model.sh1.length >= n * 9);
  const hasSh2 = hasSh1 && Boolean(model.sh2 && model.sh2.length >= n * 15);
  const extraShArrays: Array<{ semantic: string; bytes: Uint8Array }> = [];

  if (hasSh1) {
    const src1 = model.sh1!;
    for (let c = 0; c < 3; c++) {
      const buf = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const sOff = i * 9 + c * 3;
        const dOff = i * 3;
        buf[dOff] = Math.max(-0.99, Math.min(0.99, src1[sOff]));
        buf[dOff + 1] = Math.max(-0.99, Math.min(0.99, src1[sOff + 1]));
        buf[dOff + 2] = Math.max(-0.99, Math.min(0.99, src1[sOff + 2]));
      }
      extraShArrays.push({
        semantic: `KHR_gaussian_splatting:SH_DEGREE_1_COEF_${c}`,
        bytes: new Uint8Array(buf.buffer),
      });
    }
  }
  if (hasSh2) {
    const src2 = model.sh2!;
    for (let c = 0; c < 5; c++) {
      const buf = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const sOff = i * 15 + c * 3;
        const dOff = i * 3;
        buf[dOff] = Math.max(-0.99, Math.min(0.99, src2[sOff]));
        buf[dOff + 1] = Math.max(-0.99, Math.min(0.99, src2[sOff + 1]));
        buf[dOff + 2] = Math.max(-0.99, Math.min(0.99, src2[sOff + 2]));
      }
      extraShArrays.push({
        semantic: `KHR_gaussian_splatting:SH_DEGREE_2_COEF_${c}`,
        bytes: new Uint8Array(buf.buffer),
      });
    }
  }

  const posOff = 0;
  const scaleOff = posOff + posBytes.byteLength;
  const rotOff = scaleOff + scaleBytes.byteLength;
  const opOff = rotOff + rotBytes.byteLength;
  const sh0Off = opOff + opBytes.byteLength;
  let curOff = sh0Off + sh0Bytes.byteLength;

  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [
    { buffer: 0, byteOffset: posOff, byteLength: posBytes.byteLength },
    { buffer: 0, byteOffset: scaleOff, byteLength: scaleBytes.byteLength },
    { buffer: 0, byteOffset: rotOff, byteLength: rotBytes.byteLength },
    { buffer: 0, byteOffset: opOff, byteLength: opBytes.byteLength },
    { buffer: 0, byteOffset: sh0Off, byteLength: sh0Bytes.byteLength },
  ];
  const accessors: Array<Record<string, unknown>> = [
    {
      bufferView: 0,
      componentType: 5126,
      count: n,
      type: 'VEC3',
      min: minPos,
      max: maxPos,
    },
    { bufferView: 1, componentType: 5126, count: n, type: 'VEC3' },
    { bufferView: 2, componentType: 5126, count: n, type: 'VEC4' },
    { bufferView: 3, componentType: 5126, count: n, type: 'SCALAR' },
    { bufferView: 4, componentType: 5126, count: n, type: 'VEC3' },
  ];
  const attributes: Record<string, number> = {
    POSITION: 0,
    'KHR_gaussian_splatting:SCALE': 1,
    'KHR_gaussian_splatting:ROTATION': 2,
    'KHR_gaussian_splatting:OPACITY': 3,
    'KHR_gaussian_splatting:SH_DEGREE_0_COEF_0': 4,
  };
  const extraOffsets: number[] = [];
  for (const ex of extraShArrays) {
    const bvIdx = bufferViews.length;
    extraOffsets.push(curOff);
    bufferViews.push({ buffer: 0, byteOffset: curOff, byteLength: ex.bytes.byteLength });
    accessors.push({ bufferView: bvIdx, componentType: 5126, count: n, type: 'VEC3' });
    attributes[ex.semantic] = bvIdx;
    curOff += ex.bytes.byteLength;
  }

  const rawBinLen = curOff;
  const paddedBinLen = (rawBinLen + 3) & ~3;

  const gltfJson = {
    asset: {
      version: '2.0',
      generator: 'ar-of-war-3dgs',
    },
    extensionsUsed: ['KHR_gaussian_splatting'],
    extensionsRequired: ['KHR_gaussian_splatting'],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name }],
    meshes: [
      {
        name,
        primitives: [
          {
            mode: 0,
            attributes,
            extensions: {
              KHR_gaussian_splatting: {
                kernel: 'ellipse',
                colorSpace: 'lin_rec709_display',
                projection: 'perspective',
                sortingMethod: 'cameraDistance',
              },
            },
          },
        ],
      },
    ],
    buffers: [{ byteLength: paddedBinLen }],
    bufferViews,
    accessors,
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(gltfJson));
  const paddedJsonLen = (jsonBytes.length + 3) & ~3;
  const totalLen = 12 + 8 + paddedJsonLen + 8 + paddedBinLen;

  const out = new ArrayBuffer(totalLen);
  const view = new DataView(out);
  const u8 = new Uint8Array(out);

  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLen, true);

  view.setUint32(12, paddedJsonLen, true);
  view.setUint32(16, 0x4e4f534a, true);
  u8.set(jsonBytes, 20);
  for (let i = 20 + jsonBytes.length; i < 20 + paddedJsonLen; i++) {
    u8[i] = 0x20;
  }

  const binHdrOff = 20 + paddedJsonLen;
  view.setUint32(binHdrOff, paddedBinLen, true);
  view.setUint32(binHdrOff + 4, 0x004e4942, true);
  const binStart = binHdrOff + 8;
  u8.set(posBytes, binStart + posOff);
  u8.set(scaleBytes, binStart + scaleOff);
  u8.set(rotBytes, binStart + rotOff);
  u8.set(opBytes, binStart + opOff);
  u8.set(sh0Bytes, binStart + sh0Off);
  for (let i = 0; i < extraShArrays.length; i++) {
    u8.set(extraShArrays[i].bytes, binStart + extraOffsets[i]);
  }

  return out;
}

/**
 * Extracts elevated horizontal walkable support planes (e.g., 2nd/3rd story terrain floors)
 * from flattened upward-facing 2DGS surfels (`normal.z > 0.85`).
 */
export function extractSupportPlanesFromSplatData(
  model: Pick<GaussianSplatModelData, 'count' | 'centers' | 'scales' | 'rotations' | 'opacities'>,
  idPrefix: string,
  minAreaM2 = 0.0012,
): SupportPlane[] {
  const bands = new Map<
    number,
    { zSum: number; area: number; minX: number; maxX: number; minY: number; maxY: number }
  >();
  const q = new THREE.Quaternion();
  const nVec = new THREE.Vector3();

  for (let i = 0; i < model.count; i++) {
    if (model.opacities[i] < 0.2) continue;
    const i3 = i * 3;
    const i4 = i * 4;
    const z = model.centers[i3 + 2];
    if (z < 0.015) continue;

    const sx = model.scales[i3];
    const sy = model.scales[i3 + 1];
    const sz = model.scales[i3 + 2];
    // Identify flattened disk surfels whose thinnest principal axis aligns closely with +Z/-Z.
    const minAxis = sx <= sy && sx <= sz ? 0 : sy <= sz ? 1 : 2;
    const minS = minAxis === 0 ? sx : minAxis === 1 ? sy : sz;
    const otherArea =
      minAxis === 0
        ? Math.PI * sy * sz
        : minAxis === 1
          ? Math.PI * sx * sz
          : Math.PI * sx * sy;
    const maxOther = Math.max(sx, sy, sz);
    if (minS > maxOther * 0.72 && model.count > 200) continue;

    q.set(
      model.rotations[i4],
      model.rotations[i4 + 1],
      model.rotations[i4 + 2],
      model.rotations[i4 + 3],
    ).normalize();
    if (minAxis === 0) nVec.set(1, 0, 0);
    else if (minAxis === 1) nVec.set(0, 1, 0);
    else nVec.set(0, 0, 1);
    nVec.applyQuaternion(q);

    if (Math.abs(nVec.z) < 0.85) continue;

    const x = model.centers[i3];
    const y = model.centers[i3 + 1];
    const bin = Math.round(z / 0.012);
    const area = Math.max(1e-7, otherArea);
    const cur = bands.get(bin);
    if (!cur) {
      bands.set(bin, { zSum: z * area, area, minX: x, maxX: x, minY: y, maxY: y });
    } else {
      cur.zSum += z * area;
      cur.area += area;
      if (x < cur.minX) cur.minX = x;
      if (x > cur.maxX) cur.maxX = x;
      if (y < cur.minY) cur.minY = y;
      if (y > cur.maxY) cur.maxY = y;
    }
  }

  const planes: SupportPlane[] = [];
  let idx = 0;
  for (const b of bands.values()) {
    if (b.area < minAreaM2) continue;
    const spanArea = (b.maxX - b.minX) * (b.maxY - b.minY);
    if (spanArea < minAreaM2 * 0.6) continue;
    const zM = b.zSum / b.area;
    planes.push({
      id: `${idPrefix}-layer-${idx++}`,
      zM,
      minXM: b.minX,
      maxXM: b.maxX,
      minYM: b.minY,
      maxYM: b.maxY,
      label: `Elevated Surface (${(zM / INCH_TO_M).toFixed(1)}")`,
    });
  }
  return planes.sort((a, b) => a.zM - b.zM);
}
