import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { renderTag36h11ToRgba } from '../src/board/apriltag36h11';
import { getBoardPreset, getBoardTrackingTags, getTagBoardCorners } from '../src/board/boardConfig';
import { DinoV2Matcher } from '../src/pose/dinov2Matcher';
import {
  DebugExportBundle,
  DebugSessionRecorder,
  decodeBinaryMaskRle,
} from '../src/debug/debugRecorder';
import { estimateFoundPose, FoundPoseAssetMeta, FoundPoseCropObservation } from '../src/pose/foundPose';
import { solveLinearSumAssignment } from '../src/pose/hungarian';
import {
  BinaryMaskFrame,
  executeLocalizationJob,
  extractMaskedMiniCropBuffers,
  localizeMinisFromMasks,
  refineLocalizedUnitPose,
  relocatePlacedUnitsCore,
} from '../src/pose/miniLocalizer';
import { refinePoseRenderAndCompare } from '../src/pose/renderCompare';
import { computeTerrainAwareForegroundMask } from '../src/pose/terrainBaseline';
import {
  applyOpenCvPoseToThreeCamera,
  computeOpenCvExtrinsicsFromMatrixWorld,
  computePinholeIntrinsics,
  computeTerrainVisualKey,
  computeUnitVisualKey,
  flipWebGlRgbaRows,
  reconcileScenePieces,
  samplePatch3dCentroids,
  ScenePieceEntry,
  unpackDepthBufferToXyz,
  unpackDepthRenderTargetPixels,
} from '../src/render/arScene';
import {
  cloneBoardObjectHierarchy,
  createTerrainObject,
  createUnitObject,
  extractObjectColorSignature,
  extractSupportPlanesFromMesh,
  installFastSplatBoundsAndRaycast,
  isGaussianSplatNode,
  parseGlbToBoardObject,
} from '../src/render/models';
import {
  extractGaussianSplatBuffersFromObject,
  hasGaussianSplatChild,
  rasterizeGaussianSplatBuffers,
  subsampleGaussianSplatBuffers,
} from '../src/render/splatRasterizer';
import {
  allocPoseEvalScratch,
  buildPreparedRoiFrames,
  evaluatePoseGaussNewton,
  refineSplatPoseIComMa,
  selectRoiFrameSpecs,
  solveLmStep3x3,
} from '../src/pose/splatPoseRefiner';
import {
  computeFrameSharpnessScore,
  evaluateCuratedViewpointCandidate,
  triangulateReticleTargetOnPlane,
} from '../src/pose/syncSweep';
import {
  buildWebGpuPoseUniforms,
  packSplatsForWebGpu,
  PROJECT_SPLATS_WGSL,
  RASTER_GN_WGSL,
  refineSplatPoseAsync,
} from '../src/pose/webgpuSplatRefiner';
import {
  decodeXFeatOutputTensors,
  matchKeypointsTo3dBank,
  solvePlanarSe2RansacFrom2d3d,
} from '../src/pose/xfeatKeypointPnp';
import { computePromptFrom3dTarget, segmentPromptedRoiFallback } from '../src/pose/promptedSegmenter';
import { alignRelativeDepthToMetricPlane, precomputeDepthMapsForViews } from '../src/scan/depthEstimator';
import { buildFastViewProjectors, computeVisualHullField } from '../src/scan/tsdfFusion';
import {
  encodeGaussianSplatGlb,
  extractSupportPlanesFromSplatData,
  GaussianSplatModelData,
} from '../src/scan/gaussianSplatGlb';
import { computeDeterministicAlphaMatte, precomputeNeuralMattesForViews } from '../src/scan/neuralMatting';
import {
  formatStorageBytes,
  inspectGlbKind,
  summarizeScanArchive,
} from '../src/storage/localStore';
import {
  encodeScanToGlbBinary,
  getScanCoasterTags,
  OrbitScanView,
  runOrbitScanReconstruction,
  ScanVolume,
} from '../src/scan/orbitScanner';
import {
  BoardCameraPose,
  formatBaseSummary,
  getBaseSpec,
  PlacedUnit,
  RetainedScanArchive,
  SupportPlane,
  TerrainPiece,
} from '../src/types/game';
import { detectAprilTags36h11, DetectedAprilTag } from '../src/vision/apriltagDetector';
import { computeScaledSweepTarget } from '../src/vision/cameraTuning';
import { extractRbriefDescriptor, rbriefSimilarity } from '../src/vision/learnedFeatures';
import {
  calibrateIntrinsicsAndDistortionFromMultiTagFrames,
  Correspondence2D3D,
  DistortedCameraIntrinsics,
  estimateCameraIntrinsics,
  getCameraCenterInBoard,
  projectBoardPoint,
  sanitizeCameraIntrinsicsDistortion,
  unprojectPixelToPlaneZ,
} from '../src/vision/pnpSolver';
import { PoseTrackerFilter } from '../src/vision/poseFilter';
import { VisionWorkerClient } from '../src/vision/visionClient';
import { VisualFeatureSlam } from '../src/vision/visualSlam';

function norm3(v: [number, number, number]): [number, number, number] {
  const n = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
}

function cross3v(a: [number, number, number], b: [number, number, number]): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function makeLookAtPose(eye: [number, number, number], target: [number, number, number]): BoardCameraPose {
  const f = norm3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
  const r = norm3(cross3v(f, [0, 0, 1]));
  const d = cross3v(f, r);
  const R = [r[0], r[1], r[2], d[0], d[1], d[2], f[0], f[1], f[2]];
  const t: [number, number, number] = [
    -(R[0] * eye[0] + R[1] * eye[1] + R[2] * eye[2]),
    -(R[3] * eye[0] + R[4] * eye[1] + R[5] * eye[2]),
    -(R[6] * eye[0] + R[7] * eye[1] + R[8] * eye[2]),
  ];
  return { R, t, reprojErrorPx: 0, visibleTagIds: [], timestampMs: 0 };
}

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c ^= bytes[i];
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  const crc = crc32(out.subarray(4, 8 + data.length));
  dv.setUint32(8 + data.length, crc, false);
  return out;
}

async function encodeTestPngRgba(width: number, height: number, rgba: Uint8ClampedArray): Promise<Uint8Array> {
  const raw = new Uint8Array(height * (1 + width * 4));
  for (let y = 0; y < height; y++) {
    const rowOff = y * (1 + width * 4);
    raw[rowOff] = 0; // filter None
    raw.set(rgba.subarray(y * width * 4, (y + 1) * width * 4), rowOff + 1);
  }
  const cs = new CompressionStream('deflate');
  const writer = cs.writable.getWriter();
  void writer.write(raw);
  void writer.close();
  const idatBytes = new Uint8Array(await new Response(cs.readable).arrayBuffer());

  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const cIhdr = makePngChunk('IHDR', ihdr);
  const cIdat = makePngChunk('IDAT', idatBytes);
  const cIend = makePngChunk('IEND', new Uint8Array(0));

  const out = new Uint8Array(sig.length + cIhdr.length + cIdat.length + cIend.length);
  let off = 0;
  for (const part of [sig, cIhdr, cIdat, cIend]) {
    out.set(part, off);
    off += part.length;
  }
  return out;
}

/** Builds a minimal UV-textured GLB (no COLOR_0) with an embedded PNG baseColorTexture. */
async function buildTestUvTexturedGlb(texRgba: Uint8ClampedArray, texW: number, texH: number): Promise<ArrayBuffer> {
  const pngBytes = await encodeTestPngRgba(texW, texH, texRgba);

  // Single upright quad / triangle pair in glTF Y-up: height = 0.05 m (Y in 0..0.05)
  const positions = new Float32Array([
    -0.015, 0.0, 0.0,
     0.015, 0.0, 0.0,
     0.015, 0.05, 0.0,
    -0.015, 0.05, 0.0,
  ]);
  const uvs = new Float32Array([
    0.1, 0.1,
    0.9, 0.1,
    0.9, 0.9,
    0.1, 0.9,
  ]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);

  const posBytes = new Uint8Array(positions.buffer);
  const uvBytes = new Uint8Array(uvs.buffer);
  const idxBytes = new Uint8Array(indices.buffer);

  const posOff = 0;
  const uvOff = posBytes.length;
  const idxOff = uvOff + uvBytes.length;
  const pngOff = (idxOff + idxBytes.length + 3) & ~3;
  const binLen = (pngOff + pngBytes.length + 3) & ~3;

  const bin = new Uint8Array(binLen);
  bin.set(posBytes, posOff);
  bin.set(uvBytes, uvOff);
  bin.set(idxBytes, idxOff);
  bin.set(pngBytes, pngOff);

  const jsonObj = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [
      {
        primitives: [
          {
            attributes: { POSITION: 0, TEXCOORD_0: 1 },
            indices: 2,
            material: 0,
          },
        ],
      },
    ],
    materials: [
      {
        pbrMetallicRoughness: {
          baseColorFactor: [1, 1, 1, 1],
          baseColorTexture: { index: 0 },
          metallicFactor: 0.1,
          roughnessFactor: 0.7,
        },
      },
    ],
    textures: [{ source: 0 }],
    images: [{ bufferView: 3, mimeType: 'image/png' }],
    bufferViews: [
      { buffer: 0, byteOffset: posOff, byteLength: posBytes.length, target: 34962 },
      { buffer: 0, byteOffset: uvOff, byteLength: uvBytes.length, target: 34962 },
      { buffer: 0, byteOffset: idxOff, byteLength: idxBytes.length, target: 34963 },
      { buffer: 0, byteOffset: pngOff, byteLength: pngBytes.length },
    ],
    accessors: [
      {
        bufferView: 0,
        componentType: 5126,
        count: 4,
        type: 'VEC3',
        min: [-0.015, 0, 0],
        max: [0.015, 0.05, 0],
      },
      { bufferView: 1, componentType: 5126, count: 4, type: 'VEC2' },
      { bufferView: 2, componentType: 5123, count: 6, type: 'SCALAR' },
    ],
    buffers: [{ byteLength: binLen }],
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(jsonObj));
  const paddedJsonLen = (jsonBytes.length + 3) & ~3;
  const totalLen = 12 + 8 + paddedJsonLen + 8 + binLen;
  const out = new ArrayBuffer(totalLen);
  const dv = new DataView(out);
  const u8 = new Uint8Array(out);

  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);
  dv.setUint32(12, paddedJsonLen, true);
  dv.setUint32(16, 0x4e4f534a, true);
  u8.set(jsonBytes, 20);
  for (let i = 20 + jsonBytes.length; i < 20 + paddedJsonLen; i++) u8[i] = 0x20;
  const bOff = 20 + paddedJsonLen;
  dv.setUint32(bOff, binLen, true);
  dv.setUint32(bOff + 4, 0x004e4942, true);
  u8.set(bin, bOff + 8);
  return out;
}

describe('Phase 1 rendering & GLB UV-texture foundations', () => {
  it('parses UV-textured GLB models and extracts accurate sRGB colorSignature from map textures', async () => {
    const texW = 8;
    const texH = 8;
    const texRgba = new Uint8ClampedArray(texW * texH * 4);
    for (let i = 0; i < texW * texH; i++) {
      // Rich crimson red armor texture (sRGB ~ [0.85, 0.12, 0.15])
      texRgba[i * 4] = 217;
      texRgba[i * 4 + 1] = 31;
      texRgba[i * 4 + 2] = 38;
      texRgba[i * 4 + 3] = 255;
    }
    const glbBuf = await buildTestUvTexturedGlb(texRgba, texW, texH);
    const parsed = await parseGlbToBoardObject(glbBuf);

    expect(parsed.sizeM[2]).toBeCloseTo(0.05, 3);
    const sig = extractObjectColorSignature(parsed.object);
    expect(sig).toBeDefined();
    expect(sig!.meanRgb[0]).toBeGreaterThan(0.75);
    expect(sig!.meanRgb[1]).toBeLessThan(0.2);
    expect(sig!.meanRgb[2]).toBeLessThan(0.25);
    expect(sig!.saturatedFrac).toBeGreaterThan(0.9);
  });

  it('round-trips Three.js camera matrixWorld <-> OpenCV pose and unprojects depth buffers to exact 3D XYZ & 16x16 patches', () => {
    const size = 32;
    const fovDeg = 35;
    const K = computePinholeIntrinsics(fovDeg, size, size);

    const cam = new THREE.PerspectiveCamera(fovDeg, 1, 0.005, 5);
    cam.up.set(0, 0, 1);
    cam.position.set(0.18, -0.14, 0.16);
    cam.lookAt(0, 0, 0.02);
    cam.updateMatrixWorld(true);

    const ext = computeOpenCvExtrinsicsFromMatrixWorld(cam.matrixWorld);
    const pose: BoardCameraPose = {
      R: ext.R,
      t: ext.t,
      reprojErrorPx: 0,
      visibleTagIds: [],
      timestampMs: 0,
    };

    const cam2 = new THREE.PerspectiveCamera(fovDeg, 1, 0.02, 15);
    cam2.matrixAutoUpdate = false;
    applyOpenCvPoseToThreeCamera(cam2, pose, K, 0.02, 15);
    for (let i = 0; i < 16; i++) {
      expect(cam2.matrixWorld.elements[i]).toBeCloseTo(cam.matrixWorld.elements[i], 5);
    }

    // Encode a known 3D world point P = (0.01, -0.005, 0.025) into a synthetic WebGL bottom-up RGBA depth buffer.
    const worldPt: [number, number, number] = [0.01, -0.005, 0.025];
    const pCamX = ext.R[0] * worldPt[0] + ext.R[1] * worldPt[1] + ext.R[2] * worldPt[2] + ext.t[0];
    const pCamY = ext.R[3] * worldPt[0] + ext.R[4] * worldPt[1] + ext.R[5] * worldPt[2] + ext.t[1];
    const pCamZ = ext.R[6] * worldPt[0] + ext.R[7] * worldPt[1] + ext.R[8] * worldPt[2] + ext.t[2];
    const u = K.fx * (pCamX / pCamZ) + K.cx;
    const v = K.fy * (pCamY / pCamZ) + K.cy;
    const px = Math.floor(u);
    const py = Math.floor(v);

    const maxDepthM = 2.5;
    const scaled = Math.round((pCamZ / maxDepthM) * 65535);
    const rByte = Math.floor(scaled / 256);
    const gByte = scaled - rByte * 256;

    const rawWebGlRgba = new Uint8Array(size * size * 4);
    const webGlRow = size - 1 - py;
    const off = (webGlRow * size + px) * 4;
    rawWebGlRgba[off] = rByte;
    rawWebGlRgba[off + 1] = gByte;
    rawWebGlRgba[off + 2] = 0;
    rawWebGlRgba[off + 3] = 255;

    const flipped = flipWebGlRgbaRows(rawWebGlRgba, size, size);
    expect(flipped[(py * size + px) * 4 + 3]).toBe(255);

    const { alphaMask, depthM } = unpackDepthRenderTargetPixels(rawWebGlRgba, size, size, maxDepthM, 0);
    expect(alphaMask[py * size + px]).toBe(1);
    expect(depthM[py * size + px]).toBeCloseTo(pCamZ, 4);

    // Exact pixel center (px + 0.5, py + 0.5) unprojection error <= 1 pixel ray offset (~2 mm)
    const xyz = unpackDepthBufferToXyz(depthM, alphaMask, size, size, K, pose);
    const pIdx = (py * size + px) * 3;
    expect(Math.hypot(xyz[pIdx] - worldPt[0], xyz[pIdx + 1] - worldPt[1], xyz[pIdx + 2] - worldPt[2])).toBeLessThan(0.004);

    const { patchPoints, patchForegroundFrac } = samplePatch3dCentroids(xyz, alphaMask, size, size, 16);
    const gx = Math.floor((px * 16) / size);
    const gy = Math.floor((py * 16) / size);
    const patchIdx = gy * 16 + gx;
    expect(patchForegroundFrac[patchIdx]).toBeGreaterThan(0);
    expect(patchPoints[patchIdx * 3 + 2]).toBeCloseTo(xyz[pIdx + 2], 5);
  });
});

describe('Upgrade A: Edge-gradient AprilTag, Brown-Conrady calibration, rBRIEF + BA SLAM, Continuous Gyro & WebXR', () => {
  it('detects AprilTag #21 on a dark cutting mat with uneven shadow gradient', () => {
    const W = 280;
    const H = 220;
    const rgba = new Uint8ClampedArray(W * H * 4);
    // Dark cutting mat background with soft diagonal shadow gradient
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = (y * W + x) * 4;
        const shade = Math.round(32 + (x / W) * 18 + (y / H) * 12);
        rgba[idx] = shade;
        rgba[idx + 1] = shade + 2;
        rgba[idx + 2] = shade + 5;
        rgba[idx + 3] = 255;
      }
    }
    // Render tag #21 with cellPx = 10 (100x100 px including quiet zone) inside dark mat
    const cellPx = 10;
    const tagRendered = renderTag36h11ToRgba(21, cellPx);
    const ox = 90;
    const oy = 60;
    for (let y = 0; y < tagRendered.height; y++) {
      for (let x = 0; x < tagRendered.width; x++) {
        const s = (y * tagRendered.width + x) * 4;
        const d = ((oy + y) * W + (ox + x)) * 4;
        // Smooth uneven shadow gradient across the tag on a dark cutting mat
        const shadowMul = 0.65 + 0.35 * (x / tagRendered.width);
        rgba[d] = Math.round(tagRendered.data[s] * shadowMul);
        rgba[d + 1] = Math.round(tagRendered.data[s + 1] * shadowMul);
        rgba[d + 2] = Math.round(tagRendered.data[s + 2] * shadowMul);
        rgba[d + 3] = 255;
      }
    }

    const dets = detectAprilTags36h11(rgba, W, H);
    const hit = dets.find((d) => d.id === 21);
    expect(hit).toBeDefined();
    expect(hit!.hamming).toBe(0);
    expect(Math.hypot(hit!.corners[0].x - (ox + cellPx), hit!.corners[0].y - (oy + cellPx))).toBeLessThan(3.0);
  });

  it('calibrates FOV + Brown-Conrady radial distortion (k1, k2) across multi-tag frames and round-trips projection/unprojection', () => {
    const preset = getBoardPreset('banner-24x48');
    const boardTags = getBoardTrackingTags(preset);
    const W = 640;
    const H = 480;
    const trueFov = 65;
    const trueK: DistortedCameraIntrinsics = {
      ...estimateCameraIntrinsics(W, H, trueFov),
      k1: -0.18,
      k2: 0.05,
    };

    const eyes: [number, number, number][] = [
      [0.0, -0.58, 0.42],
      [0.24, -0.52, 0.36],
      [-0.22, -0.49, 0.38],
      [0.12, -0.64, 0.48],
    ];
    const calFrames = eyes.map((eye, idx) => {
      const pose = makeLookAtPose(eye, [0, 0, 0]);
      const detections: DetectedAprilTag[] = boardTags.map((tag) => {
        const worldCorners = getTagBoardCorners(tag);
        const corners = worldCorners.map((pt) => {
          const p = projectBoardPoint(pose, trueK, pt);
          return { x: p.u, y: p.v };
        }) as DetectedAprilTag['corners'];
        return {
          id: tag.id,
          hamming: 0,
          decisionMargin: 85,
          corners,
          center: {
            x: (corners[0].x + corners[2].x) * 0.5,
            y: (corners[0].y + corners[2].y) * 0.5,
          },
        };
      });
      return { detections, boardTags, timestampMs: idx * 100 };
    });

    const cal = calibrateIntrinsicsAndDistortionFromMultiTagFrames(calFrames, boardTags, W, H, {
      initialFovDeg: 58,
      optimizeK2: true,
    });
    expect(cal).not.toBeNull();
    expect(Math.abs(cal!.fovDeg - trueFov)).toBeLessThan(1.2);
    expect(Math.abs(cal!.k1 - trueK.k1!)).toBeLessThan(0.025);
    expect(Math.abs(cal!.k2 - trueK.k2!)).toBeLessThan(0.025);
    expect(cal!.reprojErrorPx).toBeLessThan(0.25);

    const testPose = makeLookAtPose([0.1, -0.45, 0.35], [0, 0, 0]);
    const pt: [number, number, number] = [0.09, -0.06, 0.0];
    const proj = projectBoardPoint(testPose, cal!.intrinsics, pt);
    const unproj = unprojectPixelToPlaneZ(testPose, cal!.intrinsics, proj.u, proj.v, 0);
    expect(unproj).not.toBeNull();
    expect(Math.hypot(unproj![0] - pt[0], unproj![1] - pt[1])).toBeLessThan(0.002);
  });

  it('extracts rotation-invariant rBRIEF descriptors and runs continuous gyro + WebXR + sliding-window BA SLAM', () => {
    // 1. rBRIEF rotation invariance check
    const W = 96;
    const H = 96;
    const img0 = new Uint8Array(W * H);
    const imgRot = new Uint8Array(W * H);
    const theta = Math.PI / 3; // 60 deg
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const cx = 48;
    const cy = 48;

    const pattern = (x: number, y: number) => {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy > 32 * 32) return 30;
      return dx > 0 ? (dy > 0 ? 220 : 140) : 60;
    };
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        img0[y * W + x] = pattern(x, y);
        const rx = cx + (x - cx) * cosT + (y - cy) * sinT;
        const ry = cy - (x - cx) * sinT + (y - cy) * cosT;
        imgRot[y * W + x] = pattern(rx, ry);
      }
    }
    const d0 = extractRbriefDescriptor(img0, W, H, cx, cy);
    const d1 = extractRbriefDescriptor(imgRot, W, H, cx, cy);
    expect(d0).not.toBeNull();
    expect(d1).not.toBeNull();
    expect(rbriefSimilarity(d0!.words, d1!.words)).toBeGreaterThan(0.75);

    // 2. Continuous gyro attitude prediction (16ms step without waiting for 50ms dropout) + WebXR anchor round-trip
    const filter = new PoseTrackerFilter();
    const initPose = makeLookAtPose([0, -0.5, 0.4], [0, 0, 0]);
    filter.update(initPose, 1000);
    filter.applyGyroRateDegPerSec({ alpha: 0, beta: 30, gamma: 0 }, 0.016, 1016);
    const prior = filter.getAttitudePrior();
    expect(prior).not.toBeNull();
    expect(Math.hypot(prior![0] - initPose.R[0], prior![4] - initPose.R[4], prior![8] - initPose.R[8])).toBeGreaterThan(1e-4);

    filter.anchorBoardFromXr(initPose, {
      position: [0.2, 1.1, -0.3],
      orientation: [0, 0, 0, 1],
      timestampMs: 1020,
    });
    expect(filter.isWebXrAnchored()).toBe(true);
    const xrRec = filter.updateFromWebXr({
      position: [0.2, 1.1, -0.3],
      orientation: [0, 0, 0, 1],
      timestampMs: 1040,
    });
    expect(xrRec).not.toBeNull();
    expect(Math.hypot(xrRec!.t[0] - initPose.t[0], xrRec!.t[1] - initPose.t[1], xrRec!.t[2] - initPose.t[2])).toBeLessThan(1e-6);

    // 3. VisualFeatureSlam sliding-window Bundle Adjustment off-tag
    const preset = getBoardPreset('letter-8.5x11');
    const tags = getBoardTrackingTags(preset);
    const slam = new VisualFeatureSlam();
    slam.setBoardPreset(preset);

    const sw = 320;
    const sh = 240;
    const K: DistortedCameraIntrinsics = { ...estimateCameraIntrinsics(sw, sh, 62), k1: -0.08, k2: 0.02 };

    // Rich textured board landmarks in Z=0 and Z=0.04
    const pts3d: [number, number, number][] = [];
    for (let i = 0; i < 45; i++) {
      const a = i * 2.39996;
      const r = 0.04 + (i % 9) * 0.018;
      pts3d.push([Math.cos(a) * r, Math.sin(a) * r, (i % 3) * 0.02]);
    }
    const renderSyntheticScene = (pose: BoardCameraPose): Uint8ClampedArray => {
      const buf = new Uint8ClampedArray(sw * sh * 4);
      for (let i = 0; i < buf.length; i += 4) {
        buf[i] = 28;
        buf[i + 1] = 32;
        buf[i + 2] = 38;
        buf[i + 3] = 255;
      }
      for (let k = 0; k < pts3d.length; k++) {
        const p = projectBoardPoint(pose, K, pts3d[k]);
        const cxP = Math.round(p.u);
        const cyP = Math.round(p.v);
        if (cxP < 4 || cxP >= sw - 4 || cyP < 4 || cyP >= sh - 4) continue;
        for (let dy = -3; dy <= 3; dy++) {
          for (let dx = -3; dx <= 3; dx++) {
            const val = dx * dx + dy * dy <= 4 ? 235 : 55;
            const o = ((cyP + dy) * sw + (cxP + dx)) * 4;
            buf[o] = val;
            buf[o + 1] = (val + k * 7) & 255;
            buf[o + 2] = 200;
          }
        }
      }
      return buf;
    };

    let sawBa = false;
    let maxErrM = 0;
    for (let step = 0; step < 8; step++) {
      const eye: [number, number, number] = [-0.12 + step * 0.035, -0.32, 0.28];
      const truePose = makeLookAtPose(eye, [0, 0, 0.01]);
      const rgba = renderSyntheticScene(truePose);
      const tagCorrs: Correspondence2D3D[] = [];
      if (step < 2) {
        for (const tag of tags) {
          const corners = getTagBoardCorners(tag);
          for (const c of corners) {
            const pr = projectBoardPoint(truePose, K, c);
            tagCorrs.push({ X: c[0], Y: c[1], Z: c[2], u: pr.u, v: pr.v });
          }
        }
      }
      const res = slam.processFrame(rgba, sw, sh, K, step < 2 ? truePose : null, tagCorrs, step * 50);
      if (res.bundleAdjusted) sawBa = true;
      if (res.pose) {
        const estCam = getCameraCenterInBoard(res.pose);
        const err = Math.hypot(estCam[0] - eye[0], estCam[1] - eye[1], estCam[2] - eye[2]);
        if (err > maxErrM) maxErrM = err;
      }
    }
    expect(slam.getKeyframeCount()).toBeGreaterThanOrEqual(2);
    expect(sawBa).toBe(true);
    expect(maxErrM).toBeLessThan(0.035);
  });
});

describe('Upgrade B: Alpha matting, metric depth alignment, TSDF + photometric carving, UV-textured GLB', () => {
  it('computes deterministic alpha mattes, aligns relative depth to metric board plane, and reconstructs TSDF UV-textured GLB', async () => {
    const coasterTags = getScanCoasterTags('mini');
    const volume: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.035, heightM: 0.06 };
    const W = 128;
    const H = 128;
    const K = estimateCameraIntrinsics(W, H, 56);

    // L-shaped concave pillar inside volume so TSDF carves the concavity!
    const inLShape = (x: number, y: number, z: number) => {
      if (z < 0 || z > 0.044) return false;
      const inMain = Math.abs(x) <= 0.014 && Math.abs(y) <= 0.014;
      const inNotch = x > 0.002 && y > 0.002 && z > 0.005;
      return inMain && !inNotch;
    };

    const views: OrbitScanView[] = [];
    for (let i = 0; i < 14; i++) {
      const az = (i * Math.PI * 2) / 14;
      const elev = (i % 2 === 0 ? 30 : 46) * (Math.PI / 180);
      const r = 0.16;
      const eye: [number, number, number] = [Math.cos(az) * Math.cos(elev) * r, Math.sin(az) * Math.cos(elev) * r, 0.02 + Math.sin(elev) * r];
      const pose = makeLookAtPose(eye, [0, 0, 0.02]);
      const rgba = new Uint8ClampedArray(W * H * 4);
      const depthMap = new Float32Array(W * H);

      for (let py = 0; py < H; py++) {
        for (let px = 0; px < W; px++) {
          const idx = py * W + px;
          // Default background (neutral desk mat)
          rgba[idx * 4] = 175;
          rgba[idx * 4 + 1] = 178;
          rgba[idx * 4 + 2] = 182;
          rgba[idx * 4 + 3] = 255;

          const rayFloor = unprojectPixelToPlaneZ(pose, K, px + 0.5, py + 0.5, 0);
          const camC = getCameraCenterInBoard(pose);
          let bestZ = Infinity;
          let hitObj = false;

          if (rayFloor) {
            const dx = rayFloor[0] - camC[0];
            const dy = rayFloor[1] - camC[1];
            const dz = rayFloor[2] - camC[2];
            for (let s = 1; s <= 40; s++) {
              const tRay = 0.35 + (s / 40) * 0.72;
              const wx = camC[0] + dx * tRay;
              const wy = camC[1] + dy * tRay;
              const wz = camC[2] + dz * tRay;
              if (inLShape(wx, wy, wz)) {
                const zCam = pose.R[6] * wx + pose.R[7] * wy + pose.R[8] * wz + pose.t[2];
                if (zCam < bestZ) {
                  bestZ = zCam;
                  hitObj = true;
                }
                break;
              }
            }
          }

          if (hitObj && Number.isFinite(bestZ)) {
            depthMap[idx] = bestZ;
            rgba[idx * 4] = 35;
            rgba[idx * 4 + 1] = 105;
            rgba[idx * 4 + 2] = 225; // Ultramarine blue
          } else if (rayFloor) {
            const zCamFloor = pose.R[6] * rayFloor[0] + pose.R[7] * rayFloor[1] + pose.R[8] * rayFloor[2] + pose.t[2];
            depthMap[idx] = zCamFloor > 0.05 && zCamFloor < 2.0 ? zCamFloor : 0;
          }
        }
      }

      views.push({
        azimuthDeg: (az * 180) / Math.PI,
        elevationDeg: (elev * 180) / Math.PI,
        width: W,
        height: H,
        rgba,
        intrinsics: K,
        pose,
        depthMap,
      });
    }

    // 1. Check deterministic alpha matte on view 0
    const matte = computeDeterministicAlphaMatte(views[0], volume, coasterTags);
    expect(matte.length).toBe(W * H);
    let fgSum = 0;
    for (let i = 0; i < matte.length; i++) if (matte[i] > 0.5) fgSum++;
    expect(fgSum).toBeGreaterThan(20);

    // 2. Check inverse-disparity depth alignment against plane z=0
    const rawInvDisp = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) {
      rawInvDisp[i] = views[0].depthMap![i] > 0.05 ? 1.0 / views[0].depthMap![i] : 0;
    }
    const aligned = alignRelativeDepthToMetricPlane(rawInvDisp, W, H, views[0], volume, coasterTags);
    expect(aligned.mode).toBe('inverse');
    expect(aligned.medianErrorM).toBeLessThan(0.002);

    // 3. Reconstruct TSDF + UV-textured PNG GLB and parse in headless Node
    const res = await runOrbitScanReconstruction(views, volume, 'mini', 'tsdf-l-pillar', {
      tagSpecs: coasterTags,
      adaptiveResolution: false,
      gridXY: 44,
      gridZ: 52,
      bakeUvTexture: true,
      textureSize: 128,
    });
    expect(res.reconstructionMode).toBe('tsdf');
    expect(res.meshData.uvs).toBeDefined();
    expect(res.meshData.texturePng).toBeDefined();
    expect(res.meshData.vertexCount).toBeGreaterThan(30);

    const parsed = await parseGlbToBoardObject(res.glbBuffer);
    expect(parsed.sizeM[2]).toBeGreaterThan(0.03);

    // Verify vertexColors=false when map is attached (prevents double multiplication)
    let sawMappedMaterial = false;
    parsed.object.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.isMesh) {
        const mat = Array.isArray(m.material) ? m.material[0] : m.material;
        if (mat && 'map' in mat && mat.map) {
          sawMappedMaterial = true;
          expect(mat.vertexColors).toBe(false);
        }
      }
    });
    expect(sawMappedMaterial).toBe(true);

    const sig = extractObjectColorSignature(parsed.object);
    expect(sig).toBeDefined();
    expect(sig!.meanRgb[2]).toBeGreaterThan(sig!.meanRgb[0] * 1.8);
  });
});

describe('Upgrade C: 3D terrain occlusion, FoundPose 2D-3D patch PnP, Render-and-Compare & Hungarian assignment', () => {
  it('excludes terrain-occluded views in localizeMinisFromMasks and avoids z=0 terrain parallax false positives', () => {
    const W = 160;
    const H = 120;
    const K = estimateCameraIntrinsics(W, H, 60);
    const ruin: TerrainPiece = {
      id: 'ruin-wall-1',
      siteId: 'site-a',
      name: 'Ruin Wall',
      xM: 0,
      yM: -0.05,
      zM: 0,
      yawRad: 0,
      widthM: 0.22,
      depthM: 0.04,
      heightM: 0.14,
      kind: 'ruin-2story',
      supportPlanes: [],
    };
    const miniGt = { xM: 0, yM: 0.04, zM: 0, r: 0.016, h: 0.045 };

    // 4 cameras: 2 in front of wall (-Y, occluded by ruin wall!), 2 from the sides/rear (+Y, clear line of sight!)
    const eyes: [number, number, number][] = [
      [0.0, -0.36, 0.11], // occluded by ruin wall at y=-0.05, height=0.14
      [0.04, -0.35, 0.11], // occluded by ruin wall
      [0.24, 0.22, 0.24], // clear
      [-0.24, 0.22, 0.24], // clear
    ];

    const frames: BinaryMaskFrame[] = eyes.map((eye, idx) => {
      const pose = makeLookAtPose(eye, [0, 0.02, 0.02]);
      const mask = new Uint8Array(W * H);
      const terrainDepthM = new Float32Array(W * H).fill(Infinity);
      const isOccludedView = idx < 2;

      for (let py = 0; py < H; py++) {
        for (let px = 0; px < W; px++) {
          const i = py * W + px;
          // Project approximate wall depth for front views
          const wallRay = unprojectPixelToPlaneZ(pose, K, px + 0.5, py + 0.5, 0.04);
          if (isOccludedView && wallRay && Math.abs(wallRay[0]) < 0.12 && wallRay[1] >= -0.09 && wallRay[1] <= 0.0) {
            const zW = pose.R[6] * wallRay[0] + pose.R[7] * wallRay[1] + pose.R[8] * 0.07 + pose.t[2];
            terrainDepthM[i] = zW;
          }
          if (!isOccludedView) {
            // Project miniature column
            for (const zOff of [0.005, 0.015, 0.025, 0.038]) {
              const p = projectBoardPoint(pose, K, [miniGt.xM, miniGt.yM, zOff]);
              if (Math.hypot(px + 0.5 - p.u, py + 0.5 - p.v) <= 7) {
                mask[i] = 1;
              }
            }
          }
        }
      }
      return { width: W, height: H, mask, intrinsics: K, pose, terrainDepthM };
    });

    const detected = localizeMinisFromMasks(frames, [], {
      boundsM: [-0.2, 0.2, -0.2, 0.2],
      terrainPieces: [ruin],
      minViews: 2,
      minOccupancy: 0.6,
    });
    expect(detected.length).toBeGreaterThanOrEqual(1);
    const best = detected[0];
    expect(Math.hypot(best.xM - miniGt.xM, best.yM - miniGt.yM)).toBeLessThan(0.02);

    // Also verify computeTerrainAwareForegroundMask suppresses terrain pixels when terrainRgb matches currRgba
    const currRgba = new Uint8ClampedArray(W * H * 4);
    const terrainRgb = new Uint8ClampedArray(W * H * 4);
    const tDepth = new Float32Array(W * H).fill(Infinity);
    for (let i = 0; i < W * H; i++) {
      currRgba[i * 4] = 120;
      currRgba[i * 4 + 1] = 122;
      currRgba[i * 4 + 2] = 125;
      currRgba[i * 4 + 3] = 255;
      // Terrain region on left half matches static rendered terrainRgb (so no false foreground)
      if (i % W < W / 2) {
        terrainRgb[i * 4] = 120;
        terrainRgb[i * 4 + 1] = 122;
        terrainRgb[i * 4 + 2] = 125;
        terrainRgb[i * 4 + 3] = 255;
        tDepth[i] = 0.4;
      }
    }
    const fgMask = computeTerrainAwareForegroundMask({
      currRgba,
      currPose: frames[2].pose,
      currK: K,
      width: W,
      height: H,
      terrainDepthM: tDepth,
      terrainRgb,
      baselineRgba: new Uint8ClampedArray(W * H * 4).fill(30), // mismatched z=0 baseline that would falsely trigger without terrainRgb
      baselinePose: frames[3].pose,
      baselineK: K,
    });
    let leftTerrainFg = 0;
    for (let y = 10; y < H - 10; y++) {
      for (let x = 10; x < W / 2 - 10; x++) {
        leftTerrainFg += fgMask[y * W + x];
      }
    }
    expect(leftTerrainFg).toBe(0);
  });

  it('estimates continuous (x, y, yaw) via FoundPose 2D-3D patch PnP, Render-and-Compare, and Hungarian optimal assignment', async () => {
    // 1. FoundPose 2D-3D patch PnP
    const gridSize = 6;
    const patchDim = 384;
    const makeUnitToken = (p: number) => {
      const v = new Array<number>(patchDim).fill(0);
      v[p % patchDim] = 0.9;
      v[(p * 7 + 13) % patchDim] += 0.35;
      const n = Math.hypot(...v);
      return v.map((x) => x / n);
    };

    const trueYaw = 1.1;
    const trueX = 0.08;
    const trueY = -0.05;
    const templateCamYaw = 0.4;
    // Camera right vector in model-local frame for templateCamYaw: (-sin, cos) -> width across screen
    const locRightX = -Math.sin(templateCamYaw);
    const locRightY = Math.cos(templateCamYaw);
    const locFwdX = Math.cos(templateCamYaw);
    const locFwdY = Math.sin(templateCamYaw);

    const patchPoints: number[] = [];
    const patchTokens: number[] = [];
    const patchMask: number[] = [];
    for (let gy = 0; gy < gridSize; gy++) {
      for (let gx = 0; gx < gridSize; gx++) {
        const idx = gy * gridSize + gx;
        const horiz = (gx - 2.5) * 0.008;
        const depthOff = ((gx + gy) % 3 - 1) * 0.004;
        const mx = horiz * locRightX + depthOff * locFwdX;
        const my = horiz * locRightY + depthOff * locFwdY;
        const mz = 0.012 + (gridSize - 1 - gy) * 0.007;
        patchPoints.push(mx, my, mz);
        patchTokens.push(...makeUnitToken(idx));
        patchMask.push(1);
      }
    }

    const asset: FoundPoseAssetMeta = {
      id: 'foundpose-unit',
      name: 'Captain',
      faction: 'Astartes',
      baseId: 'round-32',
      heightM: 0.045,
      colorHex: '#3b82f6',
      silhouette: 'marine',
      templates: [
        {
          elevationDeg: 35,
          yawRad: templateCamYaw,
          embedding: new Array<number>(patchDim).fill(1 / Math.sqrt(patchDim)),
          patchGridSize: gridSize,
          patchTokens,
          patchPoints,
          patchMask,
        },
      ],
    };

    const W = 320;
    const H = 240;
    const K = estimateCameraIntrinsics(W, H, 58);
    // Camera at azimuth = trueYaw + templateCamYaw looking at (trueX, trueY, 0.02)
    const camAz = trueYaw + templateCamYaw;
    const eye: [number, number, number] = [
      trueX + Math.cos(camAz) * 0.11,
      trueY + Math.sin(camAz) * 0.11,
      0.085,
    ];
    const pose = makeLookAtPose(eye, [trueX, trueY, 0.025]);

    // Compute tight bounding crop around projected model-local patch points
    const cosY = Math.cos(trueYaw);
    const sinY = Math.sin(trueYaw);
    const projectedPts: Array<{ q: number; u: number; v: number }> = [];
    let minU = Infinity;
    let maxU = -Infinity;
    let minV = Infinity;
    let maxV = -Infinity;
    for (let q = 0; q < gridSize * gridSize; q++) {
      const mx = patchPoints[q * 3];
      const my = patchPoints[q * 3 + 1];
      const mz = patchPoints[q * 3 + 2];
      const wx = trueX + cosY * mx - sinY * my;
      const wy = trueY + sinY * mx + cosY * my;
      const pr = projectBoardPoint(pose, K, [wx, wy, mz]);
      projectedPts.push({ q, u: pr.u, v: pr.v });
      if (pr.u < minU) minU = pr.u;
      if (pr.u > maxU) maxU = pr.u;
      if (pr.v < minV) minV = pr.v;
      if (pr.v > maxV) maxV = pr.v;
    }
    const pad = 6;
    const cropRect = {
      x0: Math.floor(minU - pad),
      y0: Math.floor(minV - pad),
      width: Math.ceil(maxU - minU + pad * 2),
      height: Math.ceil(maxV - minV + pad * 2),
    };
    const qTokens = new Float32Array(gridSize * gridSize * patchDim);
    const qFgMask = new Uint8Array(gridSize * gridSize);
    for (const { q, u, v } of projectedPts) {
      const qx = Math.min(gridSize - 1, Math.max(0, Math.floor(((u - cropRect.x0) / cropRect.width) * gridSize)));
      const qy = Math.min(gridSize - 1, Math.max(0, Math.floor(((v - cropRect.y0) / cropRect.height) * gridSize)));
      const qp = qy * gridSize + qx;
      qFgMask[qp] = 1;
      const tok = makeUnitToken(q);
      for (let d = 0; d < patchDim; d++) {
        qTokens[qp * patchDim + d] = tok[d];
      }
    }

    const obs: FoundPoseCropObservation[] = [
      {
        cameraAzimuthRad: camAz,
        cameraElevationDeg: 35,
        embedding: asset.templates![0].embedding,
        cropRect,
        pose,
        intrinsics: K,
        patchGridSize: gridSize,
        patchTokens: qTokens,
        patchFgMask: qFgMask,
      },
    ];

    const fp = estimateFoundPose(obs, [asset], 0.032, 0.045, {
      supportZM: 0,
      initialCenterM: { xM: trueX + 0.01, yM: trueY - 0.01 },
      patchDim,
    });
    expect(fp).not.toBeNull();
    expect(fp!.usedPatchPnp).toBe(true);
    expect(Math.hypot((fp!.xM ?? 0) - trueX, (fp!.yM ?? 0) - trueY)).toBeLessThan(0.015);
    const dYaw = Math.abs(Math.atan2(Math.sin(fp!.yawRad - trueYaw), Math.cos(fp!.yawRad - trueYaw)));
    expect(dYaw).toBeLessThan(0.25);

    // 2. Hungarian optimal assignment (classic counterexample where greedy fails)
    const pairs = solveLinearSumAssignment([
      [1, 100],
      [2, 105],
    ]);
    // Greedy picks (0,0)=1 then (1,1)=105 -> total 106. Optimal picks (0,1)=100 + (1,0)=2 -> total 102!
    const totalCost = pairs.reduce((s, p) => s + p.cost, 0);
    expect(totalCost).toBe(102);

    // 3. Render-and-Compare silhouette optimization
    const rcFrames = [0, 1, 2].map((k) => {
      const a = k * 0.9 - 0.5;
      const p = makeLookAtPose([Math.cos(a) * 0.3, Math.sin(a) * 0.3, 0.24], [0.05, 0.04, 0.02]);
      const mask = new Uint8Array(W * H);
      for (let py = 0; py < H; py++) {
        for (let px = 0; px < W; px++) {
          for (const z of [0.005, 0.02, 0.035]) {
            const pr = projectBoardPoint(p, K, [0.05, 0.04, z]);
            if (Math.hypot(px + 0.5 - pr.u, py + 0.5 - pr.v) <= 8) {
              mask[py * W + px] = 1;
            }
          }
        }
      }
      return { width: W, height: H, mask, intrinsics: K, pose: p };
    });
    const rc = refinePoseRenderAndCompare(rcFrames, {
      initialX: 0.062,
      initialY: 0.029,
      zM: 0,
      initialYawRad: 0.2,
      widthM: 0.032,
      depthM: 0.032,
      heightM: 0.042,
      silhouetteKind: 'marine',
      maxShiftM: 0.02,
      maxYawDeltaRad: 0.5,
    });
    expect(Math.hypot(rc.xM - 0.05, rc.yM - 0.04)).toBeLessThan(Math.hypot(0.062 - 0.05, 0.029 - 0.04));

    // 4. executeLocalizationJob preserves unselected anchors and relocates selected unit cleanly
    const uSel: PlacedUnit = {
      id: 'u-sel',
      siteId: 's1',
      assetId: asset.id,
      label: 'Captain',
      xM: 0.0,
      yM: 0.0,
      zM: 0,
      yawRad: 0,
      baseId: 'round-32',
      heightM: 0.045,
      colorHex: '#3b82f6',
      silhouette: 'marine',
      confidence: 1,
    };
    const uAnchor: PlacedUnit = {
      ...uSel,
      id: 'u-anchor',
      label: 'Anchor',
      xM: -0.25,
      yM: 0.2,
    };
    const emptyRes = await executeLocalizationJob(
      {
        jobId: 'test-loc',
        siteId: 's1',
        boardPresetId: 'letter-8.5x11',
        supportPlanes: [] as SupportPlane[],
        baselineFrames: [],
        sweepFrames: [],
        candidateAssets: [asset],
        existingUnits: [uSel, uAnchor],
        selectedUnitIds: ['u-sel'],
        useDinov2: false,
      },
      new DinoV2Matcher(),
      'local-cpu',
    );
    const outAnchor = emptyRes.units.find((u) => u.id === 'u-anchor')!;
    expect(outAnchor.xM).toBe(-0.25);
    expect(outAnchor.yM).toBe(0.2);
  });

  it('recovers VisualFeatureSlam onto clean consistent AprilTag after large camera jump / lock pause', () => {
    const preset = getBoardPreset('banner-24x48');
    const tag0 = getBoardTrackingTags(preset)[0];
    const slam = new VisualFeatureSlam();
    slam.setBoardPreset(preset);

    const W = 320;
    const H = 240;
    const K = estimateCameraIntrinsics(W, H, 60);

    const renderBoard = (pose: BoardCameraPose): Uint8ClampedArray => {
      const rgba = new Uint8ClampedArray(W * H * 4);
      for (let v = 0; v < H; v++) {
        for (let u = 0; u < W; u++) {
          const pt = unprojectPixelToPlaneZ(pose, K, u + 0.5, v + 0.5, 0);
          let lum = 90;
          if (pt) {
            const gx = Math.floor((pt[0] + 2) / 0.025);
            const gy = Math.floor((pt[1] + 2) / 0.025);
            const h = ((gx * 73856093) ^ (gy * 19349663)) & 31;
            lum = h < 10 ? 225 : h < 20 ? 45 : 130;
          }
          const idx = (v * W + u) * 4;
          rgba[idx] = lum;
          rgba[idx + 1] = lum;
          rgba[idx + 2] = lum;
          rgba[idx + 3] = 255;
        }
      }
      return rgba;
    };

    const corners = getTagBoardCorners(tag0);
    const makeCorrs = (pose: BoardCameraPose): Correspondence2D3D[] =>
      corners.map((wc) => {
        const p = projectBoardPoint(pose, K, wc);
        return { X: wc[0], Y: wc[1], Z: wc[2], u: p.u, v: p.v };
      });

    // 1. Initial lock at poseA
    const poseA = makeLookAtPose([tag0.xM - 0.1, tag0.yM - 0.35, 0.38], [tag0.xM, tag0.yM, 0]);
    const rInit = slam.processFrame(
      renderBoard(poseA),
      W,
      H,
      K,
      { ...poseA, visibleTagIds: [tag0.id], reprojErrorPx: 0.2 },
      makeCorrs(poseA),
      0,
    );
    expect(rInit.mode).toBe('tag-lock');

    // 2. Camera jumps > 35 cm & rotates > 25 deg (simulating moving while frame was locked)
    const poseB = makeLookAtPose([tag0.xM + 0.28, tag0.yM - 0.22, 0.44], [tag0.xM, tag0.yM, 0]);
    const imgB = renderBoard(poseB);
    const tagB: BoardCameraPose = { ...poseB, visibleTagIds: [tag0.id], reprojErrorPx: 0.2 };
    const corrsB = makeCorrs(poseB);

    let lastRes = rInit;
    for (let f = 1; f <= 6; f++) {
      lastRes = slam.processFrame(imgB, W, H, K, tagB, corrsB, f * 50);
    }

    expect(lastRes.pose).not.toBeNull();
    expect(lastRes.mode === 'tag-lock' || lastRes.mode === 'tag+slam').toBe(true);
    expect(lastRes.pose!.visibleTagIds).toContain(tag0.id);
    const estCam = getCameraCenterInBoard(lastRes.pose!);
    const trueCam = getCameraCenterInBoard(poseB);
    expect(Math.hypot(estCam[0] - trueCam[0], estCam[1] - trueCam[1], estCam[2] - trueCam[2])).toBeLessThan(0.02);
  });

  it('references only valid DOM element IDs present in index.html', async () => {
    const { readFileSync } = await import('node:fs');
    const { resolve } = await import('node:path');
    const html = readFileSync(resolve(process.cwd(), 'index.html'), 'utf8');
    const mainTs = readFileSync(resolve(process.cwd(), 'src/main.ts'), 'utf8');
    const htmlIds = new Set(Array.from(html.matchAll(/id="([^"]+)"/g), (m) => m[1]));
    const missing: string[] = [];
    for (const m of mainTs.matchAll(/(?:el<[^>]+>\(|getElementById\()['"]([^'"]+)['"]\)/g)) {
      if (!htmlIds.has(m[1])) missing.push(m[1]);
    }
    expect(missing).toEqual([]);
  });

  it('displays circular bases in diameter (mm) across type helpers and HTML inputs', async () => {
    const { readFileSync } = await import('node:fs');
    const { resolve } = await import('node:path');
    expect(formatBaseSummary('circle-r16', 0)).toBe('Circle 32 mm Ø');
    expect(formatBaseSummary('round-32', 0)).toBe('Circle 32 mm Ø');
    expect(getBaseSpec('round-34').label).toBe('Circle 34 mm Ø');
    expect(getBaseSpec('circle-r20').label).toBe('Circle 40 mm Ø');

    const html = readFileSync(resolve(process.cwd(), 'index.html'), 'utf8');
    expect(html).toContain('id="input-viewer-base-diam"');
    expect(html).toContain('id="input-new-base-diam"');
    expect(html).not.toContain('id="input-viewer-base-radius"');
    expect(html).not.toContain('id="input-new-base-radius"');
  });

  it('round-trips KHR_gaussian_splatting .glb models, cloning modes, color signature & support planes', async () => {
    const nx = 6;
    const ny = 6;
    const count = nx * ny * 2;
    const centers = new Float32Array(count * 3);
    const scales = new Float32Array(count * 3);
    const rotations = new Float32Array(count * 4);
    const opacities = new Float32Array(count);
    const colorsLinear = new Float32Array(count * 3);

    let idx = 0;
    for (const z of [0.004, 0.042]) {
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const x = (ix - (nx - 1) * 0.5) * 0.01;
          const y = (iy - (ny - 1) * 0.5) * 0.01;
          centers[idx * 3] = x;
          centers[idx * 3 + 1] = y;
          centers[idx * 3 + 2] = z;
          scales[idx * 3] = 0.006;
          scales[idx * 3 + 1] = 0.006;
          scales[idx * 3 + 2] = 0.0012;
          rotations[idx * 4 + 3] = 1;
          opacities[idx] = 0.92;
          // Distinct crimson-orange paint for color signature checks.
          colorsLinear[idx * 3] = 0.78;
          colorsLinear[idx * 3 + 1] = 0.14;
          colorsLinear[idx * 3 + 2] = 0.06;
          idx++;
        }
      }
    }

    const sh1 = new Float32Array(count * 9);
    const sh2 = new Float32Array(count * 15);
    for (let i = 0; i < count; i++) {
      sh1[i * 9] = 0.08;
      sh1[i * 9 + 4] = -0.05;
      sh2[i * 15 + 2] = 0.04;
      sh2[i * 15 + 14] = -0.03;
    }

    const splatModel: GaussianSplatModelData = {
      count,
      centers,
      scales,
      rotations,
      opacities,
      colorsLinear,
      sh1,
      sh2,
      sizeM: [0.062, 0.062, 0.04],
    };

    const planesDirect = extractSupportPlanesFromSplatData(splatModel, 'splat-test', 0.0005);
    expect(planesDirect.length).toBeGreaterThanOrEqual(1);
    expect(Math.abs(planesDirect[0].zM - 0.042)).toBeLessThan(0.006);

    const glbBuf = encodeGaussianSplatGlb(splatModel, 'ruin-splat');
    const parsed = await parseGlbToBoardObject(glbBuf);
    expect(hasGaussianSplatChild(parsed.object)).toBe(true);
    let loadedSh1 = false;
    let loadedSh2 = false;
    parsed.object.traverse((obj) => {
      const g = obj as unknown as { isGaussianSplat?: boolean; splatGeometry?: THREE.BufferGeometry };
      if (g.isGaussianSplat && g.splatGeometry) {
        loadedSh1 = Boolean(g.splatGeometry.getAttribute('sphericalHarmonics1'));
        loadedSh2 = Boolean(g.splatGeometry.getAttribute('sphericalHarmonics2'));
      }
    });
    expect(loadedSh1).toBe(true);
    expect(loadedSh2).toBe(true);
    expect(parsed.sizeM[0]).toBeGreaterThan(0.045);
    expect(parsed.sizeM[2]).toBeGreaterThan(0.032);
    expect(parsed.sizeM[2]).toBeLessThan(0.045); // Tight center bounds (not inflated by ±2*maxScale)
    expect(parsed.supportPlanes.length).toBeGreaterThanOrEqual(1);

    // Verify extracted buffers stay grounded at z = 0 (no Z-float) and preserve unpacked SH1/SH2 across subsampling
    const extractedSplat = extractGaussianSplatBuffersFromObject(parsed.object);
    expect(extractedSplat).not.toBeNull();
    let minExtractedZ = Infinity;
    for (let i = 0; i < extractedSplat!.count; i++) {
      minExtractedZ = Math.min(minExtractedZ, extractedSplat!.centers[i * 3 + 2]);
    }
    expect(Math.abs(minExtractedZ)).toBeLessThan(0.001);
    expect(extractedSplat!.sh1?.length).toBe(count * 9);
    expect(extractedSplat!.sh2?.length).toBe(count * 15);
    expect(extractedSplat!.shBasisMatrix?.length).toBe(9);
    expect(Math.abs(extractedSplat!.sh1![0] - 0.08)).toBeLessThan(0.015);
    const subSampled = subsampleGaussianSplatBuffers(extractedSplat!, Math.max(8, Math.floor(count / 2)));
    expect(subSampled.sh1?.length).toBe(subSampled.count * 9);
    expect(subSampled.sh2?.length).toBe(subSampled.count * 15);

    const sig = extractObjectColorSignature(parsed.object);
    expect(sig).toBeDefined();
    expect(sig!.meanRgb[0]).toBeGreaterThan(sig!.meanRgb[2] + 0.3);

    const solidClone = cloneBoardObjectHierarchy(parsed.object, 'solid', new THREE.MeshBasicMaterial());
    expect(hasGaussianSplatChild(solidClone)).toBe(true);
    const ghostClone = cloneBoardObjectHierarchy(parsed.object, 'ghost', new THREE.MeshBasicMaterial());
    expect(hasGaussianSplatChild(ghostClone)).toBe(true);
    let ghostHasSh2 = false;
    ghostClone.traverse((obj) => {
      const g = obj as unknown as { isGaussianSplat?: boolean; splatGeometry?: THREE.BufferGeometry };
      if (g.isGaussianSplat && g.splatGeometry?.getAttribute('sphericalHarmonics2')) {
        ghostHasSh2 = true;
      }
    });
    expect(ghostHasSh2).toBe(true);
    const occludeClone = cloneBoardObjectHierarchy(
      parsed.object,
      'occlude',
      new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true }),
    );
    expect(hasGaussianSplatChild(occludeClone)).toBe(false);

    const meshPlanes = extractSupportPlanesFromMesh(parsed.object, 'mesh-splat', 0.0005);
    expect(meshPlanes.length).toBeGreaterThanOrEqual(1);
  });

  it('reconstructs asymmetric painted miniature as KHR_gaussian_splatting .glb and localizes (x, y, yaw) via iComMa splat refinement', async () => {
    const coasterTags = getScanCoasterTags('mini');
    const W = 128;
    const H = 128;
    const K = estimateCameraIntrinsics(W, H, 42);
    const volume: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.036, heightM: 0.075 };

    // Asymmetric 2-tone miniature: box torso [-14..14mm, -10..10mm, 0..56mm], crimson front (+X) & blue back (-X),
    // plus an outstretched weapon arm at +Y.
    const intersectMini = (
      ox: number,
      oy: number,
      oz: number,
      dx: number,
      dy: number,
      dz: number,
    ): { t: number; x: number; y: number; z: number } | null => {
      const hitBox = (minX: number, maxX: number, minY: number, maxY: number, minZ: number, maxZ: number) => {
        const tx0 = (minX - ox) / (dx || 1e-9);
        const tx1 = (maxX - ox) / (dx || 1e-9);
        const ty0 = (minY - oy) / (dy || 1e-9);
        const ty1 = (maxY - oy) / (dy || 1e-9);
        const tz0 = (minZ - oz) / (dz || 1e-9);
        const tz1 = (maxZ - oz) / (dz || 1e-9);
        const tmin = Math.max(Math.min(tx0, tx1), Math.min(ty0, ty1), Math.min(tz0, tz1));
        const tmax = Math.min(Math.max(tx0, tx1), Math.max(ty0, ty1), Math.max(tz0, tz1));
        if (tmax >= Math.max(0.05, tmin)) return tmin;
        return null;
      };
      const tBody = hitBox(-0.013, 0.013, -0.01, 0.01, 0.002, 0.056);
      const tArm = hitBox(-0.004, 0.018, 0.008, 0.022, 0.028, 0.044);
      const tBest =
        tBody !== null && tArm !== null ? Math.min(tBody, tArm) : tBody ?? tArm;
      if (tBest === null) return null;
      return { t: tBest, x: ox + tBest * dx, y: oy + tBest * dy, z: oz + tBest * dz };
    };

    const views: OrbitScanView[] = [];
    for (let vi = 0; vi < 12; vi++) {
      const azDeg = vi * 30;
      const az = (azDeg * Math.PI) / 180;
      const elev = 32 * (Math.PI / 180);
      const dist = 0.24;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elev) * dist,
        Math.sin(az) * Math.cos(elev) * dist,
        0.025 + Math.sin(elev) * dist,
      ];
      const pose = makeLookAtPose(eye, [0, 0, 0.025]);
      const rgba = new Uint8ClampedArray(W * H * 4);
      const mask = new Uint8Array(W * H);
      const depthMap = new Float32Array(W * H);

      const { R } = pose;
      for (let py = 0; py < H; py++) {
        for (let px = 0; px < W; px++) {
          const pIdx = py * W + px;
          const vx = (px + 0.5 - K.cx) / K.fx;
          const vy = (py + 0.5 - K.cy) / K.fy;
          const invLen = 1 / Math.hypot(vx, vy, 1);
          const cx = vx * invLen;
          const cy = vy * invLen;
          const cz = invLen;
          const dx = R[0] * cx + R[3] * cy + R[6] * cz;
          const dy = R[1] * cx + R[4] * cy + R[7] * cz;
          const dz = R[2] * cx + R[5] * cy + R[8] * cz;

          const hit = intersectMini(eye[0], eye[1], eye[2], dx, dy, dz);
          if (hit) {
            mask[pIdx] = 1;
            const zCam = R[6] * (hit.x - eye[0]) + R[7] * (hit.y - eye[1]) + R[8] * (hit.z - eye[2]);
            depthMap[pIdx] = zCam;
            // Bright red front (+X), vivid blue back (-X), gold weapon arm (+Y)
            if (hit.y > 0.011) {
              rgba[pIdx * 4] = 235;
              rgba[pIdx * 4 + 1] = 190;
              rgba[pIdx * 4 + 2] = 45;
            } else if (hit.x >= 0) {
              rgba[pIdx * 4] = 220;
              rgba[pIdx * 4 + 1] = 40;
              rgba[pIdx * 4 + 2] = 40;
            } else {
              rgba[pIdx * 4] = 40;
              rgba[pIdx * 4 + 1] = 115;
              rgba[pIdx * 4 + 2] = 235;
            }
            rgba[pIdx * 4 + 3] = 255;
          } else {
            const pFloor = unprojectPixelToPlaneZ(pose, K, px + 0.5, py + 0.5, 0);
            if (pFloor) {
              const zCam = R[6] * (pFloor[0] - eye[0]) + R[7] * (pFloor[1] - eye[1]) + R[8] * (pFloor[2] - eye[2]);
              depthMap[pIdx] = Math.max(0.05, zCam);
            }
            rgba[pIdx * 4] = 24;
            rgba[pIdx * 4 + 1] = 28;
            rgba[pIdx * 4 + 2] = 34;
            rgba[pIdx * 4 + 3] = 255;
          }
        }
      }

      views.push({ azimuthDeg: azDeg, elevationDeg: 32, width: W, height: H, rgba, mask, depthMap, intrinsics: K, pose });
    }

    // 1. Scan directly to KHR_gaussian_splatting .glb (verify differentiable optimization reduces photometric error)
    const resUnopt = await runOrbitScanReconstruction(views, volume, 'mini', 'crimson-knight-unopt', {
      outputFormat: 'gaussian-splat',
      tagSpecs: coasterTags,
      adaptiveResolution: false,
      gridXY: 40,
      gridZ: 48,
      maxSplats: 2600,
      optimizeEpochs: 0,
    });
    const res = await runOrbitScanReconstruction(views, volume, 'mini', 'crimson-knight-splat', {
      outputFormat: 'gaussian-splat',
      tagSpecs: coasterTags,
      adaptiveResolution: false,
      gridXY: 40,
      gridZ: 48,
      maxSplats: 2600,
      optimizeEpochs: 8,
    });

    expect(res.reconstructionMode).toBe('gaussian-splat');
    expect(res.splatData).toBeDefined();
    expect(res.splatData!.count).toBeGreaterThan(250);
    expect(res.meshData.sizeM[2]).toBeGreaterThan(0.042);

    // 2. Parse GLB and verify GaussianSplat buffers extract cleanly & optimizeEpochs lowers photometric error
    const parsedUnopt = await parseGlbToBoardObject(resUnopt.glbBuffer);
    const splatUnoptBuf = extractGaussianSplatBuffersFromObject(parsedUnopt.object);
    expect(splatUnoptBuf).not.toBeNull();
    const parsed = await parseGlbToBoardObject(res.glbBuffer);
    const splatBuf = extractGaussianSplatBuffersFromObject(parsed.object);
    expect(splatBuf).not.toBeNull();
    expect(splatBuf!.count).toBe(res.splatData!.count);

    const meanViewL1 = (buf: NonNullable<typeof splatBuf>) => {
      let sum = 0;
      let cnt = 0;
      for (const vi of [0, 3, 6, 9]) {
        const v = views[vi];
        const ren = rasterizeGaussianSplatBuffers(buf, {
          width: W,
          height: H,
          pose: v.pose,
          intrinsics: v.intrinsics,
          backgroundRgba: [24, 28, 34, 255],
          outputSrgb: true,
        });
        for (let p = 0; p < W * H; p++) {
          const p4 = p * 4;
          sum +=
            Math.abs(ren.rgba[p4] - v.rgba[p4]) +
            Math.abs(ren.rgba[p4 + 1] - v.rgba[p4 + 1]) +
            Math.abs(ren.rgba[p4 + 2] - v.rgba[p4 + 2]);
          cnt += 3;
        }
      }
      return sum / Math.max(1, cnt);
    };
    expect(meanViewL1(splatBuf!)).toBeLessThan(meanViewL1(splatUnoptBuf!) * 0.85);

    // 3. Place the scanned splat model at ground-truth pose and recover (x, y, yaw) via iComMa refinement
    const trueX = 0.085;
    const trueY = -0.045;
    const trueYaw = 1.95; // ~112 deg
    const sweepFrames = [0, 75, 165, 250].map((deg) => {
      const a = (deg * Math.PI) / 180;
      const eye: [number, number, number] = [
        trueX + Math.cos(a) * 0.22,
        trueY + Math.sin(a) * 0.22,
        0.16,
      ];
      const pose = makeLookAtPose(eye, [trueX, trueY, 0.025]);
      const rendered = rasterizeGaussianSplatBuffers(splatBuf!, {
        width: W,
        height: H,
        pose,
        intrinsics: K,
        objectPose: { xM: trueX, yM: trueY, zM: 0, yawRad: trueYaw },
        backgroundRgba: [24, 28, 34, 255],
        outputSrgb: true,
      });
      const mask = new Uint8Array(W * H);
      for (let i = 0; i < mask.length; i++) {
        mask[i] = rendered.alphaMask[i] > 0.35 ? 1 : 0;
      }
      return {
        width: W,
        height: H,
        rgba: rendered.rgba,
        mask,
        alphaMask: rendered.alphaMask,
        intrinsics: K,
        pose,
      };
    });

    // Perturb XY by 10 mm and start near opposite yaw (180° wrong!)
    const refined = refineSplatPoseIComMa(splatBuf!, sweepFrames, {
      initialX: trueX + 0.009,
      initialY: trueY - 0.008,
      zM: 0,
      initialYawRad: trueYaw + Math.PI,
      widthM: res.meshData.sizeM[0],
      depthM: res.meshData.sizeM[1],
      heightM: res.meshData.sizeM[2],
      maxShiftM: 0.025,
      maxYawDeltaRad: Math.PI,
      iterations: 16,
    });

    const posErrM = Math.hypot(refined.xM - trueX, refined.yM - trueY);
    const yawErr = Math.abs(Math.atan2(Math.sin(refined.yawRad - trueYaw), Math.cos(refined.yawRad - trueYaw)));
    expect(posErrM).toBeLessThan(0.005);
    expect(yawErr).toBeLessThan(0.18);
    expect(refined.photometricScore).toBeGreaterThan(0.6);

    // 4. Verify exposure-shift invariance (0.6x dim room) + 180 deg flip recovery under tight DINOv2 prior
    const darkSweepFrames = sweepFrames.map((sf) => {
      const darkRgba = new Uint8ClampedArray(sf.rgba.length);
      for (let i = 0; i < darkRgba.length; i += 4) {
        darkRgba[i] = Math.round(sf.rgba[i] * 0.6);
        darkRgba[i + 1] = Math.round(sf.rgba[i + 1] * 0.6);
        darkRgba[i + 2] = Math.round(sf.rgba[i + 2] * 0.6);
        darkRgba[i + 3] = 255;
      }
      return { ...sf, rgba: darkRgba };
    });
    const flipped = refineSplatPoseIComMa(splatBuf!, darkSweepFrames, {
      initialX: trueX - 0.011,
      initialY: trueY + 0.01,
      zM: 0,
      initialYawRad: trueYaw + Math.PI + 0.14,
      widthM: res.meshData.sizeM[0],
      depthM: res.meshData.sizeM[1],
      heightM: res.meshData.sizeM[2],
      maxShiftM: 0.028,
      maxYawDeltaRad: 0.55,
      checkFlip180: true,
      iterations: 16,
    });
    const flipPosErrM = Math.hypot(flipped.xM - trueX, flipped.yM - trueY);
    const flipYawErr = Math.abs(Math.atan2(Math.sin(flipped.yawRad - trueYaw), Math.cos(flipped.yawRad - trueYaw)));
    expect(flipPosErrM).toBeLessThan(0.005);
    expect(flipYawErr).toBeLessThan(0.2);
  });

  it('classifies GLB blobs (2DGS Splat vs Triangle Mesh), summarizes retained scan archives & isolates scanning zone', async () => {
    const splatBuf = encodeGaussianSplatGlb({
      count: 1,
      centers: new Float32Array([0, 0, 0.01]),
      scales: new Float32Array([0.005, 0.005, 0.002]),
      rotations: new Float32Array([0, 0, 0, 1]),
      opacities: new Float32Array([0.9]),
      colorsLinear: new Float32Array([0.8, 0.2, 0.1]),
      sizeM: [0.01, 0.01, 0.01],
    });
    expect(inspectGlbKind(splatBuf)).toBe('gaussian-splat');

    const triBuf = encodeScanToGlbBinary({
      positions: new Float32Array([0, 0, 0, 0.01, 0, 0, 0, 0.01, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      colors: new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1]),
      indices: new Uint32Array([0, 1, 2]),
      vertexCount: 3,
      triangleCount: 1,
      sizeM: [0.01, 0.01, 0.001],
      occupiedVoxels: 1,
    });
    expect(inspectGlbKind(triBuf)).toBe('mesh');
    expect(formatStorageBytes(1536)).toBe('1.5 KB');
    expect(formatStorageBytes(2 * 1024 * 1024)).toBe('2.00 MB');

    const archive: RetainedScanArchive = {
      archiveId: 'rawscan-test-1',
      kind: 'mini',
      name: 'Retained Mini',
      baseId: 'round-32',
      baseRotationDeg: 0,
      usingCoaster: true,
      volume: { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.044, heightM: 0.092 },
      tagSpecs: getScanCoasterTags('mini'),
      views: [
        {
          azimuthDeg: 0,
          elevationDeg: 35,
          width: 540,
          height: 960,
          jpegDataUrl: 'data:image/jpeg;base64,AA==',
          intrinsics: estimateCameraIntrinsics(540, 960, 60),
          pose: makeLookAtPose([0.2, 0, 0.2], [0, 0, 0]),
        },
      ],
      capturedAtMs: 1700000000000,
      byteSize: 2048,
      reconstructionMode: 'gaussian-splat',
    };
    const summary = summarizeScanArchive(archive);
    expect(summary.archiveId).toBe('rawscan-test-1');
    expect(summary.viewCount).toBe(1);
    expect(summary.resolutionLabel).toBe('540x960');
    expect(summary.byteSize).toBe(2048);

    // Ensure scanning zone isolation hides placed units, terrain, and board guides when scan volume is active
    const { readFileSync } = await import('node:fs');
    const { resolve } = await import('node:path');
    const arSceneSrc = readFileSync(resolve(process.cwd(), 'src/render/arScene.ts'), 'utf8');
    expect(arSceneSrc).toContain('this.unitsGroup.visible = showTable');
    expect(arSceneSrc).toContain('this.terrainGroup.visible = showTable');
    expect(arSceneSrc).toContain('this.guideGroup.visible = showTable');
  });

  it('recovers visual hull from binary masks when neural alphaMask is empty and exposes Rebuild + Site Data tab hooks', async () => {
    const W = 120;
    const H = 120;
    const K = estimateCameraIntrinsics(W, H, 54);
    const volume: ScanVolume = {
      centerXM: 0,
      centerYM: 0,
      baseZM: 0,
      radiusM: 0.044,
      heightM: 0.08,
    };

    const sphereMaskViews: OrbitScanView[] = [];
    const masks: Uint8Array[] = [];
    for (let vi = 0; vi < 6; vi++) {
      const az = (vi * Math.PI) / 3;
      const dist = 0.22;
      const eye: [number, number, number] = [Math.cos(az) * dist, Math.sin(az) * dist, 0.12];
      const pose = makeLookAtPose(eye, [0, 0, 0.025]);
      const mask = new Uint8Array(W * H);
      const proj = projectBoardPoint(pose, K, [0, 0, 0.025]);
      for (let py = 0; py < H; py++) {
        for (let px = 0; px < W; px++) {
          if (Math.hypot(px - proj.u, py - proj.v) <= 16) {
            mask[py * W + px] = 1;
          }
        }
      }
      // Simulate neural portrait matting returning all zeros on a dark/metallic miniature
      const alphaMask = new Float32Array(W * H);
      sphereMaskViews.push({
        azimuthDeg: vi * 60,
        elevationDeg: 28,
        width: W,
        height: H,
        rgba: new Uint8ClampedArray(W * H * 4),
        mask,
        alphaMask,
        intrinsics: K,
        pose,
      });
      masks.push(mask);
    }

    const projectors = buildFastViewProjectors(sphereMaskViews);
    const nx = 24;
    const ny = 24;
    const nz = 24;
    const grid = {
      nx,
      ny,
      nz,
      px: nx + 2,
      py: ny + 2,
      pz: nz + 2,
      dx: (volume.radiusM * 2) / nx,
      dy: (volume.radiusM * 2) / ny,
      dz: volume.heightM / nz,
      xStart: -volume.radiusM,
      yStart: -volume.radiusM,
      zStart: volume.baseZM,
    };
    const hull = computeVisualHullField(sphereMaskViews, projectors, masks, volume, grid, 0.78);
    expect(hull.occupiedVoxels).toBeGreaterThanOrEqual(14);

    // Ensure Site Data button switches tab panel with '.active' and failed scans include a Rebuild button + archiveId
    const { readFileSync } = await import('node:fs');
    const { resolve } = await import('node:path');
    const mainSrc = readFileSync(resolve(process.cwd(), 'src/main.ts'), 'utf8');
    expect(mainSrc).not.toContain("'tab-panel-active'");
    expect(mainSrc).toContain("p.classList.toggle('active', p.id === 'tab-compute')");
    expect(mainSrc).toContain("rebuildBtn.textContent = 'Rebuild'");
    expect(mainSrc).toContain('handleScanFailureNotice');
  });

  it('pauses WebGPU rendering on background transitions, skips fallback matte pollution, and uses O(1) splat AABB picking', async () => {
    const { readFileSync } = await import('node:fs');
    const { resolve } = await import('node:path');

    const arSceneSrc = readFileSync(resolve(process.cwd(), 'src/render/arScene.ts'), 'utf8');
    const modelViewerSrc = readFileSync(resolve(process.cwd(), 'src/render/modelViewer.ts'), 'utf8');
    const mainSrc = readFileSync(resolve(process.cwd(), 'src/main.ts'), 'utf8');

    // Zero-drain background pause + on-demand orbit rendering + budgeted splat sorting
    expect(arSceneSrc).toContain('visibilitychange');
    expect(arSceneSrc).toContain('pagehide');
    expect(arSceneSrc).toContain('setPaused(paused: boolean)');
    expect(arSceneSrc).toContain('this.controls.update()');
    expect(arSceneSrc).toContain('splat.autoSort = false');
    expect(arSceneSrc).toContain('dir.shadow.autoUpdate = false');

    expect(modelViewerSrc).toContain('visibilitychange');
    expect(modelViewerSrc).toContain('setPaused(paused: boolean)');
    expect(modelViewerSrc).toContain('cancelAnimationFrame(this.rafId)');

    expect(mainSrc).toContain('this.renderer.setPaused(true)');
    expect(mainSrc).toContain('this.modelViewer.setPaused(true)');
    expect(mainSrc).toContain('this.renderer.setPaused(false)');
    expect(mainSrc).toContain('this.modelViewer.setPaused(false)');

    // Neural matting fallback must not clobber multi-view plane-parallax masking
    const W = 96;
    const H = 96;
    const K = estimateCameraIntrinsics(W, H, 54);
    const vol: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.04, heightM: 0.07 };
    const fallbackRes = await precomputeNeuralMattesForViews(
      [
        {
          azimuthDeg: 0,
          elevationDeg: 35,
          width: W,
          height: H,
          rgba: new Uint8ClampedArray(W * H * 4).fill(180),
          intrinsics: K,
          pose: makeLookAtPose([0.2, 0, 0.16], [0, 0, 0.02]),
        },
      ],
      vol,
      { useNeural: true },
    );
    expect(fallbackRes.backend).toBe('fallback');
    expect(fallbackRes.views[0].alphaMask).toBeUndefined();

    // O(1) AABB raycast override on GaussianSplat nodes
    const splatBuf = encodeGaussianSplatGlb({
      count: 4,
      centers: new Float32Array([-0.01, -0.01, 0.01, 0.01, -0.01, 0.01, 0.01, 0.01, 0.03, -0.01, 0.01, 0.03]),
      scales: new Float32Array([0.004, 0.004, 0.002, 0.004, 0.004, 0.002, 0.004, 0.004, 0.002, 0.004, 0.004, 0.002]),
      rotations: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
      opacities: new Float32Array([0.95, 0.95, 0.95, 0.95]),
      colorsLinear: new Float32Array([0.8, 0.3, 0.1, 0.8, 0.3, 0.1, 0.8, 0.3, 0.1, 0.8, 0.3, 0.1]),
      sizeM: [0.02, 0.02, 0.03],
    });
    const parsed = await parseGlbToBoardObject(splatBuf);
    let splatNode: THREE.Object3D | null = null;
    parsed.object.traverse((n) => {
      if (isGaussianSplatNode(n)) {
        installFastSplatBoundsAndRaycast(n);
        splatNode = n;
      }
    });
    expect(splatNode).not.toBeNull();
    splatNode!.updateMatrixWorld(true);
    expect((splatNode as unknown as { boundingBox: THREE.Box3 | null }).boundingBox).not.toBeNull();
    expect(splatNode!.frustumCulled).toBe(true);

    const hitRc = new THREE.Raycaster(new THREE.Vector3(0, -0.25, 0.02), new THREE.Vector3(0, 1, 0));
    expect(hitRc.intersectObject(splatNode!, false).length).toBe(1);
    const missRc = new THREE.Raycaster(new THREE.Vector3(0.4, -0.25, 0.02), new THREE.Vector3(0, 1, 0));
    expect(missRc.intersectObject(splatNode!, false).length).toBe(0);
  });

  it('runs VisionWorkerClient off-main-thread pipeline with pose accuracy, coaster auto-switch, and returnRgba gating', async () => {
    const { readFileSync } = await import('node:fs');
    const { resolve } = await import('node:path');

    // Guardrail: Vision Worker must stay completely decoupled from Three.js and neural/orbit scanner bundles.
    const workerSrc = readFileSync(resolve(process.cwd(), 'src/vision/visionWorker.ts'), 'utf8');
    const pipelineSrc = readFileSync(resolve(process.cwd(), 'src/vision/visionPipeline.ts'), 'utf8');
    const mainSrc = readFileSync(resolve(process.cwd(), 'src/main.ts'), 'utf8');
    expect(workerSrc).not.toContain('three');
    expect(pipelineSrc).not.toContain('three');
    expect(pipelineSrc).not.toContain('orbitScanner');
    expect(mainSrc).toContain('new VisionWorkerClient()');
    expect(mainSrc).toContain('{ deferSync: true }');

    const renderSyntheticTagFrame = (
      tagSpecs: ReturnType<typeof getBoardTrackingTags>,
      pose: BoardCameraPose,
      K: ReturnType<typeof estimateCameraIntrinsics>,
    ): Uint8ClampedArray => {
      const rgba = new Uint8ClampedArray(K.width * K.height * 4);
      // Warm matte tabletop background
      for (let i = 0; i < K.width * K.height; i++) {
        rgba[i * 4] = 175;
        rgba[i * 4 + 1] = 178;
        rgba[i * 4 + 2] = 182;
        rgba[i * 4 + 3] = 255;
      }
      const rendered = new Map<number, ReturnType<typeof renderTag36h11ToRgba>>();
      for (const spec of tagSpecs) rendered.set(spec.id, renderTag36h11ToRgba(spec.id, 8));

      for (let py = 0; py < K.height; py++) {
        for (let px = 0; px < K.width; px++) {
          const hit = unprojectPixelToPlaneZ(pose, K, px + 0.5, py + 0.5, 0);
          if (!hit) continue;
          for (const spec of tagSpecs) {
            const halfOuter = spec.blackSizeM * 0.625; // includes 1-cell white quiet border around 8x8 black tag
            const dx = hit[0] - spec.xM;
            const dy = hit[1] - spec.yM;
            const c = Math.cos(-spec.yawRad);
            const sYaw = Math.sin(-spec.yawRad);
            const lx = c * dx - sYaw * dy;
            const ly = sYaw * dx + c * dy;
            if (Math.abs(lx) > halfOuter || Math.abs(ly) > halfOuter) continue;
            const tex = rendered.get(spec.id)!;
            // Board corners: TL=(-h,+h), TR=(+h,+h), BR=(+h,-h), BL=(-h,-h) -> u in [0,1] left-to-right, v in [0,1] top-to-bottom.
            const u = (lx + halfOuter) / (2 * halfOuter);
            const v = (halfOuter - ly) / (2 * halfOuter);
            const tx = Math.min(tex.width - 1, Math.max(0, Math.floor(u * tex.width)));
            const ty = Math.min(tex.height - 1, Math.max(0, Math.floor(v * tex.height)));
            const s = (ty * tex.width + tx) * 4;
            const d = (py * K.width + px) * 4;
            rgba[d] = tex.data[s];
            rgba[d + 1] = tex.data[s + 1];
            rgba[d + 2] = tex.data[s + 2];
            rgba[d + 3] = 255;
            break;
          }
        }
      }
      return rgba;
    };

    const preset = getBoardPreset('banner-24x48');
    const boardTags = getBoardTrackingTags(preset);
    const W = 400;
    const H = 300;
    const fovDeg = 58;
    const K = estimateCameraIntrinsics(W, H, fovDeg);
    const anchor = boardTags[0];
    const gtEye: [number, number, number] = [anchor.xM + 0.04, anchor.yM - 0.28, 0.34];
    const gtPose = makeLookAtPose(gtEye, [anchor.xM, anchor.yM, 0]);
    const boardRgba = renderSyntheticTagFrame([anchor], gtPose, K);

    const client = new VisionWorkerClient({ disableWorker: true });
    client.setBoardPreset(preset);

    const res1 = await client.processRgbaFrame(boardRgba, {
      width: W,
      height: H,
      nowMs: 1000,
      boardPresetId: preset.id,
      verticalFovDeg: fovDeg,
      lensK1: 0,
      lensK2: 0,
      filterPriorPose: null,
      scanning: false,
      scanKind: 'mini',
      usingCoaster: false,
      coasterVariant: 'mini',
      returnRgba: false,
    });
    expect(res1).not.toBeNull();
    expect(res1!.rgba).toBeUndefined();
    expect(res1!.output.didAutoReset).toBe(false);
    expect(res1!.output.tags.some((t) => t.id === anchor.id)).toBe(true);
    expect(res1!.output.instantPose).not.toBeNull();
    const solvedEye = getCameraCenterInBoard(res1!.output.instantPose!);
    const posErrM = Math.hypot(solvedEye[0] - gtEye[0], solvedEye[1] - gtEye[1], solvedEye[2] - gtEye[2]);
    expect(posErrM).toBeLessThan(0.012);

    // Pause > 450 ms and switch to scanning on a 360-degree Scan Coaster (#30..#33) with returnRgba=true
    const coasterTags = getScanCoasterTags('mini');
    const coasterGtEye: [number, number, number] = [0.02, -0.22, 0.24];
    const coasterGtPose = makeLookAtPose(coasterGtEye, [0, 0, 0]);
    const coasterRgba = renderSyntheticTagFrame(coasterTags, coasterGtPose, K);

    const res2 = await client.processRgbaFrame(coasterRgba, {
      width: W,
      height: H,
      nowMs: 2000,
      boardPresetId: preset.id,
      verticalFovDeg: fovDeg,
      lensK1: 0,
      lensK2: 0,
      filterPriorPose: null,
      scanning: true,
      scanKind: 'mini',
      usingCoaster: false,
      coasterVariant: 'mini',
      coasterTagSets: {
        standard: coasterTags,
        fullSheet: getScanCoasterTags('full-sheet'),
      },
      returnRgba: true,
    });
    expect(res2).not.toBeNull();
    expect(res2!.rgba).toBe(coasterRgba);
    expect(res2!.output.didAutoReset).toBe(true);
    expect(res2!.output.coasterSwitched).toBe(true);
    expect(res2!.output.usingCoaster).toBe(true);
    expect(res2!.output.coasterVariant).toBe('mini');
    expect(res2!.output.instantPose).not.toBeNull();
    const coasterSolvedEye = getCameraCenterInBoard(res2!.output.instantPose!);
    const coasterErrM = Math.hypot(
      coasterSolvedEye[0] - coasterGtEye[0],
      coasterSolvedEye[1] - coasterGtEye[1],
      coasterSolvedEye[2] - coasterGtEye[2],
    );
    expect(coasterErrM).toBeLessThan(0.012);
    client.dispose();
  });

  it('incrementally reconciles scene units and terrain in-place while preserving unchanged GaussianSplat GPU resources', () => {
    const unitsGroup = new THREE.Group();
    unitsGroup.name = 'units';
    const unitEntries = new Map<string, ScenePieceEntry>();

    const makeUnit = (overrides: Partial<PlacedUnit>): PlacedUnit => ({
      id: 'u1',
      siteId: 'site-a',
      assetId: 'asset-1',
      label: 'Marine 1',
      baseId: 'round-32mm',
      baseRotationDeg: 0,
      heightM: 0.04,
      colorHex: '#3b82f6',
      silhouette: 'marine',
      xM: 0.1,
      yM: -0.05,
      zM: 0,
      yawRad: 0.2,
      confidence: 1,
      updatedAt: 1,
      ...overrides,
    });

    const u1 = makeUnit({ id: 'u1', xM: 0.1, yM: -0.05, yawRad: 0.2 });
    const u2 = makeUnit({ id: 'u2', xM: -0.15, yM: 0.08, yawRad: -0.4 });

    let wrapperGeoDisposed = 0;
    let wrapperMatDisposed = 0;
    let sharedSplatGeoDisposed = 0;
    let ownedGhostSplatGeoDisposed = 0;
    let createdHooks = 0;

    const attachMockSplat = (grp: THREE.Group, ownsSplatGeo: boolean) => {
      const mockSplat = new THREE.Object3D() as unknown as THREE.Object3D & {
        isGaussianSplat: boolean;
        geometry: { dispose: () => void };
        material: { dispose: () => void };
        splatGeometry: { dispose: () => void };
      };
      mockSplat.isGaussianSplat = true;
      mockSplat.geometry = { dispose: () => { wrapperGeoDisposed++; } };
      mockSplat.material = { dispose: () => { wrapperMatDisposed++; } };
      mockSplat.splatGeometry = {
        dispose: () => {
          if (ownsSplatGeo) ownedGhostSplatGeoDisposed++;
          else sharedSplatGeoDisposed++;
        },
      };
      if (ownsSplatGeo) mockSplat.userData.__ownsSplatGeometry = true;
      grp.add(mockSplat);
      return grp;
    };

    const syncUnits = (
      units: PlacedUnit[],
      opts: { engagement?: boolean; glbVersions?: Record<string, number>; ghostIds?: Set<string> } = {},
    ) =>
      reconcileScenePieces(
        unitsGroup,
        unitEntries,
        units.map((u) => {
          const glbVer = u.glbHash ? (opts.glbVersions?.[u.glbHash] ?? 0) : 0;
          return {
            key: `${u.siteId}:${u.id}`,
            visualKey: computeUnitVisualKey(u, 'solid', Boolean(opts.engagement), false, glbVer),
            xM: u.xM,
            yM: u.yM,
            zM: u.zM,
            yawRad: u.yawRad,
            create: () =>
              attachMockSplat(
                createUnitObject(u, 'solid', Boolean(opts.engagement), false, null),
                Boolean(opts.ghostIds?.has(u.id)),
              ),
          };
        }),
        () => {
          createdHooks++;
        },
      );

    // 1. Initial sync creates both units
    const s1 = syncUnits([u1, u2], { ghostIds: new Set(['u2']) });
    expect(s1).toEqual({ created: 2, updatedInPlace: 0, unchanged: 0, removed: 0 });
    expect(createdHooks).toBe(2);
    expect(unitsGroup.children.length).toBe(2);
    const u1ObjBefore = unitEntries.get('site-a:u1')!.object;
    const u2ObjBefore = unitEntries.get('site-a:u2')!.object;

    // 2. Moving u1 updates its transform in-place with zero rebuilds or disposals
    const u1Moved = makeUnit({ id: 'u1', xM: 0.28, yM: 0.14, zM: 0.05, yawRad: 1.1 });
    const s2 = syncUnits([u1Moved, u2]);
    expect(s2).toEqual({ created: 0, updatedInPlace: 1, unchanged: 1, removed: 0 });
    expect(createdHooks).toBe(2);
    expect(unitEntries.get('site-a:u1')!.object).toBe(u1ObjBefore);
    expect(unitEntries.get('site-a:u2')!.object).toBe(u2ObjBefore);
    expect(u1ObjBefore.position.x).toBeCloseTo(0.28, 6);
    expect(u1ObjBefore.position.y).toBeCloseTo(0.14, 6);
    expect(u1ObjBefore.position.z).toBeCloseTo(0.05, 6);
    expect(u1ObjBefore.rotation.z).toBeCloseTo(1.1, 6);
    expect(wrapperGeoDisposed).toBe(0);

    // 3. Visual change on u1 (e.g. base rotation / GLB hydrated) replaces ONLY u1; u2 stays untouched
    const u1RotatedBase = makeUnit({ ...u1Moved, baseRotationDeg: 45, glbHash: 'hash-abc' });
    const s3 = syncUnits([u1RotatedBase, u2], { glbVersions: { 'hash-abc': 1 } });
    expect(s3).toEqual({ created: 1, updatedInPlace: 0, unchanged: 1, removed: 1 });
    expect(createdHooks).toBe(3);
    expect(unitEntries.get('site-a:u1')!.object).not.toBe(u1ObjBefore);
    expect(unitEntries.get('site-a:u2')!.object).toBe(u2ObjBefore);
    expect(wrapperGeoDisposed).toBe(1);
    expect(wrapperMatDisposed).toBe(1);
    expect(sharedSplatGeoDisposed).toBe(0); // Shared glbCache splatGeometry must NOT be disposed

    // 4. Removing u2 (which owned its ghost splatGeometry) disposes wrapper + owned splatGeometry only
    const s4 = syncUnits([u1RotatedBase], { glbVersions: { 'hash-abc': 1 } });
    expect(s4).toEqual({ created: 0, updatedInPlace: 0, unchanged: 1, removed: 1 });
    expect(unitsGroup.children.length).toBe(1);
    expect(ownedGhostSplatGeoDisposed).toBe(1);
    expect(sharedSplatGeoDisposed).toBe(0);

    // 5. Terrain visual key distinguishes transform-only moves from GLB/mode/size changes
    const tGroup = new THREE.Group();
    const tEntries = new Map<string, ScenePieceEntry>();
    const tPiece: TerrainPiece = {
      id: 't1',
      siteId: 'site-a',
      name: 'Ruin',
      kind: 'ruin-2story',
      widthM: 0.16,
      depthM: 0.12,
      heightM: 0.14,
      xM: 0,
      yM: 0,
      zM: 0,
      yawRad: 0,
      supportPlanes: [],
    };
    const kBefore = computeTerrainVisualKey(tPiece, '#3b82f6', 'solid', 0);
    const kMoved = computeTerrainVisualKey({ ...tPiece, xM: 0.25, yawRad: 0.9 }, '#3b82f6', 'solid', 0);
    const kGhost = computeTerrainVisualKey(tPiece, '#3b82f6', 'ghost', 0);
    expect(kMoved).toBe(kBefore);
    expect(kGhost).not.toBe(kBefore);
    const ts1 = reconcileScenePieces(tGroup, tEntries, [
      {
        key: 'site-a:t1',
        visualKey: kBefore,
        xM: tPiece.xM,
        yM: tPiece.yM,
        zM: tPiece.zM,
        yawRad: tPiece.yawRad,
        create: () => createTerrainObject(tPiece, '#3b82f6', 'solid', null),
      },
    ]);
    expect(ts1).toEqual({ created: 1, updatedInPlace: 0, unchanged: 0, removed: 0 });
    const tObj = tEntries.get('site-a:t1')!.object;
    const ts2 = reconcileScenePieces(tGroup, tEntries, [
      {
        key: 'site-a:t1',
        visualKey: kMoved,
        xM: 0.25,
        yM: -0.1,
        zM: 0,
        yawRad: 0.9,
        create: () => createTerrainObject(tPiece, '#3b82f6', 'solid', null),
      },
    ]);
    expect(ts2).toEqual({ created: 0, updatedInPlace: 1, unchanged: 0, removed: 0 });
    expect(tEntries.get('site-a:t1')!.object).toBe(tObj);
    expect(tObj.position.x).toBeCloseTo(0.25, 6);
  });

  it('prevents shredded single-view neural alphaMasks from collapsing 3DGS scans, supports AbortSignal, and tracks archive rebuild timestamps', async () => {
    const coasterTags = getScanCoasterTags('mini');
    const volume: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.044, heightM: 0.09 };
    const W = 128;
    const H = 128;
    const K = estimateCameraIntrinsics(W, H, 58);

    // Build a 12-view synthetic turntable scan of an orange miniature standing on white coaster paper,
    // then attach shredded ~0.8% foreground neural alphaMasks (simulating portrait matting failing on a coaster).
    const views: OrbitScanView[] = [];
    for (let i = 0; i < 12; i++) {
      const az = (i * Math.PI * 2) / 12;
      const elev = (i % 2 === 0 ? 32 : 48) * (Math.PI / 180);
      const r = 0.22;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elev) * r,
        Math.sin(az) * Math.cos(elev) * r,
        0.02 + Math.sin(elev) * r,
      ];
      const pose = makeLookAtPose(eye, [0, 0, 0.025]);
      const rgba = new Uint8ClampedArray(W * H * 4);
      const alphaMask = new Float32Array(W * H);

      for (let py = 0; py < H; py++) {
        for (let px = 0; px < W; px++) {
          const idx = py * W + px;
          const p4 = idx * 4;
          const floorPt = unprojectPixelToPlaneZ(pose, K, px + 0.5, py + 0.5, 0);
          const onPaper = floorPt !== null && Math.hypot(floorPt[0], floorPt[1]) < 0.095;
          rgba[p4] = onPaper ? 205 : 62;
          rgba[p4 + 1] = onPaper ? 203 : 54;
          rgba[p4 + 2] = onPaper ? 200 : 48;
          rgba[p4 + 3] = 255;

          // Project a solid 30mm-diameter x 55mm-tall orange cylinder onto the coaster center
          const camC = getCameraCenterInBoard(pose);
          if (floorPt) {
            const dx = floorPt[0] - camC[0];
            const dy = floorPt[1] - camC[1];
            const dz = floorPt[2] - camC[2];
            for (let s = 1; s <= 36; s++) {
              const tRay = 0.35 + (s / 36) * 0.72;
              const wx = camC[0] + dx * tRay;
              const wy = camC[1] + dy * tRay;
              const wz = camC[2] + dz * tRay;
              if (wz >= 0 && wz <= 0.055 && Math.hypot(wx, wy) <= 0.015) {
                rgba[p4] = 195;
                rgba[p4 + 1] = 82;
                rgba[p4 + 2] = 32;
                break;
              }
            }
          }
        }
      }

      // Attach a shredded neural alphaMask covering only a tiny 5x5 px patch near the middle of the chest
      const chest = projectBoardPoint(pose, K, [0, 0, 0.032]);
      const cu = Math.round(chest.u);
      const cv = Math.round(chest.v);
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const x = cu + dx;
          const y = cv + dy;
          if (x >= 0 && x < W && y >= 0 && y < H) {
            alphaMask[y * W + x] = 1.0;
          }
        }
      }

      views.push({
        azimuthDeg: (az * 180) / Math.PI,
        elevationDeg: (elev * 180) / Math.PI,
        width: W,
        height: H,
        rgba,
        alphaMask,
        intrinsics: K,
        pose,
      });
    }

    const res = await runOrbitScanReconstruction(views, volume, 'mini', 'shredded-alpha-regression', {
      outputFormat: 'gaussian-splat',
      tagSpecs: coasterTags,
      adaptiveResolution: false,
      gridXY: 36,
      gridZ: 44,
      maxSplats: 3000,
      optimizeEpochs: 4,
    });
    expect(res.reconstructionMode).toBe('gaussian-splat');
    expect(res.splatData).toBeDefined();
    expect(res.splatData!.count).toBeGreaterThan(250);
    expect(res.meshData.sizeM[2]).toBeGreaterThan(0.042);

    // AbortSignal short-circuits both neural precompute helpers immediately without touching views
    const ac = new AbortController();
    ac.abort();
    const abortedMatte = await precomputeNeuralMattesForViews(views.slice(0, 1), volume, {
      tagSpecs: coasterTags,
      useNeural: true,
      signal: ac.signal,
    });
    expect(abortedMatte.backend).toBe('unloaded');
    const abortedDepth = await precomputeDepthMapsForViews(views.slice(0, 1), volume, {
      tagSpecs: coasterTags,
      signal: ac.signal,
    });
    expect(abortedDepth.backend).toBe('unloaded');

    // Retained scan archive summaries preserve rebuild timestamps & splat counts
    const archive: RetainedScanArchive = {
      archiveId: 'rawscan-upgrade-ts',
      kind: 'mini',
      name: 'Kastelan Robot',
      baseId: 'none',
      baseRotationDeg: 0,
      usingCoaster: true,
      volume,
      tagSpecs: coasterTags,
      views: [
        {
          azimuthDeg: 0,
          elevationDeg: 32,
          width: 540,
          height: 960,
          jpegDataUrl: 'data:image/jpeg;base64,/9j/4AAQ',
          intrinsics: K,
          pose: views[0].pose,
        },
      ],
      capturedAtMs: 1700000000000,
      lastBuiltAtMs: 1700003600000,
      lastBuiltSplatCount: 18420,
      byteSize: 4096,
      reconstructionMode: 'gaussian-splat',
    };
    const summary = summarizeScanArchive(archive);
    expect(summary.capturedAtMs).toBe(1700000000000);
    expect(summary.lastBuiltAtMs).toBe(1700003600000);
    expect(summary.lastBuiltSplatCount).toBe(18420);
  });

  it('recovers 360-deg oval splat yaw after post-sweep XY preAlign, guards zeroed alphaMask, divides predR by aPred, and sizes 8-corner DINOv2 crops', async () => {
    const { readFileSync } = await import('node:fs');
    const { resolve } = await import('node:path');
    const mainSrc = readFileSync(resolve(process.cwd(), 'src/main.ts'), 'utf8');
    expect(mainSrc).not.toContain('instanceMatting');
    expect(mainSrc).not.toContain('matteInstance');

    // 1. extractMaskedMiniCropBuffers: 8 corners + placed unit footprint + zeroed alphaMask protection
    const W = 240;
    const H = 180;
    const K = estimateCameraIntrinsics(W, H, 54);
    const cropPose = makeLookAtPose([0.24, -0.22, 0.14], [0, 0, 0.03]);
    const rgbaCrop = new Uint8ClampedArray(W * H * 4);
    const maskCrop = new Uint8Array(W * H);
    const zeroAlpha = new Float32Array(W * H); // Simulate failed matting returning 0 everywhere
    for (let i = 0; i < W * H; i++) {
      rgbaCrop[i * 4] = 240;
      rgbaCrop[i * 4 + 1] = 240;
      rgbaCrop[i * 4 + 2] = 240;
      rgbaCrop[i * 4 + 3] = 255;
    }
    // Paint an elongated 60 mm oval mini (x in [-0.03, 0.03], z in [0, 0.06]) in vivid orange
    for (let z = 0; z <= 0.06; z += 0.004) {
      for (let x = -0.03; x <= 0.03; x += 0.004) {
        const p = projectBoardPoint(cropPose, K, [x, 0, z]);
        const px = Math.round(p.u);
        const py = Math.round(p.v);
        if (px >= 1 && px < W - 1 && py >= 1 && py < H - 1) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const idx = (py + dy) * W + (px + dx);
              maskCrop[idx] = 1;
              rgbaCrop[idx * 4] = 235;
              rgbaCrop[idx * 4 + 1] = 95;
              rgbaCrop[idx * 4 + 2] = 28;
            }
          }
        }
      }
    }
    const det = {
      xM: 0,
      yM: 0,
      zM: 0,
      estimatedDiameterM: 0.025, // underestimated narrow width
      estimatedHeightM: 0.038,
      occupancyScore: 0.95,
      supportPlaneId: 'floor-0',
    };
    const narrowCrops = extractMaskedMiniCropBuffers(
      [{ width: W, height: H, mask: maskCrop, rgba: rgbaCrop, alphaMask: zeroAlpha, intrinsics: K, pose: cropPose }],
      det,
      4,
    );
    const wideCrops = extractMaskedMiniCropBuffers(
      [{ width: W, height: H, mask: maskCrop, rgba: rgbaCrop, alphaMask: zeroAlpha, intrinsics: K, pose: cropPose }],
      det,
      4,
      { footprintWidthM: 0.06, footprintDepthM: 0.035, heightM: 0.06 },
    );
    expect(narrowCrops.length).toBe(1);
    expect(wideCrops.length).toBe(1);
    expect(wideCrops[0].cropRect.width).toBeGreaterThan(narrowCrops[0].cropRect.width + 6);
    expect(wideCrops[0].cropRect.height).toBeGreaterThan(narrowCrops[0].cropRect.height + 6);
    // Verify the tip corner (-0.03, +0.03, 0.06) falls inside wideCrops' cropRect!
    const topExtreme = projectBoardPoint(cropPose, K, [-0.03 * 0.65, 0.03 * 0.65, 0.06]);
    expect(topExtreme.u).toBeGreaterThanOrEqual(wideCrops[0].cropRect.x0);
    expect(topExtreme.v).toBeGreaterThanOrEqual(wideCrops[0].cropRect.y0);
    // Zeroed alphaMask must NOT erase orange pixels to #111418 or zero out patchFgMask
    let sawBrightOrange = false;
    let maxPatchFg = 0;
    for (let i = 0; i < wideCrops[0].rgba.length; i += 4) {
      if (wideCrops[0].rgba[i] > 180 && wideCrops[0].rgba[i + 2] < 60) {
        sawBrightOrange = true;
        break;
      }
    }
    for (let i = 0; i < wideCrops[0].patchFgMask.length; i++) {
      if (wideCrops[0].patchFgMask[i] > maxPatchFg) maxPatchFg = wideCrops[0].patchFgMask[i];
    }
    expect(sawBrightOrange).toBe(true);
    expect(maxPatchFg).toBeGreaterThan(0.5);

    // 2. Asymmetric elongated oval (60x35 mm) semi-translucent 2DGS splat recovering 125-deg wrong yaw + XY shift
    //    even with aPressed opacity ~0.55 and zeroed alphaMask (no tgtAlpha 0.5 cap, predR/aPred unpremultiplied).
    const pts: Array<{ x: number; y: number; z: number; r: number; g: number; b: number; a: number }> = [];
    for (let iz = 0; iz < 6; iz++) {
      const z = 0.005 + iz * 0.008;
      for (let ix = -4; ix <= 4; ix++) {
        const lx = ix * 0.0065; // -26 mm .. +26 mm along X
        for (let iy = -2; iy <= 2; iy++) {
          const ly = iy * 0.0065; // -13 mm .. +13 mm along Y
          // Asymmetric L-fender / rider silhouette on +X/-Y side
          if (ix > 2 && Math.abs(iy) > 1 && z > 0.025) continue;
          if (ix < -2 && z > 0.038) continue;
          const isFrontNose = lx > 0.01;
          const isBackCloak = lx < -0.01;
          pts.push({
            x: lx,
            y: ly,
            z,
            r: isFrontNose ? 0.92 : isBackCloak ? 0.35 : 0.78,
            g: isFrontNose ? 0.38 : isBackCloak ? 0.12 : 0.78,
            b: isFrontNose ? 0.10 : isBackCloak ? 0.55 : 0.80,
            a: 0.45, // sparse/translucent splat opacity to exercise predRGB / aPred normalization
          });
        }
      }
    }
    const splatBuf = {
      count: pts.length,
      centers: new Float32Array(pts.flatMap((p) => [p.x, p.y, p.z])),
      covariances: new Float32Array(pts.flatMap(() => [2.2e-5, 0, 0, 2.2e-5, 0, 2.2e-5])),
      colorsRgba: new Uint8ClampedArray(
        pts.flatMap((p) => [Math.round(p.r * 255), Math.round(p.g * 255), Math.round(p.b * 255), Math.round(p.a * 255)]),
      ),
    };

    const sW = 144;
    const sH = 144;
    const sK = estimateCameraIntrinsics(sW, sH, 46);
    const trueX = 0.05;
    const trueY = -0.03;
    const trueYaw = 0.78;
    const splatFrames: BinaryMaskFrame[] = [15, 95, 185, 275].map((deg) => {
      const a = (deg * Math.PI) / 180;
      const pose = makeLookAtPose(
        [trueX + Math.cos(a) * 0.24, trueY + Math.sin(a) * 0.24, 0.17],
        [trueX, trueY, 0.024],
      );
      const rendered = rasterizeGaussianSplatBuffers(splatBuf, {
        width: sW,
        height: sH,
        pose,
        intrinsics: sK,
        objectPose: { xM: trueX, yM: trueY, zM: 0, yawRad: trueYaw },
        backgroundRgba: [24, 28, 34, 255],
        outputSrgb: true,
      });
      const mask = new Uint8Array(sW * sH);
      for (let i = 0; i < mask.length; i++) {
        mask[i] = rendered.alphaMask[i] > 0.28 ? 1 : 0;
      }
      return {
        width: sW,
        height: sH,
        rgba: rendered.rgba,
        mask,
        // Intentionally zeroed alphaMask everywhere on a valid mask: must NOT drag tgtAlpha down to 0.5
        alphaMask: new Float32Array(sW * sH),
        intrinsics: sK,
        pose,
      };
    });

    // Test refineSplatPoseIComMa with 125-deg wrong initialYaw + 13 mm XY offset
    const wrongYaw = trueYaw - 2.18;
    const directRes = refineSplatPoseIComMa(splatBuf, splatFrames, {
      initialX: trueX + 0.010,
      initialY: trueY - 0.008,
      zM: 0,
      initialYawRad: wrongYaw,
      widthM: 0.06,
      depthM: 0.035,
      heightM: 0.055,
      maxShiftM: 0.028,
      maxYawDeltaRad: Math.PI,
      iterations: 16,
    });
    expect(Math.hypot(directRes.xM - trueX, directRes.yM - trueY)).toBeLessThan(0.006);
    expect(
      Math.abs(Math.atan2(Math.sin(directRes.yawRad - trueYaw), Math.cos(directRes.yawRad - trueYaw))),
    ).toBeLessThan(0.22);
    expect(directRes.photometricScore).toBeGreaterThan(0.65);

    // 3. Even when DINOv2 matched THIS splat unit (`unitHadVisualMatch = true`) with a 105-deg wrong yaw
    //    (outside the old 0.55 rad clamp AND not a 180-deg flip!), refineLocalizedUnitPose still runs the full
    //    12-angle 360-deg coarse sweep and recovers trueYaw cleanly.
    const unitToRefine: PlacedUnit = {
      id: 'cavalry-1',
      siteId: 's1',
      assetId: 'cavalry-asset',
      label: 'Scanned Cavalry',
      xM: trueX - 0.009,
      yM: trueY + 0.008,
      zM: 0,
      yawRad: trueYaw + 1.85,
      baseId: 'oval-60x35',
      heightM: 0.055,
      footprintWidthM: 0.06,
      footprintDepthM: 0.035,
      colorHex: '#ef4444',
      silhouette: 'custom-glb',
      glbHash: 'cav-hash',
      confidence: 0.9,
    };
    const splatMap = new Map([['cav-hash', splatBuf]]);
    refineLocalizedUnitPose(unitToRefine, splatFrames, true, { splatBuffersByKey: splatMap });
    expect(Math.hypot(unitToRefine.xM - trueX, unitToRefine.yM - trueY)).toBeLessThan(0.006);
    expect(
      Math.abs(Math.atan2(Math.sin(unitToRefine.yawRad - trueYaw), Math.cos(unitToRefine.yawRad - trueYaw))),
    ).toBeLessThan(0.22);

    // 4. Per-unit visualMatchedIndices: having templates on unitA must NOT mark unitB as visually matched.
    const tokVec = new Array<number>(384).fill(1 / Math.sqrt(384));
    const marineAsset: FoundPoseAssetMeta = {
      id: 'marine-asset',
      name: 'Marine',
      faction: 'Astartes',
      baseId: 'round-32',
      heightM: 0.038,
      colorHex: '#3b82f6',
      silhouette: 'marine',
      templates: [{ elevationDeg: 35, yawRad: 0, embedding: tokVec }],
    };
    const cavAsset: FoundPoseAssetMeta = {
      id: 'cav-asset',
      name: 'Cavalry',
      faction: 'Custom',
      baseId: 'oval-60x35',
      heightM: 0.06,
      colorHex: '#ef4444',
      silhouette: 'custom-glb',
    };
    const resPerUnit = relocatePlacedUnitsCore(
      [
        {
          id: 'u-marine',
          siteId: 's1',
          assetId: marineAsset.id,
          label: 'Marine',
          xM: 0.1,
          yM: 0.1,
          zM: 0,
          yawRad: 0,
          baseId: 'round-32',
          heightM: 0.038,
          colorHex: '#3b82f6',
          silhouette: 'marine',
          confidence: 1,
        },
        {
          id: 'u-cav',
          siteId: 's1',
          assetId: cavAsset.id,
          label: 'Cavalry',
          xM: -0.1,
          yM: -0.1,
          zM: 0,
          yawRad: 0,
          baseId: 'oval-60x35',
          heightM: 0.06,
          colorHex: '#ef4444',
          silhouette: 'custom-glb',
          confidence: 1,
        },
      ],
      [
        { xM: 0.1, yM: 0.1, zM: 0, estimatedDiameterM: 0.032, estimatedHeightM: 0.038, occupancyScore: 0.9, supportPlaneId: 'floor-0' },
        { xM: -0.1, yM: -0.1, zM: 0, estimatedDiameterM: 0.048, estimatedHeightM: 0.06, occupancyScore: 0.9, supportPlaneId: 'floor-0' },
      ],
      new Map([
        [marineAsset.id, marineAsset],
        [cavAsset.id, cavAsset],
      ]),
      {
        matcher: new DinoV2Matcher(),
        detObs: [
          [{ cameraAzimuthRad: 0, cameraElevationDeg: 35, embedding: tokVec }],
          [{ cameraAzimuthRad: 0, cameraElevationDeg: 35, embedding: tokVec }],
        ],
      },
    );
    expect(resPerUnit.visualMatchedIndices.has(0)).toBe(true);
    expect(resPerUnit.visualMatchedIndices.has(1)).toBe(false);
  });

  it('records full replayable localization sessions (frames, masks, before/after units, .glb splats, coarse yaw trace) in DebugSessionRecorder for offline debugging', async () => {
    // Build a binary KHR_gaussian_splatting .glb and place it at a moved/rotated ground-truth pose.
    const pts: Array<{ x: number; y: number; z: number; r: number; g: number; b: number }> = [];
    for (let iz = 0; iz < 5; iz++) {
      const z = 0.005 + iz * 0.009;
      for (let ix = -3; ix <= 3; ix++) {
        const lx = ix * 0.007;
        for (let iy = -2; iy <= 2; iy++) {
          const ly = iy * 0.0065;
          if (ix > 1 && iy > 0 && z > 0.025) continue;
          pts.push({
            x: lx,
            y: ly,
            z,
            r: lx > 0.005 ? 0.9 : 0.25,
            g: lx > 0.005 ? 0.35 : 0.15,
            b: lx > 0.005 ? 0.1 : 0.72,
          });
        }
      }
    }
    const glbBuf = encodeGaussianSplatGlb({
      count: pts.length,
      centers: new Float32Array(pts.flatMap((p) => [p.x, p.y, p.z])),
      scales: new Float32Array(pts.flatMap(() => [0.005, 0.005, 0.005])),
      rotations: new Float32Array(pts.flatMap(() => [0, 0, 0, 1])),
      opacities: new Float32Array(pts.length).fill(0.92),
      colorsLinear: new Float32Array(pts.flatMap((p) => [p.r, p.g, p.b])),
      sizeM: [0.048, 0.032, 0.048],
    });
    const parsedGlb = await parseGlbToBoardObject(glbBuf);
    const splatBuf = extractGaussianSplatBuffersFromObject(parsedGlb.object)!;
    expect(splatBuf.count).toBeGreaterThan(20);

    const W = 128;
    const H = 128;
    const K = estimateCameraIntrinsics(W, H, 52);
    const preset = getBoardPreset('banner-24x36');
    const trueX = 0.06;
    const trueY = -0.02;
    const trueYaw = 1.25;

    // Encode raw RGBA frames into synthetic JSON data URLs decoded cleanly in Node via a Map decoder.
    const rawFrameMap = new Map<string, Uint8ClampedArray>();
    const baselineFrames = [0, 120, 240].map((deg, idx) => {
      const a = (deg * Math.PI) / 180;
      const pose = makeLookAtPose([Math.cos(a) * 0.28, Math.sin(a) * 0.28, 0.22], [trueX, trueY, 0]);
      const bg = new Uint8ClampedArray(W * H * 4);
      for (let i = 0; i < bg.length; i += 4) {
        bg[i] = 232;
        bg[i + 1] = 232;
        bg[i + 2] = 230;
        bg[i + 3] = 255;
      }
      const key = `data:image/raw;base64,base-${idx}`;
      rawFrameMap.set(key, bg);
      return { frameIndex: idx, width: W, height: H, intrinsics: K, pose, jpegDataUrl: key };
    });
    const sweepFrames = [20, 110, 200, 290].map((deg, idx) => {
      const a = (deg * Math.PI) / 180;
      const pose = makeLookAtPose(
        [trueX + Math.cos(a) * 0.24, trueY + Math.sin(a) * 0.24, 0.19],
        [trueX, trueY, 0.02],
      );
      const rendered = rasterizeGaussianSplatBuffers(splatBuf, {
        width: W,
        height: H,
        pose,
        intrinsics: K,
        objectPose: { xM: trueX, yM: trueY, zM: 0, yawRad: trueYaw },
        backgroundRgba: [232, 232, 230, 255],
        outputSrgb: true,
      });
      const key = `data:image/raw;base64,sweep-${idx}`;
      rawFrameMap.set(key, rendered.rgba);
      return { frameIndex: idx, width: W, height: H, intrinsics: K, pose, jpegDataUrl: key };
    });

    const glbHash = 'hash-offline-cav';
    const asset: FoundPoseAssetMeta = {
      id: 'asset-cav-1',
      name: 'Offline Cavalry',
      faction: 'Custom Scan',
      baseId: 'oval-60x35',
      heightM: 0.048,
      footprintWidthM: 0.048,
      footprintDepthM: 0.032,
      colorHex: '#ef4444',
      silhouette: 'custom-glb',
      glbHash,
    };
    const placedBefore: PlacedUnit = {
      id: 'u-cav-1',
      siteId: 's1',
      assetId: asset.id,
      label: asset.name,
      xM: trueX + 0.015,
      yM: trueY - 0.012,
      zM: 0,
      yawRad: trueYaw - 2.3, // 132 deg wrong!
      baseId: asset.baseId,
      heightM: asset.heightM,
      footprintWidthM: asset.footprintWidthM,
      footprintDepthM: asset.footprintDepthM,
      colorHex: asset.colorHex,
      silhouette: 'custom-glb',
      glbHash,
      confidence: 0.9,
    };

    const decodeRaw = async (url: string) => rawFrameMap.get(url)!;
    const req = {
      jobId: 'job-offline-debug',
      siteId: 's1',
      boardPresetId: preset.id,
      supportPlanes: [],
      baselineFrames,
      sweepFrames,
      candidateAssets: [asset],
      existingUnits: [placedBefore],
      selectedUnitIds: [placedBefore.id],
      useDinov2: false,
      collectDebugTrace: true,
    };

    const liveRes = await executeLocalizationJob(req, new DinoV2Matcher(), 'local-cpu', undefined, {
      splatBuffersByKey: new Map([[glbHash, splatBuf], [asset.id, splatBuf]]),
      collectDebugTrace: true,
      decodeDataUrl: decodeRaw,
    });
    expect(liveRes.debugTrace).toBeDefined();
    expect(liveRes.debugTrace!.frames.length).toBe(4);
    expect(liveRes.debugTrace!.unitTraces.length).toBe(1);
    expect(liveRes.debugTrace!.unitTraces[0].splatRefinement?.trace?.coarseCandidates.length).toBe(12);

    const recorder = new DebugSessionRecorder();
    recorder.setEnabled(true);
    recorder.recordLocalization({
      jobId: req.jobId,
      siteId: req.siteId,
      boardPresetId: req.boardPresetId,
      useDinov2: req.useDinov2,
      computeBackend: liveRes.computeBackend,
      elapsedMs: liveRes.elapsedMs,
      supportPlanes: req.supportPlanes,
      terrainPieces: [],
      baselineFrames: req.baselineFrames,
      sweepFrames: req.sweepFrames,
      existingUnits: [placedBefore],
      selectedUnitIds: [placedBefore.id],
      candidateAssets: [asset],
      resultUnits: liveRes.units,
      diagnostics: liveRes.diagnostics,
      debugTrace: liveRes.debugTrace,
      glbBlobsByHash: { [glbHash]: glbBuf },
    });

    const exported = recorder.exportJson({
      userAgent: 'Vitest',
      viewportW: 390,
      viewportH: 844,
      devicePixelRatio: 3,
      viewMode: 'ar',
      boardPresetId: preset.id,
      verticalFovDeg: 52,
      webGpuSupported: true,
      cameraVideoW: 128,
      cameraVideoH: 128,
      assetCount: 1,
      terrainCount: 0,
      unitCount: 1,
    });
    expect(exported.localizationCount).toBe(1);

    // Offline JSON round-trip: rehydrate GLB splats + replay executeLocalizationJob strictly from exported JSON!
    const bundle = JSON.parse(exported.json) as DebugExportBundle;
    expect(bundle.localizations?.length).toBe(1);
    const savedLoc = bundle.localizations![0];
    expect(savedLoc.debugTrace!.frames[0].maskRle.fgPixels).toBeGreaterThan(20);
    expect(decodeBinaryMaskRle(savedLoc.debugTrace!.frames[0].maskRle).length).toBe(W * H);

    const glbB64 = bundle.assetsGlbBase64![glbHash];
    expect(glbB64).toBeDefined();
    const rehydratedBytes = Uint8Array.from(atob(glbB64), (c) => c.charCodeAt(0));
    const rehydratedGlb = await parseGlbToBoardObject(rehydratedBytes.buffer);
    const rehydratedSplat = extractGaussianSplatBuffersFromObject(rehydratedGlb.object)!;

    const replayRes = await executeLocalizationJob(
      {
        jobId: `${savedLoc.jobId}-replay`,
        siteId: savedLoc.siteId,
        boardPresetId: savedLoc.boardPresetId,
        supportPlanes: savedLoc.supportPlanes,
        terrainPieces: savedLoc.terrainPieces,
        baselineFrames: savedLoc.baselineFrames,
        sweepFrames: savedLoc.sweepFrames,
        candidateAssets: savedLoc.candidateAssets,
        existingUnits: savedLoc.existingUnits,
        selectedUnitIds: savedLoc.selectedUnitIds,
        useDinov2: savedLoc.useDinov2,
        collectDebugTrace: true,
      },
      new DinoV2Matcher(),
      'local-cpu',
      undefined,
      {
        splatBuffersByKey: new Map([[glbHash, rehydratedSplat], [asset.id, rehydratedSplat]]),
        collectDebugTrace: true,
        decodeDataUrl: decodeRaw,
      },
    );
    expect(replayRes.units.length).toBe(1);
    expect(Math.hypot(replayRes.units[0].xM - trueX, replayRes.units[0].yM - trueY)).toBeLessThan(0.008);
    expect(
      Math.abs(Math.atan2(Math.sin(replayRes.units[0].yawRad - trueYaw), Math.cos(replayRes.units[0].yawRad - trueYaw))),
    ).toBeLessThan(0.22);
  });

  it('prevents hand-orbit off-coaster room clutter clouds in 3DGS scans, guards k2=-0.5 radial foldback, caps portrait sweep dims, and fast-paths single-unit 3DGS localization', async () => {
    // 1. Runaway k2 = -0.5 radial foldback guard & intrinsics sanitizer
    const portraitK: DistortedCameraIntrinsics = {
      ...estimateCameraIntrinsics(360, 640, 62),
      k1: 0.148,
      k2: -0.5,
    };
    const pose0 = makeLookAtPose([0.05, -0.35, 0.25], [0.05, 0.0, 0.02]);
    // Far off-board point (-0.355, -0.331, 0) must stay OUTSIDE the 360x640 image, never fold back inside.
    const projOff = projectBoardPoint(pose0, portraitK, [-0.355, -0.331, 0]);
    const insideFrame = projOff.u >= 0 && projOff.u < 360 && projOff.v >= 0 && projOff.v < 640;
    expect(insideFrame).toBe(false);

    const sanitizedBad = sanitizeCameraIntrinsicsDistortion(portraitK);
    expect(sanitizedBad.k2).toBe(0);
    expect(Math.abs(sanitizedBad.k1 ?? 0)).toBeLessThanOrEqual(0.22);

    // Valid monotonic distortion passes through untouched
    const validK: DistortedCameraIntrinsics = {
      ...estimateCameraIntrinsics(640, 480, 65),
      k1: -0.18,
      k2: 0.05,
    };
    const sanitizedGood = sanitizeCameraIntrinsicsDistortion(validK);
    expect(sanitizedGood.k1).toBe(-0.18);
    expect(sanitizedGood.k2).toBe(0.05);

    // 2. Portrait phone sweep target caps the longest dimension (height), not just width
    const detPortraitK = estimateCameraIntrinsics(360, 640, 62);
    const scaledPortrait = computeScaledSweepTarget(1080, 1920, 360, 640, detPortraitK, 720);
    expect(scaledPortrait.height).toBe(720);
    expect(scaledPortrait.width).toBe(405);
    expect(scaledPortrait.intrinsics.fx).toBeCloseTo(detPortraitK.fx * (405 / 360), 4);

    // 3. Hand-orbit 3DGS scan with varying room clutter (cyan box, wood desk, dark wall) behind each view:
    //    must NOT grow a floating cloud above the 45 mm miniature!
    const coasterTags = getScanCoasterTags('mini');
    const volume: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.044, heightM: 0.11 };
    const W = 128;
    const H = 128;
    const K = estimateCameraIntrinsics(W, H, 58);
    const roomBgs: [number, number, number][] = [
      [158, 134, 108], // beige wood desk
      [30, 185, 195],  // bright cyan box
      [52, 58, 64],    // dark cubicle wall
      [145, 72, 68],   // reddish notebook
    ];
    const handOrbitViews: OrbitScanView[] = [];
    for (let i = 0; i < 12; i++) {
      const az = (i * Math.PI * 2) / 12;
      const elev = (i % 2 === 0 ? 28 : 42) * (Math.PI / 180);
      const r = 0.21;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elev) * r,
        Math.sin(az) * Math.cos(elev) * r,
        0.02 + Math.sin(elev) * r,
      ];
      const pose = makeLookAtPose(eye, [0, 0, 0.03]);
      const rgba = new Uint8ClampedArray(W * H * 4);
      const bgCol = roomBgs[i % roomBgs.length];
      const camC = getCameraCenterInBoard(pose);

      for (let py = 0; py < H; py++) {
        for (let px = 0; px < W; px++) {
          const p4 = (py * W + px) * 4;
          const floorPt = unprojectPixelToPlaneZ(pose, K, px + 0.5, py + 0.5, 0);
          const onPaper = floorPt !== null && Math.hypot(floorPt[0], floorPt[1]) < 0.088;
          rgba[p4] = onPaper ? 208 : bgCol[0];
          rgba[p4 + 1] = onPaper ? 206 : bgCol[1];
          rgba[p4 + 2] = onPaper ? 204 : bgCol[2];
          rgba[p4 + 3] = 255;

          if (floorPt) {
            const dx = floorPt[0] - camC[0];
            const dy = floorPt[1] - camC[1];
            const dz = floorPt[2] - camC[2];
            for (let s = 1; s <= 36; s++) {
              const tRay = 0.35 + (s / 36) * 0.72;
              const wx = camC[0] + dx * tRay;
              const wy = camC[1] + dy * tRay;
              const wz = camC[2] + dz * tRay;
              // Solid 26 mm diameter x 45 mm tall silver/charcoal figurine
              if (wz >= 0 && wz <= 0.045 && Math.hypot(wx, wy) <= 0.013) {
                rgba[p4] = 88;
                rgba[p4 + 1] = 92;
                rgba[p4 + 2] = 98;
                break;
              }
            }
          }
        }
      }
      handOrbitViews.push({
        azimuthDeg: (az * 180) / Math.PI,
        elevationDeg: (elev * 180) / Math.PI,
        width: W,
        height: H,
        rgba,
        intrinsics: K,
        pose,
      });
    }

    const scanRes = await runOrbitScanReconstruction(handOrbitViews, volume, 'mini', 'hand-orbit-no-cloud', {
      outputFormat: 'gaussian-splat',
      tagSpecs: coasterTags,
      adaptiveResolution: false,
      gridXY: 36,
      gridZ: 48,
      maxSplats: 3000,
      optimizeEpochs: 6,
    });
    expect(scanRes.splatData).toBeDefined();
    expect(scanRes.splatData!.count).toBeGreaterThan(150);
    // True height is 45 mm — must stay compact (< 62 mm) with zero floating cloud above the head!
    expect(scanRes.meshData.sizeM[2]).toBeGreaterThan(0.036);
    expect(scanRes.meshData.sizeM[2]).toBeLessThan(0.062);

    // 4. Single-unit 3DGS fast-path skips DINOv2 loading even when useDinov2=true & templates exist
    const parsedSplat = await parseGlbToBoardObject(scanRes.glbBuffer);
    const splatBuf = extractGaussianSplatBuffersFromObject(parsedSplat.object)!;
    const rawMap = new Map<string, Uint8ClampedArray>();
    const locPreset = getBoardPreset('letter-8.5x11');
    const locK: DistortedCameraIntrinsics = { ...estimateCameraIntrinsics(128, 128, 52), k1: 0.148, k2: -0.5 };
    const trueX = 0.04;
    const trueY = -0.01;
    const baseFrames = [0, 120, 240].map((deg, idx) => {
      const a = (deg * Math.PI) / 180;
      const pose = makeLookAtPose([Math.cos(a) * 0.28, Math.sin(a) * 0.28, 0.22], [trueX, trueY, 0]);
      const bg = new Uint8ClampedArray(128 * 128 * 4);
      for (let i = 0; i < bg.length; i += 4) { bg[i] = 228; bg[i + 1] = 228; bg[i + 2] = 226; bg[i + 3] = 255; }
      const url = `data:image/raw;base64,fast-base-${idx}`;
      rawMap.set(url, bg);
      return { frameIndex: idx, width: 128, height: 128, intrinsics: locK, pose, jpegDataUrl: url };
    });
    const sweepFrames = [20, 140, 260].map((deg, idx) => {
      const a = (deg * Math.PI) / 180;
      const pose = makeLookAtPose([trueX + Math.cos(a) * 0.25, trueY + Math.sin(a) * 0.25, 0.2], [trueX, trueY, 0.02]);
      const cleanK = sanitizeCameraIntrinsicsDistortion(locK);
      const rend = rasterizeGaussianSplatBuffers(splatBuf, {
        width: 128, height: 128, pose, intrinsics: cleanK,
        objectPose: { xM: trueX, yM: trueY, zM: 0, yawRad: 0.4 },
        backgroundRgba: [228, 228, 226, 255],
        outputSrgb: true,
      });
      const url = `data:image/raw;base64,fast-sweep-${idx}`;
      rawMap.set(url, rend.rgba);
      return { frameIndex: idx, width: 128, height: 128, intrinsics: locK, pose, jpegDataUrl: url };
    });
    const fakeTok = new Array<number>(384).fill(1 / Math.sqrt(384));
    const singleAsset: FoundPoseAssetMeta = {
      id: 'asset-silver-1',
      name: 'Silver Mini',
      faction: 'Custom',
      baseId: 'round-32',
      heightM: 0.045,
      footprintWidthM: 0.032,
      footprintDepthM: 0.032,
      colorHex: '#94a3b8',
      silhouette: 'custom-glb',
      glbHash: 'hash-silver-1',
      templates: [{ elevationDeg: 35, yawRad: 0, embedding: fakeTok }],
    };
    const singleUnit: PlacedUnit = {
      id: 'u-silver-1',
      siteId: 's1',
      assetId: singleAsset.id,
      label: singleAsset.name,
      xM: -0.04,
      yM: 0.04,
      zM: 0,
      yawRad: 0,
      baseId: singleAsset.baseId,
      heightM: singleAsset.heightM,
      footprintWidthM: singleAsset.footprintWidthM,
      footprintDepthM: singleAsset.footprintDepthM,
      colorHex: singleAsset.colorHex,
      silhouette: 'custom-glb',
      glbHash: singleAsset.glbHash,
      confidence: 0.8,
    };
    const locRes = await executeLocalizationJob(
      {
        jobId: 'job-single-splat-fast',
        siteId: 's1',
        boardPresetId: locPreset.id,
        supportPlanes: [],
        baselineFrames: baseFrames,
        sweepFrames,
        candidateAssets: [singleAsset],
        existingUnits: [singleUnit],
        selectedUnitIds: [singleUnit.id],
        useDinov2: true,
      },
      new DinoV2Matcher(),
      'local-cpu',
      undefined,
      {
        splatBuffersByKey: new Map([[singleAsset.glbHash!, splatBuf]]),
        decodeDataUrl: async (url) => rawMap.get(url)!,
      },
    );
    expect(locRes.diagnostics.dinov2Used).toBe(false);
    expect(locRes.diagnostics.matchedUnits).toBe(1);
    expect(Math.hypot(locRes.units[0].xM - trueX, locRes.units[0].yM - trueY)).toBeLessThan(0.012);
  });

  it('validates SOTA Gauss-Newton/LM + Sobel edges, WebGPU compute packing, XFeat 2D-3D SE(2) PnP, SlimSAM prompted fallback, curated AprilTag shots, 3-photo reticle locate, and mask-free Fine-Tune', async () => {
    // 1. Exact 3x3 & 2x2 Levenberg-Marquardt linear solver
    const step3 = solveLmStep3x3([4, 0, 0, 5, 0, 10], [-8, 10, -20], 0, true);
    expect(step3).not.toBeNull();
    expect(step3![0]).toBeCloseTo(2, 4);
    expect(step3![1]).toBeCloseTo(-2, 4);
    expect(step3![2]).toBeCloseTo(2, 4);
    const step2 = solveLmStep3x3([4, 0, 0, 5, 0, 10], [-8, 10, -20], 0, false);
    expect(step2![2]).toBe(0);

    // 2. Build an asymmetric painted 3DGS model for LM Jacobian, WebGPU packing, 3-photo reticle locate, and Fine-Tune
    const pts: Array<{ x: number; y: number; z: number; r: number; g: number; b: number }> = [];
    for (let iz = 0; iz < 5; iz++) {
      const z = 0.005 + iz * 0.009;
      for (let ix = -3; ix <= 3; ix++) {
        for (let iy = -2; iy <= 2; iy++) {
          if (ix > 1 && iy > 0 && z > 0.025) continue;
          const lx = ix * 0.0065;
          const ly = iy * 0.0065;
          pts.push({
            x: lx,
            y: ly,
            z,
            r: lx > 0.004 ? 0.92 : lx < -0.004 ? 0.22 : 0.72,
            g: lx > 0.004 ? 0.34 : lx < -0.004 ? 0.65 : 0.72,
            b: lx > 0.004 ? 0.12 : lx < -0.004 ? 0.85 : 0.75,
          });
        }
      }
    }
    const splatBuf = {
      count: pts.length,
      centers: new Float32Array(pts.flatMap((p) => [p.x, p.y, p.z])),
      covariances: new Float32Array(pts.flatMap(() => [2.2e-5, 0, 0, 2.2e-5, 0, 2.2e-5])),
      colorsRgba: new Uint8ClampedArray(
        pts.flatMap((p) => [Math.round(p.r * 255), Math.round(p.g * 255), Math.round(p.b * 255), 235]),
      ),
    };

    const W = 144;
    const H = 144;
    const K = estimateCameraIntrinsics(W, H, 46);
    const trueX = 0.05;
    const trueY = -0.02;
    const trueYaw = 0.65;

    const rawMap = new Map<string, Uint8ClampedArray>();
    const threeShots = [15, 110, 225].map((deg, idx) => {
      const a = (deg * Math.PI) / 180;
      const pose = makeLookAtPose(
        [trueX + Math.cos(a) * 0.24, trueY + Math.sin(a) * 0.24, 0.17],
        [trueX, trueY, 0.022],
      );
      pose.visibleTagIds = [10, 11];
      pose.reprojErrorPx = 0.6;
      const rend = rasterizeGaussianSplatBuffers(splatBuf, {
        width: W,
        height: H,
        pose,
        intrinsics: K,
        objectPose: { xM: trueX, yM: trueY, zM: 0, yawRad: trueYaw },
        backgroundRgba: [28, 32, 38, 255],
        outputSrgb: true,
      });
      const url = `data:image/raw;base64,sota-shot-${idx}`;
      rawMap.set(url, rend.rgba);
      return { frameIndex: idx, width: W, height: H, intrinsics: K, pose, jpegDataUrl: url, rgba: rend.rgba };
    });

    // 3. Verify forward-mode Gauss-Newton analytical gradient direction matches numerical finite differences!
    const maskFreeFrames = threeShots.map((s) => ({
      width: W,
      height: H,
      rgba: s.rgba,
      mask: new Uint8Array(W * H),
      intrinsics: K,
      pose: s.pose,
    }));
    const specs = selectRoiFrameSpecs(maskFreeFrames, {
      initialX: trueX + 0.008,
      initialY: trueY - 0.006,
      zM: 0,
      initialYawRad: trueYaw + 0.18,
      widthM: 0.05,
      depthM: 0.035,
      heightM: 0.048,
      mode: 'finetune',
      maskFree: true,
    }, 0.025);
    const prep = buildPreparedRoiFrames(specs, 64);
    const scratch = allocPoseEvalScratch(splatBuf.count, 64 * 64);
    const px0 = trueX + 0.007;
    const py0 = trueY - 0.006;
    const pw0 = trueYaw + 0.15;
    const ev0 = evaluatePoseGaussNewton(splatBuf, prep, scratch, px0, py0, 0, pw0, true, false, true, true);
    const epsX = 0.0005;
    const fdX =
      (evaluatePoseGaussNewton(splatBuf, prep, scratch, px0 + epsX, py0, 0, pw0, false, false, true, true).loss -
        evaluatePoseGaussNewton(splatBuf, prep, scratch, px0 - epsX, py0, 0, pw0, false, false, true, true).loss) /
      (2 * epsX);
    expect(Math.sign(ev0.g[0])).toBe(Math.sign(fdX));
    expect(ev0.H[0]).toBeGreaterThan(0);
    expect(ev0.H[3]).toBeGreaterThan(0);
    expect(ev0.H[5]).toBeGreaterThan(0);

    // 4. WebGPU compute buffer packing, 160-byte uniform alignment, WGSL entry points, and async fallback
    const packed = packSplatsForWebGpu(splatBuf);
    expect(packed.count).toBe(splatBuf.count);
    expect(packed.centersAndAlpha.length).toBe(splatBuf.count * 4);
    const uniforms = buildWebGpuPoseUniforms(prep[0], splatBuf.count, px0, py0, 0, pw0, [1, 1, 1], true, true, true, 1 / 3);
    expect(uniforms.byteLength).toBe(160);
    expect(PROJECT_SPLATS_WGSL).toContain('@compute @workgroup_size(64)');
    expect(RASTER_GN_WGSL).toContain('@compute @workgroup_size(8, 8)');
    const asyncRes = await refineSplatPoseAsync(splatBuf, maskFreeFrames, {
      initialX: trueX + 0.01,
      initialY: trueY - 0.008,
      zM: 0,
      initialYawRad: trueYaw + 0.22,
      widthM: 0.05,
      depthM: 0.035,
      heightM: 0.048,
      mode: 'finetune',
      maskFree: true,
    });
    expect(Math.hypot(asyncRes.xM - trueX, asyncRes.yM - trueY)).toBeLessThan(0.005);
    expect(Math.abs(Math.atan2(Math.sin(asyncRes.yawRad - trueYaw), Math.cos(asyncRes.yawRad - trueYaw)))).toBeLessThan(0.15);

    // 5. Curated AprilTag-locked viewpoint gating & 3-ray reticle triangulation
    const sharpScore = computeFrameSharpnessScore(threeShots[0].rgba, W, H);
    const flatRgba = new Uint8ClampedArray(W * H * 4).fill(120);
    expect(sharpScore).toBeGreaterThan(computeFrameSharpnessScore(flatRgba, W, H) + 5);

    const noTagPose: BoardCameraPose = { ...threeShots[0].pose, visibleTagIds: [] };
    expect(
      evaluateCuratedViewpointCandidate('single-locate', [], noTagPose, 50, null, 1000).reason,
    ).toBe('no-tag');
    expect(
      evaluateCuratedViewpointCandidate('single-locate', [], threeShots[0].pose, 50, null, 1000).accepted,
    ).toBe(true);
    expect(
      evaluateCuratedViewpointCandidate('single-locate', [threeShots[0].pose], threeShots[0].pose, 50, { centerXM: trueX, centerYM: trueY, centerZM: 0 }, 1000).reason,
    ).toBe('too-close-angle');
    expect(
      evaluateCuratedViewpointCandidate('single-locate', [threeShots[0].pose], threeShots[1].pose, 50, { centerXM: trueX, centerYM: trueY, centerZM: 0 }, 1000).accepted,
    ).toBe(true);

    const tri = triangulateReticleTargetOnPlane(threeShots, 0.022);
    expect(tri).not.toBeNull();
    expect(Math.hypot(tri!.xM - trueX, tri!.yM - trueY)).toBeLessThan(0.004);

    // 6. Single-Model 3-Photo Reticle Locate (ZERO baseline!) + Post-Placement Fine-Tune via executeLocalizationJob
    const asset: FoundPoseAssetMeta = {
      id: 'sota-asset-1',
      name: 'SOTA Mini',
      faction: 'Custom',
      baseId: 'oval-60x35',
      heightM: 0.048,
      footprintWidthM: 0.048,
      footprintDepthM: 0.032,
      colorHex: '#ef4444',
      silhouette: 'custom-glb',
      glbHash: 'hash-sota-1',
    };
    const placedMoved: PlacedUnit = {
      id: 'u-sota-1',
      siteId: 's1',
      assetId: asset.id,
      label: asset.name,
      xM: -0.15,
      yM: 0.12,
      zM: 0,
      yawRad: trueYaw - 2.1,
      baseId: asset.baseId,
      heightM: asset.heightM,
      footprintWidthM: asset.footprintWidthM,
      footprintDepthM: asset.footprintDepthM,
      colorHex: asset.colorHex,
      silhouette: 'custom-glb',
      glbHash: asset.glbHash,
      confidence: 0.8,
    };

    const locate3Res = await executeLocalizationJob(
      {
        jobId: 'job-sota-3shot-nobase',
        siteId: 's1',
        boardPresetId: 'letter-8.5x11',
        supportPlanes: [],
        baselineFrames: [],
        sweepFrames: threeShots.map(({ rgba: _r, ...rest }) => rest),
        candidateAssets: [asset],
        existingUnits: [placedMoved],
        selectedUnitIds: [placedMoved.id],
        useDinov2: false,
      },
      new DinoV2Matcher(),
      'local-cpu',
      undefined,
      {
        splatBuffersByKey: new Map([[asset.glbHash!, splatBuf]]),
        localizationMode: 'single-reticle',
        reticleSeedM: { xM: tri!.xM + 0.008, yM: tri!.yM - 0.006, zM: 0 },
        decodeDataUrl: async (url) => rawMap.get(url)!,
      },
    );
    expect(locate3Res.diagnostics.matchedUnits).toBe(1);
    expect(Math.hypot(locate3Res.units[0].xM - trueX, locate3Res.units[0].yM - trueY)).toBeLessThan(0.008);
    expect(
      Math.abs(Math.atan2(Math.sin(locate3Res.units[0].yawRad - trueYaw), Math.cos(locate3Res.units[0].yawRad - trueYaw))),
    ).toBeLessThan(0.2);

    const slightlyOffUnit: PlacedUnit = {
      ...placedMoved,
      xM: trueX + 0.011,
      yM: trueY - 0.009,
      yawRad: trueYaw + 0.24,
    };
    const fineRes = await executeLocalizationJob(
      {
        jobId: 'job-sota-finetune',
        siteId: 's1',
        boardPresetId: 'letter-8.5x11',
        supportPlanes: [],
        baselineFrames: [],
        sweepFrames: threeShots.map(({ rgba: _r, ...rest }) => rest),
        candidateAssets: [asset],
        existingUnits: [slightlyOffUnit],
        selectedUnitIds: [slightlyOffUnit.id],
        useDinov2: false,
      },
      new DinoV2Matcher(),
      'local-cpu',
      undefined,
      {
        splatBuffersByKey: new Map([[asset.glbHash!, splatBuf]]),
        localizationMode: 'finetune',
        decodeDataUrl: async (url) => rawMap.get(url)!,
      },
    );
    expect(fineRes.diagnostics.matchedUnits).toBe(1);
    expect(Math.hypot(fineRes.units[0].xM - trueX, fineRes.units[0].yM - trueY)).toBeLessThan(0.005);
    expect(
      Math.abs(Math.atan2(Math.sin(fineRes.units[0].yawRad - trueYaw), Math.cos(fineRes.units[0].yawRad - trueYaw))),
    ).toBeLessThan(0.15);

    // 7. XFeat tensor decoder, spatial-distinct Lowe matcher, and 2-point planar SE(2) RANSAC PnP with 40% outliers
    const cells = 60 * 80;
    const descMap = new Float32Array(64 * cells);
    const kpLogits = new Float32Array(65 * cells).fill(-4);
    const relMap = new Float32Array(cells).fill(0.01);
    const testCell = 10 * 80 + 15;
    relMap[testCell] = 0.92;
    kpLogits[27 * cells + testCell] = 6.0; // sub-pixel (3, 3) inside cell (15, 10) -> (123.5, 83.5)
    for (let d = 0; d < 64; d++) descMap[d * cells + testCell] = d === 0 ? 3 : 0;
    const decodedKps = decodeXFeatOutputTensors(descMap, kpLogits, relMap, 10);
    expect(decodedKps.length).toBe(1);
    expect(decodedKps[0].u).toBeCloseTo(123.5, 3);
    expect(decodedKps[0].v).toBeCloseTo(83.5, 3);
    expect(decodedKps[0].xfeatDesc![0]).toBeCloseTo(1.0, 4);

    // Adjacent canonical views of the SAME 3D point must NOT cancel each other in matchKeypointsTo3dBank!
    const dVecA = new Float32Array(64); dVecA[0] = 1;
    const dVecB = new Float32Array(64); dVecB[1] = 1;
    const multiViewBank = [
      { u: 80, v: 80, score: 0.9, xfeatDesc: dVecA, lx: 0.01, ly: 0.0, lz: 0.02, canonicalViewAzRad: 0 },
      { u: 82, v: 80, score: 0.9, xfeatDesc: dVecA, lx: 0.011, ly: 0.001, lz: 0.02, canonicalViewAzRad: 0.5 },
      { u: 40, v: 40, score: 0.9, xfeatDesc: dVecB, lx: -0.02, ly: 0.01, lz: 0.03, canonicalViewAzRad: 1.0 },
    ];
    const matched = matchKeypointsTo3dBank([{ u: 50, v: 50, score: 0.9, xfeatDesc: dVecA }], threeShots[0].pose, K, multiViewBank, 0.7);
    expect(matched.length).toBe(1);

    // Planar SE(2) RANSAC PnP with 8 exact 2D-3D correspondences + 5 gross outliers
    const cosT = Math.cos(trueYaw);
    const sinT = Math.sin(trueYaw);
    const localPts: Array<[number, number, number]> = [
      [-0.02, -0.012, 0.01], [0.02, -0.012, 0.01], [-0.018, 0.012, 0.025], [0.018, 0.012, 0.025],
      [0.0, -0.015, 0.038], [0.0, 0.015, 0.038], [-0.012, 0.0, 0.044], [0.015, 0.006, 0.018],
    ];
    const corrs = localPts.map(([lx, ly, lz], idx) => {
      const f = threeShots[idx % threeShots.length];
      const wx = trueX + cosT * lx - sinT * ly;
      const wy = trueY + sinT * lx + cosT * ly;
      const p = projectBoardPoint(f.pose, K, [wx, wy, lz]);
      return { u: p.u, v: p.v, pose: f.pose, intrinsics: K, lx, ly, lz, similarity: 0.92 };
    });
    for (let o = 0; o < 5; o++) {
      corrs.push({ u: 15 + o * 25, v: 20 + o * 18, pose: threeShots[0].pose, intrinsics: K, lx: 0.02, ly: -0.01, lz: 0.02, similarity: 0.75 });
    }
    const pnpRes = solvePlanarSe2RansacFrom2d3d(corrs, 0, { backend: 'xfeat-webgpu' });
    expect(pnpRes).not.toBeNull();
    expect(pnpRes!.inliers).toBeGreaterThanOrEqual(7);
    expect(Math.hypot(pnpRes!.xM - trueX, pnpRes!.yM - trueY)).toBeLessThan(0.003);
    expect(Math.abs(Math.atan2(Math.sin(pnpRes!.yawRad - trueYaw), Math.cos(pnpRes!.yawRad - trueYaw)))).toBeLessThan(0.04);

    // 8. Prompted local ROI segmentation (SlimSAM prompt generator + deterministic GrabCut fallback)
    const prompt = computePromptFrom3dTarget(threeShots[0].pose, K, W, H, {
      xM: trueX,
      yM: trueY,
      zM: 0,
      radiusM: 0.028,
      heightM: 0.048,
    });
    expect(prompt).not.toBeNull();
    expect(prompt!.positivePoints.length).toBeGreaterThanOrEqual(1);
    expect(prompt!.negativePoints.length).toBe(4);
    const segOut = segmentPromptedRoiFallback(threeShots[0].rgba, W, H, prompt!.roi, prompt!.positivePoints);
    expect(segOut.fgPixels).toBeGreaterThan(80);
  });
});

