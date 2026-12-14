import { describe, expect, it } from 'vitest';
import { getTag36h11Bits, renderTag36h11ToRgba, TAG36H11_BLACK_CELLS, TAG36H11_TOTAL_CELLS } from '../src/board/apriltag36h11';
import {
  BOARD_PRESETS,
  computeTagDimensionSegments,
  getBattlefieldBoundsM,
  getBoardPreset,
  getBoardTrackingTags,
  getTagBoardCorners,
  normalizeSiteStateToBattlefieldOrigin,
} from '../src/board/boardConfig';
import { buildBoardTrueScalePdf, buildScanCoasterTrueScalePdf } from '../src/board/bannerPdf';
import { COASTER_CIRCLE_SPECS, COASTER_ELLIPSE_SPECS, getCoasterBaseGuides } from '../src/board/coasterBaseGuides';
import { buildPrintableHtml, buildScanCoasterHtml } from '../src/board/printableSheet';
import { buildSampleSkirmish, createDefaultArmyCatalog } from '../src/data/defaultCatalog';
import {
  deleteTerrainPiece,
  deleteUnitAsset,
  removeBoardPiece,
  removePlacedUnit,
  renameTerrainPiece,
  renameUnitAsset,
  updateUnitAsset,
} from '../src/data/modelLibrary';
import {
  DebugExportBundle,
  DebugSessionRecorder,
  decodeBinaryMaskRle,
  encodeBinaryMaskRle,
} from '../src/debug/debugRecorder';
import { AppPowerLifecycle } from '../src/device/powerManager';
import { getEffectivePlayerId, mergeSiteStates, syncPlayerSideInventory } from '../src/net/p2pRoom';
import {
  BinaryMaskFrame,
  clearTagQuadsFromMask,
  computeForegroundMaskFromRgba,
  computeSweepVisibleFloorBounds,
  localizeMinisFromMasks,
  relocatePlacedUnits,
} from '../src/pose/miniLocalizer';
import { poolDINOv2Embedding } from '../src/pose/dinov2Matcher';
import {
  computeCameraCenterFloorFocusTarget,
  computeSyncFocusTarget,
  computeSweepParallaxStats,
  formatHoldSweepPrompt,
  shouldAcceptHoldSweepFrame,
} from '../src/pose/syncSweep';
import { createUnitObject, extractObjectColorSignature, parseGlbToBoardObject } from '../src/render/models';
import {
  autoCalibrateViewsFromTags,
  exportScanToGlb,
  extractSupportPlanesFromMeshData,
  getNominalCoasterScanVolume,
  getScanCoasterTags,
  isFullSheetCoasterTags,
  OrbitScanView,
  reconstructMeshDataFromOrbitViews,
  runOrbitScanReconstruction,
  ScanVolume,
} from '../src/scan/orbitScanner';
import { BackgroundScanQueue } from '../src/scan/scanQueue';
import type { ScanWorkerSuccess } from '../src/scan/scanWorker';
import { normalizeGlbArrayBuffer } from '../src/storage/localStore';
import {
  BoardCameraPose,
  buildBaseIdFromConfig,
  CameraIntrinsics,
  formatBaseSummary,
  getBaseSpec,
  getEffectiveFootprintM,
  parseBaseConfig,
  PlacedUnit,
  SiteState,
  SupportPlane,
  UnitAssetMeta,
} from '../src/types/game';
import { detectAprilTags36h11, DetectedAprilTag } from '../src/vision/apriltagDetector';
import {
  buildOptimalCameraConstraintSet,
  computeScaledSweepTarget,
  triggerSingleShotAutofocus,
} from '../src/vision/cameraTuning';
import {
  assessPoseLocalizationQuality,
  computeDetectedTagConfidencePct,
  computeOrbitViewFromArPose,
  isValidLocalizedSnapshot,
  LOCKED_FRAME_CONFIDENCE_THRESHOLD,
} from '../src/vision/poseQuality';
import {
  calibrateFovFromMultiTagFrame,
  Correspondence2D3D,
  estimateCameraIntrinsics,
  getCameraCenterInBoard,
  projectBoardPoint,
  solveBoardPoseFromTags,
  unprojectPixelToPlaneZ,
} from '../src/vision/pnpSolver';
import { VisualFeatureSlam } from '../src/vision/visualSlam';

/** Creates an OpenCV board-to-camera pose looking from `eye` toward `target` (Z-up board). */
function lookAtBoardPose(
  eye: [number, number, number],
  target: [number, number, number],
): BoardCameraPose {
  // Camera +Z points from eye to target.
  const f = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
  // Camera +X = normalize(f x up_world), camera +Y = f x (+X) (points downward in image).
  const up: [number, number, number] = [0, 0, 1];
  const r = normalize3(cross3(f, up));
  const d = cross3(f, r);
  const R = [r[0], r[1], r[2], d[0], d[1], d[2], f[0], f[1], f[2]];
  const t: [number, number, number] = [
    -(R[0] * eye[0] + R[1] * eye[1] + R[2] * eye[2]),
    -(R[3] * eye[0] + R[4] * eye[1] + R[5] * eye[2]),
    -(R[6] * eye[0] + R[7] * eye[1] + R[8] * eye[2]),
  ];
  return { R, t, reprojErrorPx: 0, visibleTagIds: [], timestampMs: 0 };
}

function normalize3(v: [number, number, number]): [number, number, number] {
  const n = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / n, v[1] / n, v[2] / n];
}

function cross3(
  a: [number, number, number],
  b: [number, number, number],
): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

/** Pastes a rendered RGBA tag onto a larger background buffer, rotated by rot90*90 deg CW. */
function placeTagOnCanvas(
  bgW: number,
  bgH: number,
  tagId: number,
  cellPx: number,
  offX: number,
  offY: number,
  rot90CW: number,
): { data: Uint8ClampedArray; expectedCorners: [number, number][] } {
  const tag = renderTag36h11ToRgba(tagId, cellPx);
  const s = tag.width;
  const data = new Uint8ClampedArray(bgW * bgH * 4);
  // Dark gray cutting mat background.
  for (let i = 0; i < data.length; i += 4) {
    data[i] = 36;
    data[i + 1] = 40;
    data[i + 2] = 48;
    data[i + 3] = 255;
  }

  const rotPt = (x: number, y: number, steps: number): [number, number] => {
    let rx = x;
    let ry = y;
    for (let k = 0; k < steps; k++) {
      const nx = s - 1 - ry;
      const ny = rx;
      rx = nx;
      ry = ny;
    }
    return [rx, ry];
  };

  for (let y = 0; y < s; y++) {
    for (let x = 0; x < s; x++) {
      const [rx, ry] = rotPt(x, y, rot90CW);
      const src = (y * s + x) * 4;
      const dst = ((offY + ry) * bgW + (offX + rx)) * 4;
      data[dst] = tag.data[src];
      data[dst + 1] = tag.data[src + 1];
      data[dst + 2] = tag.data[src + 2];
      data[dst + 3] = 255;
    }
  }

  const rotCorner = (x: number, y: number, steps: number): [number, number] => {
    let rx = x;
    let ry = y;
    for (let k = 0; k < steps; k++) {
      const nx = s - ry;
      const ny = rx;
      rx = nx;
      ry = ny;
    }
    return [offX + rx, offY + ry];
  };

  const expectedCorners = tag.blackCorners.map(([cx, cy]) => rotCorner(cx, cy, rot90CW));
  return { data, expectedCorners };
}

describe('AprilTag tag36h11 detector', () => {
  it('detects tag IDs and canonical corner order across all 4 rotations', () => {
    for (let rot = 0; rot < 4; rot++) {
      const { data, expectedCorners } = placeTagOnCanvas(240, 240, 20 + rot, 12, 60, 60, rot);
      const dets = detectAprilTags36h11(data, 240, 240);
      expect(dets.length).toBe(1);
      expect(dets[0].id).toBe(20 + rot);
      expect(dets[0].hamming).toBe(0);

      for (let i = 0; i < 4; i++) {
        const errPx = Math.hypot(
          dets[0].corners[i].x - expectedCorners[i][0],
          dets[0].corners[i].y - expectedCorners[i][1],
        );
        expect(errPx).toBeLessThan(1.5);
      }
    }
  });
});

describe('Multi-tag metric PnP board pose solver', () => {
  it('recovers camera pose to < 3 mm and board unprojection to < 2 mm under pixel noise', () => {
    const preset = getBoardPreset('letter-8.5x11');
    const K: CameraIntrinsics = estimateCameraIntrinsics(640, 480, 58);
    const trueEye: [number, number, number] = [0.14, -0.15, 0.30];
    const truePose = lookAtBoardPose(trueEye, [0.14, 0.108, 0]);

    // Project all 4 US Letter tags with deterministic +/- 0.3 px noise.
    const dets: DetectedAprilTag[] = preset.tags.map((tag, tIdx) => {
      const worldCorners = getTagBoardCorners(tag);
      const imgCorners = worldCorners.map((wc, cIdx) => {
        const p = projectBoardPoint(truePose, K, wc);
        const jitterX = (((tIdx * 7 + cIdx * 3) % 5) - 2) * 0.14;
        const jitterY = (((tIdx * 5 + cIdx * 11) % 5) - 2) * 0.14;
        return { x: p.u + jitterX, y: p.v + jitterY };
      }) as DetectedAprilTag['corners'];
      return {
        id: tag.id,
        corners: imgCorners,
        center: { x: 0, y: 0 },
        hamming: 0,
        decisionMargin: 80,
      };
    });

    const solved = solveBoardPoseFromTags(dets, preset.tags, K, 1000);
    expect(solved).not.toBeNull();
    expect(solved!.visibleTagIds.length).toBe(4);
    expect(solved!.reprojErrorPx).toBeLessThan(0.6);

    const estEye = getCameraCenterInBoard(solved!);
    const posErrMm =
      Math.hypot(estEye[0] - trueEye[0], estEye[1] - trueEye[1], estEye[2] - trueEye[2]) * 1000;
    expect(posErrMm).toBeLessThan(3.0);

    // Check unprojecting an arbitrary mini base point on Z = 0.
    const targetPt: [number, number, number] = [0.14, 0.11, 0];
    const proj = projectBoardPoint(truePose, K, targetPt);
    const unproj = unprojectPixelToPlaneZ(solved!, K, proj.u, proj.v, 0);
    expect(unproj).not.toBeNull();
    const groundErrMm = Math.hypot(unproj![0] - targetPt[0], unproj![1] - targetPt[1]) * 1000;
    expect(groundErrMm).toBeLessThan(2.0);
  });

  it('end-to-end: detects perspective-rendered AprilTags from raw camera pixels and recovers < 4 mm camera pose', () => {
    const preset = getBoardPreset('letter-8.5x11');
    const W = 640;
    const H = 480;
    const K = estimateCameraIntrinsics(W, H, 56);
    const trueEye: [number, number, number] = [0.14, -0.155, 0.28];
    const truePose = lookAtBoardPose(trueEye, [0.14, 0.108, 0]);

    // Raycast every pixel onto Z = 0 to render a clean perspective camera photo of the Desk Test Mat!
    const rgba = new Uint8ClampedArray(W * H * 4);
    for (let v = 0; v < H; v++) {
      for (let u = 0; u < W; u++) {
        const idx = (v * W + u) * 4;
        const pt = unprojectPixelToPlaneZ(truePose, K, u + 0.5, v + 0.5, 0);
        let lum = 36; // dark cutting mat
        if (pt) {
          for (const tag of preset.tags) {
            const cellM = tag.blackSizeM / TAG36H11_BLACK_CELLS;
            const halfTotal = (cellM * TAG36H11_TOTAL_CELLS) / 2;
            const dx = pt[0] - tag.xM;
            const dy = pt[1] - tag.yM;
            if (Math.abs(dx) <= halfTotal && Math.abs(dy) <= halfTotal) {
              // Tag cell coords: col 0..9 left->right (+X), row 0..9 top->bottom (-Y on board).
              const col = Math.floor((dx + halfTotal) / cellM);
              const row = Math.floor((halfTotal - dy) / cellM);
              if (row === 0 || row === 9 || col === 0 || col === 9) {
                lum = 248; // white quiet zone
              } else if (row === 1 || row === 8 || col === 1 || col === 8) {
                lum = 12; // black border
              } else {
                const bits = getTag36h11Bits(tag.id);
                lum = bits[(row - 2) * 6 + (col - 2)] === 1 ? 248 : 12;
              }
              break;
            }
          }
        }
        rgba[idx] = lum;
        rgba[idx + 1] = lum;
        rgba[idx + 2] = lum;
        rgba[idx + 3] = 255;
      }
    }

    const detected = detectAprilTags36h11(rgba, W, H);
    expect(detected.length).toBeGreaterThanOrEqual(4);

    const solved = solveBoardPoseFromTags(detected, preset.tags, K, 2000);
    expect(solved).not.toBeNull();
    expect(solved!.reprojErrorPx).toBeLessThan(1.0);

    const estEye = getCameraCenterInBoard(solved!);
    const posErrMm =
      Math.hypot(estEye[0] - trueEye[0], estEye[1] - trueEye[1], estEye[2] - trueEye[2]) * 1000;
    expect(posErrMm).toBeLessThan(4.0);
  });
});

describe('Multi-view support-plane miniature localizer', () => {
  it('localizes upright Floor 0 & Floor 2 miniatures to sub-cm accuracy and rejects flat shadows', () => {
    const K = estimateCameraIntrinsics(320, 240, 56);
    const floor2Plane: SupportPlane = {
      id: 'ruin-floor2',
      zM: 0.065,
      minXM: 0.05,
      maxXM: 0.13,
      minYM: 0.09,
      maxYM: 0.15,
      label: 'Ruin Floor 2',
    };

    const gtMinis = [
      { xM: 0.10, yM: 0.065, zM: 0.0, radiusM: 0.015, heightM: 0.038 },
      { xM: 0.165, yM: 0.065, zM: 0.0, radiusM: 0.016, heightM: 0.042 },
      { xM: 0.09, yM: 0.12, zM: 0.065, radiusM: 0.014, heightM: 0.036 },
    ];
    // Flat shadow patch on floor Z = 0 (height = 0) should be rejected by vertical column carving!
    const flatShadow = { xM: 0.20, yM: 0.11, zM: 0.0, radiusM: 0.018 };

    // Render 6 synthetic orbiting sweep cameras around the desk mat.
    const frames: BinaryMaskFrame[] = [];
    for (let k = 0; k < 6; k++) {
      const ang = -Math.PI * 0.78 + (Math.PI * 0.56 * k) / 5;
      const eye: [number, number, number] = [
        0.13 + Math.cos(ang) * 0.28,
        0.09 + Math.sin(ang) * 0.28,
        0.24,
      ];
      const pose = lookAtBoardPose(eye, [0.13, 0.09, 0.03]);
      const mask = new Uint8Array(K.width * K.height);

      // Rasterize each upright 3D cylinder into the camera mask.
      for (const m of gtMinis) {
        for (let z = 0; z <= m.heightM; z += 0.003) {
          for (let r = 0; r <= m.radiusM; r += 0.004) {
            const steps = r === 0 ? 1 : 12;
            for (let a = 0; a < steps; a++) {
              const theta = (2 * Math.PI * a) / steps;
              const p = projectBoardPoint(pose, K, [
                m.xM + Math.cos(theta) * r,
                m.yM + Math.sin(theta) * r,
                m.zM + z,
              ]);
              const px = Math.round(p.u);
              const py = Math.round(p.v);
              for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                  const nx = px + dx;
                  const ny = py + dy;
                  if (nx >= 0 && nx < K.width && ny >= 0 && ny < K.height) {
                    mask[ny * K.width + nx] = 1;
                  }
                }
              }
            }
          }
        }
      }

      // Rasterize flat floor shadow (z = 0 only).
      for (let r = 0; r <= flatShadow.radiusM; r += 0.004) {
        for (let a = 0; a < 12; a++) {
          const theta = (2 * Math.PI * a) / 12;
          const p = projectBoardPoint(pose, K, [
            flatShadow.xM + Math.cos(theta) * r,
            flatShadow.yM + Math.sin(theta) * r,
            0,
          ]);
          const px = Math.round(p.u);
          const py = Math.round(p.v);
          if (px >= 0 && px < K.width && py >= 0 && py < K.height) {
            mask[py * K.width + px] = 1;
          }
        }
      }

      frames.push({ width: K.width, height: K.height, mask, intrinsics: K, pose });
    }

    const found = localizeMinisFromMasks(frames, [floor2Plane], {
      cellSizeM: 0.004,
      boundsM: [0.02, 0.24, 0.02, 0.16],
    });

    // Exactly 3 real minis detected (flat shadow rejected!).
    expect(found.length).toBe(3);

    for (const gt of gtMinis) {
      const closest = found.reduce((best, cur) => {
        const dCur = Math.hypot(cur.xM - gt.xM, cur.yM - gt.yM, cur.zM - gt.zM);
        const dBest = Math.hypot(best.xM - gt.xM, best.yM - gt.yM, best.zM - gt.zM);
        return dCur < dBest ? cur : best;
      });
      const errMm = Math.hypot(closest.xM - gt.xM, closest.yM - gt.yM) * 1000;
      const zErrMm = Math.abs(closest.zM - gt.zM) * 1000;
      expect(errMm).toBeLessThan(6.0);
      expect(zErrMm).toBeLessThan(2.0);
    }
  });
});

describe('P2P state merging & printable calibration sheets', () => {
  it('merges 4 independent player sites conflict-free with local site first', () => {
    const mk = (id: string, name: string, updatedAt: number): SiteState => ({
      siteId: id,
      siteName: name,
      colorHex: '#3b82f6',
      boardPresetId: 'banner-24x36',
      terrain: [],
      units: [],
      assets: [],
      updatedAt,
    });
    const local = mk('site-a', 'Table A', 100);
    const remotes = new Map<string, SiteState>([
      ['site-c', mk('site-c', 'Table C', 200)],
      ['site-b', mk('site-b', 'Table B', 150)],
    ]);
    const merged = mergeSiteStates(local, remotes);
    expect(merged.map((s) => s.siteId)).toEqual(['site-a', 'site-b', 'site-c']);
  });

  it('generates printable HTML with 100 mm scale bar, TOP orientation arrows, and mm spacing for all presets', () => {
    for (const id of ['banner-24x48', 'banner-24x36', 'letter-8.5x11'] as const) {
      const preset = getBoardPreset(id);
      const dims = computeTagDimensionSegments(preset);
      expect(dims.length).toBeGreaterThan(0);
      const html = buildPrintableHtml(preset);
      expect(html).toContain('100 mm');
      expect(html).toContain('TOP');
      expect(html).toContain('mm');
      expect(html).toContain('<svg');
      expect(html).not.toContain('fill="#16181d"');
    }
    const letterHtml = buildPrintableHtml(getBoardPreset('letter-8.5x11'));
    expect(letterHtml).toContain('@page { size: letter landscape; margin: 0; }');
    expect(letterHtml).toContain('width="279.40mm" height="215.90mm"');
  });
});

describe('Single-tag anchored Visual Feature SLAM', () => {
  it('locks from 1 anchor tag and tracks accurately via image features after panning completely off-tag', () => {
    const preset = getBoardPreset('letter-8.5x11');
    const tag = preset.tags[0];
    const W = 320;
    const H = 240;
    const K = estimateCameraIntrinsics(W, H, 54);
    const slam = new VisualFeatureSlam();
    slam.setBoardPreset(preset);

    // Helper rendering a perspective view of the textured mat with ONLY SW corner Tag #0 in view at start.
    const renderSyntheticFrame = (pose: BoardCameraPose): Uint8ClampedArray => {
      const rgba = new Uint8ClampedArray(W * H * 4);
      const cellM = tag.blackSizeM / TAG36H11_BLACK_CELLS;
      const halfTotal = (cellM * TAG36H11_TOTAL_CELLS) / 2;
      const bits = getTag36h11Bits(tag.id);

      for (let v = 0; v < H; v++) {
        for (let u = 0; u < W; u++) {
          const idx = (v * W + u) * 4;
          const pt = unprojectPixelToPlaneZ(pose, K, u + 0.5, v + 0.5, 0);
          let lum = 36;
          if (pt) {
            const dx = pt[0] - tag.xM;
            const dy = pt[1] - tag.yM;
            if (Math.abs(dx) <= halfTotal && Math.abs(dy) <= halfTotal) {
              const col = Math.floor((dx + halfTotal) / cellM);
              const row = Math.floor((halfTotal - dy) / cellM);
              if (row === 0 || row === 9 || col === 0 || col === 9) {
                lum = 248;
              } else if (row === 1 || row === 8 || col === 1 || col === 8) {
                lum = 12;
              } else {
                lum = bits[(row - 2) * 6 + (col - 2)] === 1 ? 248 : 12;
              }
            } else if (pt[0] >= 0 && pt[0] <= preset.matWidthM && pt[1] >= 0 && pt[1] <= preset.matDepthM) {
              // Textured cutting mat: 12 mm grid + deterministic high-contrast tactical corner tiles.
              const gx = Math.floor(pt[0] / 0.012);
              const gy = Math.floor(pt[1] / 0.012);
              const fx = (pt[0] / 0.012) - gx;
              const fy = (pt[1] / 0.012) - gy;
              const hash = ((gx * 73856093) ^ (gy * 19349663)) & 7;
              if (fx < 0.1 || fy < 0.1) {
                lum = 145;
              } else if (fx > 0.3 && fx < 0.7 && fy > 0.3 && fy < 0.7 && hash < 4) {
                lum = hash % 2 === 0 ? 210 : 95;
              }
            }
          }
          rgba[idx] = lum;
          rgba[idx + 1] = lum;
          rgba[idx + 2] = lum;
          rgba[idx + 3] = 255;
        }
      }
      return rgba;
    };

    // Pan smoothly from X = 0.068 m (seeing Tag #0 at (2.5", 1.25") = (0.0635, 0.03175)) to 0.208 m (tag off-screen!).
    let sawTagFreeSlamFrames = 0;
    let maxTagFreeErrMm = 0;

    for (let step = 0; step <= 10; step++) {
      const shiftX = step * 0.014; // 14 mm per frame, 140 mm total pan into tag-free center!
      const trueEye: [number, number, number] = [0.068 + shiftX, -0.055, 0.145];
      const target: [number, number, number] = [0.068 + shiftX, 0.045, 0];
      const truePose = lookAtBoardPose(trueEye, target);

      const rgba = renderSyntheticFrame(truePose);
      const dets = detectAprilTags36h11(rgba, W, H);
      const tagPose = solveBoardPoseFromTags(dets, preset.tags, K, step * 50);

      const tagCorrs: Correspondence2D3D[] = [];
      if (tagPose) {
        const wc = getTagBoardCorners(tag);
        for (const det of dets) {
          if (det.id !== tag.id) continue;
          for (let i = 0; i < 4; i++) {
            tagCorrs.push({ X: wc[i][0], Y: wc[i][1], Z: wc[i][2], u: det.corners[i].x, v: det.corners[i].y });
          }
        }
      }

      const res = slam.processFrame(rgba, W, H, K, tagPose, tagCorrs, step * 50);
      expect(res.pose).not.toBeNull();

      const estEye = getCameraCenterInBoard(res.pose!);
      const errMm = Math.hypot(estEye[0] - trueEye[0], estEye[1] - trueEye[1], estEye[2] - trueEye[2]) * 1000;

      if (dets.length === 0) {
        expect(res.mode).toBe('slam');
        expect(res.inlierCount).toBeGreaterThanOrEqual(20);
        sawTagFreeSlamFrames++;
        if (errMm > maxTagFreeErrMm) maxTagFreeErrMm = errMm;
      }
    }

    // Must have tracked multiple frames with ZERO tags visible and stayed sub-cm (< 10 mm)!
    expect(sawTagFreeSlamFrames).toBeGreaterThanOrEqual(3);
    expect(maxTagFreeErrMm).toBeLessThan(10.0);
  });
});

describe('360-degree fiducial orbit 3D scanner', () => {
  it('reconstructs a metric, vertex-colored, binary .glb 3D mesh from 12 orbit camera views', async () => {
    const W = 200;
    const H = 160;
    const K = estimateCameraIntrinsics(W, H, 50);
    const volume: ScanVolume = {
      centerXM: 0,
      centerYM: 0,
      baseZM: 0,
      radiusM: 0.032,
      heightM: 0.06,
    };

    // Synthetic painted miniature: 30 mm wide blue armored body (z = 0..42 mm).
    const trueRadius = 0.015;
    const trueHeight = 0.042;
    const views: OrbitScanView[] = [];

    for (let k = 0; k < 12; k++) {
      const azDeg = k * 30;
      const az = (azDeg * Math.PI) / 180;
      const elev = (30 * Math.PI) / 180;
      const dist = 0.17;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elev) * dist,
        Math.sin(az) * Math.cos(elev) * dist,
        0.02 + Math.sin(elev) * dist,
      ];
      const pose = lookAtBoardPose(eye, [0, 0, 0.02]);

      // Realistic white paper coaster at bottom, dark brown wood desk in middle, beige wall at top!
      const rgba = new Uint8ClampedArray(W * H * 4);
      for (let y = 0; y < H; y++) {
        const bgR = y > H * 0.56 ? 242 : y > H * 0.30 ? 96 : 184;
        const bgG = y > H * 0.56 ? 242 : y > H * 0.30 ? 72 : 176;
        const bgB = y > H * 0.56 ? 242 : y > H * 0.30 ? 52 : 162;
        for (let x = 0; x < W; x++) {
          const i = (y * W + x) * 4;
          rgba[i] = bgR;
          rgba[i + 1] = bgG;
          rgba[i + 2] = bgB;
          rgba[i + 3] = 255;
        }
      }

      // Raycast cylinder silhouette in bright Ultramarine blue (R=45, G=115, B=235).
      for (let z = 0; z <= trueHeight; z += 0.002) {
        for (let r = 0; r <= trueRadius; r += 0.0025) {
          const steps = r === 0 ? 1 : 20;
          for (let a = 0; a < steps; a++) {
            const th = (2 * Math.PI * a) / steps;
            const p = projectBoardPoint(pose, K, [Math.cos(th) * r, Math.sin(th) * r, z]);
            const px = Math.round(p.u);
            const py = Math.round(p.v);
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                const nx = px + dx;
                const ny = py + dy;
                if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                  const idx = (ny * W + nx) * 4;
                  rgba[idx] = 45;
                  rgba[idx + 1] = 115;
                  rgba[idx + 2] = 235;
                }
              }
            }
          }
        }
      }

      views.push({ azimuthDeg: azDeg, elevationDeg: 30, width: W, height: H, rgba, intrinsics: K, pose });
    }

    const t0 = performance.now();
    const meshData = reconstructMeshDataFromOrbitViews(views, volume, { gridXY: 48, gridZ: 54 });
    const elapsedMs = performance.now() - t0;
    expect(elapsedMs).toBeLessThan(1500);
    expect(meshData.vertexCount).toBeGreaterThan(80);
    expect(meshData.triangleCount).toBeGreaterThan(140);

    // Metric dimensions match true 30 mm diameter x 42 mm height within +/- 7 mm.
    expect(Math.abs(meshData.sizeM[0] - trueRadius * 2) * 1000).toBeLessThan(7.0);
    expect(Math.abs(meshData.sizeM[1] - trueRadius * 2) * 1000).toBeLessThan(7.0);
    expect(Math.abs(meshData.sizeM[2] - trueHeight) * 1000).toBeLessThan(7.0);

    // Vertex colors accurately capture the painted blue miniature (B channel strongly > R channel).
    let rMean = 0;
    let bMean = 0;
    for (let i = 0; i < meshData.vertexCount; i++) {
      rMean += meshData.colors[i * 3];
      bMean += meshData.colors[i * 3 + 2];
    }
    expect(bMean / meshData.vertexCount).toBeGreaterThan((rMean / meshData.vertexCount) * 2.0);

    // Binary .glb export starts with official glTF 2.0 magic bytes AND round-trips cleanly via Three.js GLTFLoader!
    const { glbBuffer } = await exportScanToGlb(meshData, 'test-marine');
    expect(glbBuffer.byteLength).toBeGreaterThan(1024);
    const magic = new DataView(glbBuffer).getUint32(0, true);
    expect(magic).toBe(0x46546c67);

    const parsed = await parseGlbToBoardObject(glbBuffer);
    expect(Math.abs(parsed.sizeM[2] - meshData.sizeM[2]) * 1000).toBeLessThan(1.0);
  });

  it('auto-calibrates unknown phone camera FOV from multi-tag coaster views without manual sliders', () => {
    const coasterTags = getScanCoasterTags('mini');
    const W = 640;
    const H = 480;
    const trueFov = 71;
    const trueK = estimateCameraIntrinsics(W, H, trueFov);
    const wrongK = estimateCameraIntrinsics(W, H, 52); // deliberately wrong initial FOV!

    const views: OrbitScanView[] = [];
    for (let k = 0; k < 6; k++) {
      const az = (k * Math.PI) / 3;
      const eye: [number, number, number] = [Math.cos(az) * 0.16, Math.sin(az) * 0.16, 0.13];
      const truePose = lookAtBoardPose(eye, [0, 0, 0]);
      const detectedTags: DetectedAprilTag[] = coasterTags.map((tag) => {
        const wc = getTagBoardCorners(tag);
        const corners = wc.map((pt) => {
          const p = projectBoardPoint(truePose, trueK, pt);
          return { x: p.u, y: p.v };
        }) as DetectedAprilTag['corners'];
        return {
          id: tag.id,
          corners,
          center: { x: 0, y: 0 },
          hamming: 0,
          decisionMargin: 90,
        };
      });
      const wrongPose = solveBoardPoseFromTags(detectedTags, coasterTags, wrongK, k * 100)!;
      views.push({
        azimuthDeg: k * 60,
        elevationDeg: 38,
        width: W,
        height: H,
        rgba: new Uint8ClampedArray(4),
        intrinsics: wrongK,
        pose: wrongPose,
        detectedTags,
      });
    }

    const { calibratedFovDeg, views: fixedViews } = autoCalibrateViewsFromTags(views, coasterTags, 52);
    expect(Math.abs(calibratedFovDeg - trueFov)).toBeLessThan(1.5);
    expect(fixedViews[0].pose.reprojErrorPx).toBeLessThan(0.5);
  });

  it('reconstructs a tall dark-navy T-pose figure on a black coaster with rear AprilTags and white border', async () => {
    const coasterTags = getScanCoasterTags('mini');
    const W = 200;
    const H = 220;
    const K = estimateCameraIntrinsics(W, H, 58);

    // Tall T-pose robot (arms span 104 mm, height 105 mm) on a dark black coaster with bright white
    // AprilTag borders directly behind its torso and a bright white outer paper margin!
    const views: OrbitScanView[] = [];
    for (let k = 0; k < 12; k++) {
      const azDeg = k * 30;
      const az = (azDeg * Math.PI) / 180;
      const elev = (44 * Math.PI) / 180;
      const dist = 0.36;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elev) * dist,
        Math.sin(az) * Math.cos(elev) * dist,
        0.04 + Math.sin(elev) * dist,
      ];
      const pose = lookAtBoardPose(eye, [0, 0, 0.04]);

      // Render true z = 0 plane: gray carpet, white paper sheet, black coaster square, and 4 bright white tags.
      const rgba = new Uint8ClampedArray(W * H * 4);
      for (let v = 0; v < H; v++) {
        for (let u = 0; u < W; u++) {
          const pt = unprojectPixelToPlaneZ(pose, K, u + 0.5, v + 0.5, 0);
          let r = 138, g = 138, b = 140; // gray carpet
          if (pt) {
            const [wx, wy] = pt;
            if (Math.abs(wx) <= 0.10 && Math.abs(wy) <= 0.12) {
              r = 242; g = 242; b = 244; // white paper sheet margin
            }
            if (Math.abs(wx) <= 0.085 && Math.abs(wy) <= 0.085) {
              r = 48; g = 46; b = 46; // dark charcoal coaster
            }
            for (const tag of coasterTags) {
              if (Math.abs(wx - tag.xM) <= 0.017 && Math.abs(wy - tag.yM) <= 0.017) {
                r = 246; g = 246; b = 246; // bright white tag quiet zone
                if (Math.abs(wx - tag.xM) <= 0.013 && Math.abs(wy - tag.yM) <= 0.013) {
                  r = 18; g = 18; b = 18; // black tag interior
                }
              }
            }
          }
          const idx = (v * W + u) * 4;
          rgba[idx] = r; rgba[idx + 1] = g; rgba[idx + 2] = b; rgba[idx + 3] = 255;
        }
      }

      // Draw a dark navy T-pose figure: torso (r=16 mm, z=0..102 mm) + outstretched arms (x=-52..+52 mm, z=68..82 mm) + red feet.
      const splat = (wx: number, wy: number, wz: number, cr: number, cg: number, cb: number) => {
        const p = projectBoardPoint(pose, K, [wx, wy, wz]);
        const px = Math.round(p.u), py = Math.round(p.v);
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nx = px + dx, ny = py + dy;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
              const idx = (ny * W + nx) * 4;
              rgba[idx] = cr; rgba[idx + 1] = cg; rgba[idx + 2] = cb;
            }
          }
        }
      };

      for (let z = 0; z <= 0.102; z += 0.003) {
        const isFoot = z < 0.016;
        for (let x = -0.016; x <= 0.016; x += 0.004) {
          for (let y = -0.013; y <= 0.013; y += 0.004) {
            splat(x, y, z, isFoot ? 205 : 26, isFoot ? 38 : 54, isFoot ? 45 : 112);
          }
        }
      }
      for (let x = -0.052; x <= 0.052; x += 0.004) {
        for (let y = -0.007; y <= 0.007; y += 0.0035) {
          for (let z = 0.068; z <= 0.082; z += 0.0035) {
            const isHand = Math.abs(x) > 0.042;
            splat(x, y, z, isHand ? 210 : 28, isHand ? 35 : 58, isHand ? 42 : 118);
          }
        }
      }

      views.push({ azimuthDeg: azDeg, elevationDeg: 44, width: W, height: H, rgba, intrinsics: K, pose });
    }

    // Even when passed a small initial nominal mini volume (r=44mm, h=92mm), 2-pass auto-fit must capture
    // the full outstretched 104 mm arm span and 102 mm height without tag-occlusion holes!
    const smallVol: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.044, heightM: 0.092 };
    const res = await runOrbitScanReconstruction(views, smallVol, 'mini', 'tpose-robot', {
      tagSpecs: coasterTags,
    });

    const maxHorizMm = Math.max(res.meshData.sizeM[0], res.meshData.sizeM[1]) * 1000;
    const heightMm = res.meshData.sizeM[2] * 1000;
    expect(maxHorizMm).toBeGreaterThan(88);
    expect(maxHorizMm).toBeLessThan(122);
    expect(heightMm).toBeGreaterThan(92);
    expect(heightMm).toBeLessThan(126);
  });

  it('isolates turntable scans against cluttered wood/fruit backgrounds, warm shadows, and exposure jumps', async () => {
    const coasterTags = getScanCoasterTags('mini');
    const W = 240;
    const H = 360;
    const K = estimateCameraIntrinsics(W, H, 60);

    // Warm indoor lighting: paper [205, 191, 180], cast shadow ~65%, cluttered room above z=0 (tablecloth + wood + fruit).
    const views: OrbitScanView[] = [];
    for (let k = 0; k < 12; k++) {
      const azDeg = k * 30;
      const az = (azDeg * Math.PI) / 180;
      const elev = (36 * Math.PI) / 180;
      const dist = 0.34;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elev) * dist,
        Math.sin(az) * Math.cos(elev) * dist,
        0.035 + Math.sin(elev) * dist,
      ];
      const pose = lookAtBoardPose(eye, [0, 0, 0.035]);
      // Simulate View 0 underexposed + high PnP reproj outlier.
      const expoScale = k === 0 ? 0.72 : 1.0;
      pose.reprojErrorPx = k === 0 ? 1.85 : 0.4;

      const rgba = new Uint8ClampedArray(W * H * 4);
      for (let v = 0; v < H; v++) {
        for (let u = 0; u < W; u++) {
          let r = 136, g = 84, b = 60; // brown wood table
          if (v < H * 0.16) {
            r = 212; g = 205; b = 198; // white tablecloth at top border
          } else if (v < H * 0.42 && u > W * 0.62) {
            r = u > W * 0.78 ? 208 : 138;
            g = u > W * 0.78 ? 124 : 158;
            b = u > W * 0.78 ? 48 : 82; // orange & green apple behind upper carapace
          }

          const pt = unprojectPixelToPlaneZ(pose, K, u + 0.5, v + 0.5, 0);
          if (pt) {
            const [wx, wy] = pt;
            if (Math.abs(wx) <= 0.088 && Math.abs(wy) <= 0.096) {
              r = 205; g = 191; b = 180; // warm-lit white paper coaster
              // Moving cast shadow on paper directed away from camera
              const dotCam = wx * Math.cos(az) + wy * Math.sin(az);
              if (Math.hypot(wx, wy) < 0.055 && dotCam < 0.01) {
                r = 142; g = 130; b = 121;
              }
            }
            for (const tag of coasterTags) {
              if (Math.abs(wx - tag.xM) <= 0.017 && Math.abs(wy - tag.yM) <= 0.017) {
                r = 212; g = 198; b = 188;
                if (Math.abs(wx - tag.xM) <= 0.013 && Math.abs(wy - tag.yM) <= 0.013) {
                  r = 22; g = 22; b = 24;
                }
              }
            }
          }

          const idx = (v * W + u) * 4;
          rgba[idx] = Math.round(r * expoScale);
          rgba[idx + 1] = Math.round(g * expoScale);
          rgba[idx + 2] = Math.round(b * expoScale);
          rgba[idx + 3] = 255;
        }
      }

      // Render a two-legged orange-carapace miniature (height 94 mm, width ~52 mm).
      const splat = (wx: number, wy: number, wz: number, cr: number, cg: number, cb: number) => {
        const p = projectBoardPoint(pose, K, [wx, wy, wz]);
        const px = Math.round(p.u), py = Math.round(p.v);
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nx = px + dx, ny = py + dy;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
              const idx = (ny * W + nx) * 4;
              rgba[idx] = Math.round(cr * expoScale);
              rgba[idx + 1] = Math.round(cg * expoScale);
              rgba[idx + 2] = Math.round(cb * expoScale);
            }
          }
        }
      };

      for (let z = 0.002; z <= 0.044; z += 0.003) {
        for (const side of [-0.014, 0.014]) {
          for (let x = -0.007; x <= 0.007; x += 0.0035) {
            for (let y = side - 0.007; y <= side + 0.007; y += 0.0035) {
              splat(x, y, z, 96, 36, 78); // purple legs
            }
          }
        }
      }
      for (let z = 0.044; z <= 0.094; z += 0.003) {
        const rx = z > 0.07 ? 0.026 : 0.018;
        const ry = z > 0.07 ? 0.022 : 0.018;
        const isDome = z > 0.068;
        for (let x = -rx; x <= rx; x += 0.004) {
          for (let y = -ry; y <= ry; y += 0.004) {
            if ((x / rx) ** 2 + (y / ry) ** 2 <= 1.0) {
              splat(x, y, z, isDome ? 230 : 108, isDome ? 105 : 38, isDome ? 54 : 84);
            }
          }
        }
      }

      const detectedTags: DetectedAprilTag[] = coasterTags.map((tag) => {
        const wc = getTagBoardCorners(tag);
        const corners = wc.map((pt) => {
          const p = projectBoardPoint(pose, K, pt);
          return { x: p.u, y: p.v };
        }) as DetectedAprilTag['corners'];
        return { id: tag.id, corners, center: { x: 0, y: 0 }, hamming: 0, decisionMargin: 90 };
      });

      views.push({ azimuthDeg: azDeg, elevationDeg: 36, width: W, height: H, rgba, intrinsics: K, pose, detectedTags });
    }

    const res = await runOrbitScanReconstruction(
      views,
      { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.044, heightM: 0.092 },
      'mini',
      'knight-turntable',
      { tagSpecs: coasterTags, collectDiagnostics: true },
    );

    const maxHorizMm = Math.max(res.meshData.sizeM[0], res.meshData.sizeM[1]) * 1000;
    const heightMm = res.meshData.sizeM[2] * 1000;
    // Must stay tight (~52 mm wide x ~94 mm tall), never bloating into a 184 mm mushroom cloud!
    expect(maxHorizMm).toBeGreaterThan(36);
    expect(maxHorizMm).toBeLessThan(70);
    expect(heightMm).toBeGreaterThan(78);
    expect(heightMm).toBeLessThan(110);
    // Warm-paper shadows and wood background must stay rejected across Views 1..11 (< 15% foreground).
    for (let k = 1; k < 12; k++) {
      expect(res.diagnostics!.views[k].maskRle.fgFraction).toBeLessThan(0.15);
    }
  });

  it('handles non-turntable hand-orbit scans when left and right room backgrounds differ', async () => {
    const coasterTags = getScanCoasterTags('mini');
    const W = 200;
    const H = 260;
    const K = estimateCameraIntrinsics(W, H, 58);

    const views: OrbitScanView[] = [];
    for (let k = 0; k < 8; k++) {
      const azDeg = k * 45;
      const az = (azDeg * Math.PI) / 180;
      const elev = (30 * Math.PI) / 180;
      const dist = 0.28;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elev) * dist,
        Math.sin(az) * Math.cos(elev) * dist,
        0.03 + Math.sin(elev) * dist,
      ];
      const pose = lookAtBoardPose(eye, [0, 0, 0.03]);

      // Vary left/right wall hues per viewpoint so camera-space turntable alignment does NOT trigger.
      const leftWall: [number, number, number] = [40 + ((k * 37) % 120), 65 + ((k * 23) % 90), 80 + ((k * 41) % 110)];
      const rightWall: [number, number, number] = [170 + ((k * 29) % 70), 160 + ((k * 19) % 75), 145 + ((k * 31) % 85)];

      const rgba = new Uint8ClampedArray(W * H * 4);
      for (let v = 0; v < H; v++) {
        for (let u = 0; u < W; u++) {
          let [r, g, b] = u < W * 0.5 ? leftWall : rightWall;
          const pt = unprojectPixelToPlaneZ(pose, K, u + 0.5, v + 0.5, 0);
          if (pt && Math.abs(pt[0]) <= 0.14 && Math.abs(pt[1]) <= 0.14) {
            r = 236; g = 234; b = 230;
          }
          const idx = (v * W + u) * 4;
          rgba[idx] = r; rgba[idx + 1] = g; rgba[idx + 2] = b; rgba[idx + 3] = 255;
        }
      }

      // Blue pillar 32 mm diameter x 64 mm tall
      for (let z = 0.002; z <= 0.064; z += 0.003) {
        for (let r = 0; r <= 0.016; r += 0.003) {
          for (let a = 0; a < 12; a++) {
            const th = (2 * Math.PI * a) / 12;
            const p = projectBoardPoint(pose, K, [Math.cos(th) * r, Math.sin(th) * r, z]);
            const px = Math.round(p.u), py = Math.round(p.v);
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                const nx = px + dx, ny = py + dy;
                if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                  const idx = (ny * W + nx) * 4;
                  rgba[idx] = 35; rgba[idx + 1] = 115; rgba[idx + 2] = 235;
                }
              }
            }
          }
        }
      }

      views.push({ azimuthDeg: azDeg, elevationDeg: 30, width: W, height: H, rgba, intrinsics: K, pose });
    }

    const res = await runOrbitScanReconstruction(
      views,
      { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.044, heightM: 0.092 },
      'mini',
      'hand-orbit-pillar',
      { tagSpecs: coasterTags },
    );

    expect(Math.abs(res.meshData.sizeM[0] - 0.032) * 1000).toBeLessThan(10);
    expect(Math.abs(res.meshData.sizeM[1] - 0.032) * 1000).toBeLessThan(10);
    expect(Math.abs(res.meshData.sizeM[2] - 0.064) * 1000).toBeLessThan(10);
  });

  it('generates ink-saver US Letter / A4 printable 360-degree scan coasters for miniatures and terrain', () => {
    for (const kind of ['mini', 'terrain'] as const) {
      const html = buildScanCoasterHtml(kind);
      expect(html).toContain('100 mm');
      expect(html).toContain('#30');
      expect(html).toContain('#33');
      // Must NOT flood the page with heavy dark background ink.
      expect(html).not.toContain('fill="#16181d"');
      expect(html).not.toContain('fill="#111318"');
      // Verify physical SVG dimensions fit comfortably on US Letter (215.9 x 279.4 mm) & A4 (210 x 297 mm) with margins.
      const match = html.match(/width="(\d+(?:\.\d+)?)mm"\s+height="(\d+(?:\.\d+)?)mm"/);
      expect(match).not.toBeNull();
      const w = Number(match![1]);
      const h = Number(match![2]);
      const shortSide = Math.min(w, h);
      const longSide = Math.max(w, h);
      expect(shortSide).toBeLessThanOrEqual(195);
      expect(longSide).toBeLessThanOrEqual(255);
    }
  });

  it('generates full-sheet US Letter printable coaster & true-scale PDF with corner tags and center scan point', () => {
    const tags = getScanCoasterTags('full-sheet');
    expect(isFullSheetCoasterTags(tags)).toBe(true);
    expect(tags.map((t) => t.id)).toEqual([36, 37, 38, 39]);

    const sheetW = 279.4;
    const sheetH = 215.9;
    for (const tag of tags) {
      const blackMm = tag.blackSizeM * 1000;
      const halfBlack = blackMm * 0.5;
      const halfQuiet = (blackMm * TAG36H11_TOTAL_CELLS) / TAG36H11_BLACK_CELLS * 0.5;
      const absX = Math.abs(tag.xM * 1000);
      const absY = Math.abs(tag.yM * 1000);
      // 8x8 black tag squares stay >= 12.7 mm (0.5") inside paper edges while maximizing corner reach.
      expect(sheetW * 0.5 - (absX + halfBlack)).toBeGreaterThanOrEqual(12.69);
      expect(sheetH * 0.5 - (absY + halfBlack)).toBeGreaterThanOrEqual(12.69);
      // Inner quiet-zone corners clear > 216 mm diameter (> 130 mm Dunecrawler & 190 mm scan zone).
      const clearRadiusMm = Math.hypot(absX - halfQuiet, absY - halfQuiet);
      expect(clearRadiusMm).toBeGreaterThan(108);
    }

    const html = buildScanCoasterHtml('full-sheet');
    expect(html).toContain('width="279.40mm" height="215.90mm"');
    expect(html).toContain('CENTER SCAN POINT');
    expect(html).toContain('VERIFY SCALE: EXACTLY 100 mm (3.94 in)');
    expect(html).toContain('#36');
    expect(html).toContain('#39');
    expect(html).not.toContain('fill="#16181d"');

    const pdfBytes = buildScanCoasterTrueScalePdf('full-sheet');
    const pdfText = new TextDecoder('latin1').decode(pdfBytes);
    expect(pdfText.startsWith('%PDF-1.4')).toBe(true);
    expect(pdfText).toContain('/MediaBox [0 0 792.000 612.000]');
    expect(pdfText).toContain('CENTER SCAN POINT');
    expect(pdfText).toContain('TOP #36 \\(32mm\\)');
    expect(pdfText).toContain('TOP #39 \\(32mm\\)');
    expect(pdfText).toContain('VERIFY SCALE: EXACTLY 100 mm \\(3.94 in\\)');
  });

  it('draws every circular and elliptical base outline at exact canonical +X orientation clear of all coaster tags', () => {
    // Full-sheet coaster includes every circular (20..180 mm) and elliptical (40x25..170x105 mm) base guide.
    const fullGuides = getCoasterBaseGuides('full-sheet');
    expect(fullGuides.circles.length).toBe(COASTER_CIRCLE_SPECS.length);
    expect(fullGuides.ellipses.length).toBe(COASTER_ELLIPSE_SPECS.length);

    for (const kind of ['mini', 'terrain', 'full-sheet'] as const) {
      const guides = getCoasterBaseGuides(kind);
      const tags = getScanCoasterTags(kind);
      const html = buildScanCoasterHtml(kind);
      const pdfText = new TextDecoder('latin1').decode(buildScanCoasterTrueScalePdf(kind));

      // Every circle & ellipse must stay completely outside every AprilTag's 10x10 quiet zone.
      for (const tag of tags) {
        const halfQuietMm = ((tag.blackSizeM * 1000) * TAG36H11_TOTAL_CELLS) / TAG36H11_BLACK_CELLS * 0.5;
        const tx = tag.xM * 1000;
        const ty = tag.yM * 1000;
        const nearestX = Math.max(0, Math.abs(tx) - halfQuietMm);
        const nearestY = Math.max(0, Math.abs(ty) - halfQuietMm);
        const minClearDist = Math.hypot(nearestX, nearestY);

        for (const c of guides.circles) {
          expect(c.radiusMm).toBeLessThan(minClearDist - 2);
          // Exact 1:1 millimeter radius in HTML SVG and matching label in PDF.
          expect(html).toContain(`r="${c.radiusMm.toFixed(2)}"`);
          expect(pdfText).toContain(`(${c.label}) Tj`);
        }

        for (const e of guides.ellipses) {
          // Canonical AR of War orientation: Length along horizontal X (rx > ry), Width along vertical Y.
          expect(e.rxMm).toBeGreaterThan(e.ryMm);
          // Verify the quiet-zone nearest corner lies strictly outside the ellipse: (x/rx)^2 + (y/ry)^2 > 1.
          const ellipseNorm = (nearestX / e.rxMm) ** 2 + (nearestY / e.ryMm) ** 2;
          expect(ellipseNorm).toBeGreaterThan(1.08);
          expect(html).toContain(`rx="${e.rxMm.toFixed(2)}" ry="${e.ryMm.toFixed(2)}"`);
          expect(html).toContain(`>${e.label}</text>`);
          expect(pdfText).toContain(`(${e.pdfLabel}) Tj`);
        }
      }

      // Every coaster printout displays the +X FRONT orientation cue.
      expect(html).toContain('(+X)');
      expect(pdfText).toContain('\\(+X\\)');

      // Verify no two base size labels collide (minimum center-to-center spacing >= 4.2 mm).
      const allLabels = [
        ...guides.circles.map((c) => ({ x: c.labelOffsetXMm, y: c.labelOffsetYMm, text: c.label })),
        ...guides.ellipses.map((e) => ({ x: e.labelOffsetXMm, y: e.labelOffsetYMm, text: e.label })),
      ];
      for (let i = 0; i < allLabels.length; i++) {
        for (let j = i + 1; j < allLabels.length; j++) {
          const d = Math.hypot(allLabels[i].x - allLabels[j].x, allLabels[i].y - allLabels[j].y);
          expect(d, `${kind}: ${allLabels[i].text} vs ${allLabels[j].text}`).toBeGreaterThanOrEqual(4.2);
        }
      }
    }
  });

  it('reconstructs a 130 mm base Onager-sized walker on the full-sheet coaster scanned as a mini', async () => {
    const coasterTags = getScanCoasterTags('full-sheet');
    const W = 280;
    const H = 360;
    const K = estimateCameraIntrinsics(W, H, 60);

    // 130 mm Martian-red base (r = 65 mm) + 136 mm leg span + 102 mm orange hull on full US Letter sheet.
    const views: OrbitScanView[] = [];
    for (let k = 0; k < 12; k++) {
      const azDeg = k * 30;
      const az = (azDeg * Math.PI) / 180;
      const elev = (38 * Math.PI) / 180;
      const dist = 0.48;
      const eye: [number, number, number] = [
        Math.cos(az) * Math.cos(elev) * dist,
        Math.sin(az) * Math.cos(elev) * dist,
        0.045 + Math.sin(elev) * dist,
      ];
      const pose = lookAtBoardPose(eye, [0, 0, 0.045]);

      const rgba = new Uint8ClampedArray(W * H * 4);
      for (let v = 0; v < H; v++) {
        for (let u = 0; u < W; u++) {
          let r = 132, g = 86, b = 62; // wood table
          if (v < H * 0.16) {
            r = 210; g = 205; b = 198; // distant wall/tablecloth
          }
          const pt = unprojectPixelToPlaneZ(pose, K, u + 0.5, v + 0.5, 0);
          if (pt) {
            const [wx, wy] = pt;
            if (Math.abs(wx) <= 0.1397 && Math.abs(wy) <= 0.108) {
              r = 236; g = 234; b = 230; // full-sheet US Letter paper
              if (Math.hypot(wx, wy) < 0.088 && wx * Math.cos(az) + wy * Math.sin(az) < 0.01) {
                r = 166; g = 162; b = 158; // cast shadow on paper
              }
            }
            for (const tag of coasterTags) {
              if (Math.abs(wx - tag.xM) <= 0.02 && Math.abs(wy - tag.yM) <= 0.02) {
                r = 244; g = 244; b = 242;
                if (Math.abs(wx - tag.xM) <= 0.016 && Math.abs(wy - tag.yM) <= 0.016) {
                  r = 18; g = 18; b = 20;
                }
              }
            }
          }
          const idx = (v * W + u) * 4;
          rgba[idx] = r; rgba[idx + 1] = g; rgba[idx + 2] = b; rgba[idx + 3] = 255;
        }
      }

      const splat = (wx: number, wy: number, wz: number, cr: number, cg: number, cb: number) => {
        const p = projectBoardPoint(pose, K, [wx, wy, wz]);
        const px = Math.round(p.u), py = Math.round(p.v);
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nx = px + dx, ny = py + dy;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
              const idx = (ny * W + nx) * 4;
              rgba[idx] = cr; rgba[idx + 1] = cg; rgba[idx + 2] = cb;
            }
          }
        }
      };

      // 130 mm Martian base (z = 2..8 mm) + 4 splayed black legs + orange hull (z = 42..102 mm)
      for (let z = 0.002; z <= 0.008; z += 0.003) {
        for (let x = -0.065; x <= 0.065; x += 0.005) {
          for (let y = -0.065; y <= 0.065; y += 0.005) {
            if (x * x + y * y <= 0.065 * 0.065) {
              splat(x, y, z, 148, 62, 42);
            }
          }
        }
      }
      for (let t = 0; t <= 1; t += 0.08) {
        const rad = 0.068 * (1 - t) + 0.025 * t;
        const wz = 0.006 * (1 - t) + 0.048 * t;
        for (const a of [Math.PI * 0.25, Math.PI * 0.75, Math.PI * 1.25, Math.PI * 1.75]) {
          for (let dr = -0.006; dr <= 0.006; dr += 0.004) {
            splat(Math.cos(a) * (rad + dr), Math.sin(a) * (rad + dr), wz, 28, 28, 32);
          }
        }
      }
      for (let z = 0.044; z <= 0.102; z += 0.004) {
        const rx = 0.038;
        const ry = 0.032;
        for (let x = -rx; x <= rx; x += 0.005) {
          for (let y = -ry; y <= ry; y += 0.005) {
            if ((x / rx) ** 2 + (y / ry) ** 2 <= 1.0) {
              splat(x, y, z, 224, 98, 40);
            }
          }
        }
      }

      const detectedTags: DetectedAprilTag[] = coasterTags.map((tag) => {
        const wc = getTagBoardCorners(tag);
        const corners = wc.map((pt) => {
          const p = projectBoardPoint(pose, K, pt);
          return { x: p.u, y: p.v };
        }) as DetectedAprilTag['corners'];
        return { id: tag.id, corners, center: { x: 0, y: 0 }, hamming: 0, decisionMargin: 90 };
      });

      views.push({ azimuthDeg: azDeg, elevationDeg: 38, width: W, height: H, rgba, intrinsics: K, pose, detectedTags });
    }

    const res = await runOrbitScanReconstruction(
      views,
      getNominalCoasterScanVolume('full-sheet', 'mini'),
      'mini',
      'onager-dunecrawler',
      { tagSpecs: coasterTags, collectDiagnostics: true },
    );

    const maxHorizMm = Math.max(res.meshData.sizeM[0], res.meshData.sizeM[1]) * 1000;
    const heightMm = res.meshData.sizeM[2] * 1000;
    expect(maxHorizMm).toBeGreaterThan(118);
    expect(maxHorizMm).toBeLessThan(154);
    expect(heightMm).toBeGreaterThan(86);
    expect(heightMm).toBeLessThan(118);
    for (let k = 0; k < 12; k++) {
      expect(res.diagnostics!.views[k].maskRle.fgFraction).toBeLessThan(0.25);
    }
  });
});

describe('Model library rename, delete, and GLB orphan cleanup', () => {
  it('renames and deletes unit and terrain models while tracking orphaned GLB hashes', () => {
    const state: SiteState = {
      siteId: 'site-1',
      siteName: 'Table 1',
      colorHex: '#3b82f6',
      boardPresetId: 'banner-24x48',
      assets: [
        {
          id: 'a1',
          name: 'Scanned Mini 1',
          faction: 'Camera Scan',
          baseId: 'round-32',
          heightM: 0.04,
          colorHex: '#3b82f6',
          silhouette: 'custom-glb',
          glbHash: 'hash-mini-1',
        },
        {
          id: 'a2',
          name: 'Shared Scan Copy',
          faction: 'Camera Scan',
          baseId: 'round-32',
          heightM: 0.04,
          colorHex: '#3b82f6',
          silhouette: 'custom-glb',
          glbHash: 'hash-shared',
        },
      ],
      units: [
        {
          id: 'u1',
          siteId: 'site-1',
          assetId: 'a1',
          label: 'Scanned Mini 1',
          xM: 0.1,
          yM: 0.1,
          zM: 0,
          yawRad: 0,
          baseId: 'round-32',
          heightM: 0.04,
          colorHex: '#3b82f6',
          silhouette: 'custom-glb',
          glbHash: 'hash-mini-1',
          confidence: 1,
        },
      ],
      terrain: [
        {
          id: 't1',
          siteId: 'site-1',
          name: 'Scanned Ruin 1',
          xM: 0.2,
          yM: 0.2,
          zM: 0,
          yawRad: 0,
          widthM: 0.12,
          depthM: 0.1,
          heightM: 0.11,
          glbHash: 'hash-shared',
          kind: 'custom-glb',
          supportPlanes: [],
        },
      ],
      updatedAt: 1,
    };

    expect(renameUnitAsset(state, 'a1', 'Captain Titus')).toBe(true);
    expect(state.assets[0].name).toBe('Captain Titus');
    expect(state.units[0].label).toBe('Captain Titus');

    // Deleting a1 removes placed instance u1 and returns orphaned hash-mini-1.
    const del1 = deleteUnitAsset(state, 'a1');
    expect(del1.removed).toBe(true);
    expect(del1.orphanedGlbHash).toBe('hash-mini-1');
    expect(state.units.length).toBe(0);

    // Deleting terrain t1 does NOT orphan hash-shared while asset a2 still uses it!
    expect(renameTerrainPiece(state, 't1', 'Gothic Corner')).toBe(true);
    expect(state.terrain[0].name).toBe('Gothic Corner');
    const delT = deleteTerrainPiece(state, 't1');
    expect(delT.removed).toBe(true);
    expect(delT.orphanedGlbHash).toBeUndefined();

    // Once a2 is also deleted, hash-shared becomes orphaned and safe to reclaim.
    const del2 = deleteUnitAsset(state, 'a2');
    expect(del2.orphanedGlbHash).toBe('hash-shared');
  });

  it('supports no base, arbitrary circle radius mm, arbitrary ellipse L x W mm, and base Z-rotation', () => {
    // 1. No base
    const noneId = buildBaseIdFromConfig({ shape: 'none', radiusMm: 16, ellipseLengthMm: 75, ellipseWidthMm: 42 });
    expect(noneId).toBe('none');
    const noneSpec = getBaseSpec(noneId, 90);
    expect(noneSpec.shape).toBe('none');
    expect(noneSpec.widthM).toBe(0);
    expect(noneSpec.depthM).toBe(0);
    expect(formatBaseSummary(noneId, 90)).toBe('No base');

    // 2. Arbitrary circle radius in mm (e.g. r = 22.5 mm -> 45 mm diameter)
    const circleId = buildBaseIdFromConfig({ shape: 'round', radiusMm: 22.5, ellipseLengthMm: 75, ellipseWidthMm: 42 });
    expect(circleId).toBe('circle-r22.5');
    const circleSpec = getBaseSpec(circleId, 45);
    expect(circleSpec.shape).toBe('round');
    expect(circleSpec.widthM).toBeCloseTo(0.045, 5);
    expect(circleSpec.depthM).toBeCloseTo(0.045, 5);
    expect(parseBaseConfig(circleId, 45)).toMatchObject({ shape: 'round', radiusMm: 22.5, rotationDeg: 45 });

    // 3. Arbitrary ellipse L x W in mm + rotation
    const ellipseId = buildBaseIdFromConfig({ shape: 'oval', radiusMm: 16, ellipseLengthMm: 120, ellipseWidthMm: 65 });
    expect(ellipseId).toBe('ellipse-120x65');
    const ellipseSpec = getBaseSpec(ellipseId, 135);
    expect(ellipseSpec.shape).toBe('oval');
    expect(ellipseSpec.widthM).toBeCloseTo(0.12, 5);
    expect(ellipseSpec.depthM).toBeCloseTo(0.065, 5);
    expect(ellipseSpec.rotationDeg).toBe(135);
    expect(formatBaseSummary(ellipseId, 135)).toBe('Ellipse 120×65 mm · 135°');

    // 4. Legacy preset compatibility (32 mm round -> r = 16 mm)
    expect(parseBaseConfig('round-32', 0)).toMatchObject({ shape: 'round', radiusMm: 16, rotationDeg: 0 });

    // 5. Effective footprint works cleanly even with No Base
    const fp = getEffectiveFootprintM({ baseId: 'none', heightM: 0.04, footprintWidthM: 0.036, footprintDepthM: 0.028 });
    expect(fp.widthM).toBeCloseTo(0.036, 5);
    expect(fp.depthM).toBeCloseTo(0.028, 5);

    // 6. Three.js createUnitObject omits base mesh for 'none' and rotates 'unit-base' purely around Z for ellipses
    const baseUnit: PlacedUnit = {
      id: 'u-test',
      siteId: 's1',
      assetId: 'a-test',
      label: 'Outrider',
      xM: 0,
      yM: 0,
      zM: 0,
      yawRad: 0,
      baseId: 'none',
      baseRotationDeg: 0,
      heightM: 0.05,
      footprintWidthM: 0.04,
      footprintDepthM: 0.03,
      colorHex: '#3b82f6',
      silhouette: 'marine',
      confidence: 1,
    };
    const noBaseObj = createUnitObject(baseUnit, 'solid', true, true, null);
    expect(noBaseObj.getObjectByName('unit-base')).toBeUndefined();

    const rotEllipseObj = createUnitObject(
      { ...baseUnit, baseId: ellipseId, baseRotationDeg: 90 },
      'solid',
      false,
      false,
      null,
    );
    const baseGroup = rotEllipseObj.getObjectByName('unit-base');
    expect(baseGroup).toBeDefined();
    expect(baseGroup!.rotation.z).toBeCloseTo(Math.PI / 2, 5);
    expect(baseGroup!.rotation.x).toBe(0);
    expect(baseGroup!.rotation.y).toBe(0);

    // 7. updateUnitAsset updates both library asset and placed units on board
    const state: SiteState = {
      siteId: 's1',
      siteName: 'Table',
      colorHex: '#3b82f6',
      boardPresetId: 'banner-24x48',
      assets: [
        {
          id: 'a-test',
          name: 'Scanned Mini 1',
          faction: 'Camera Scan',
          baseId: 'none',
          heightM: 0.05,
          colorHex: '#3b82f6',
          silhouette: 'custom-glb',
        },
      ],
      units: [{ ...baseUnit }],
      terrain: [],
      updatedAt: 1,
    };
    expect(updateUnitAsset(state, 'a-test', { name: 'Biker Captain', baseId: ellipseId, baseRotationDeg: 120 })).toBe(true);
    expect(state.assets[0].name).toBe('Biker Captain');
    expect(state.assets[0].baseId).toBe(ellipseId);
    expect(state.assets[0].baseRotationDeg).toBe(120);
    expect(state.units[0].baseId).toBe(ellipseId);
    expect(state.units[0].baseRotationDeg).toBe(120);

    // Switching back to 'none' resets baseRotationDeg to 0.
    expect(updateUnitAsset(state, 'a-test', { baseId: 'none', baseRotationDeg: 45 })).toBe(true);
    expect(state.assets[0].baseRotationDeg).toBe(0);
    expect(state.units[0].baseRotationDeg).toBe(0);
  });
});

describe('Background scan queue, pure-math support planes, and wake-lock lifecycle', () => {
  it('extracts elevated horizontal support planes from raw mesh data without Three.js', () => {
    // Two upward-facing triangles forming a 60 x 60 mm 2nd-story floor at z = 65 mm.
    const positions = new Float32Array([
      -0.03, -0.03, 0.065,
      0.03, -0.03, 0.065,
      0.03, 0.03, 0.065,
      -0.03, 0.03, 0.065,
    ]);
    const indices = new Uint32Array([0, 1, 2, 0, 2, 3]);
    const planes = extractSupportPlanesFromMeshData(
      {
        positions,
        normals: new Float32Array(positions.length),
        colors: new Float32Array(positions.length),
        indices,
        sizeM: [0.06, 0.06, 0.065],
        vertexCount: 4,
        triangleCount: 2,
        occupiedVoxels: 4,
      },
      'ruin',
    );
    expect(planes.length).toBe(1);
    expect(planes[0].zM).toBeCloseTo(0.065, 4);
    expect(planes[0].maxXM - planes[0].minXM).toBeCloseTo(0.06, 4);
  });

  it('queues multiple scans back-to-back in FIFO order and preserves custom base metadata', async () => {
    const W = 120;
    const H = 96;
    const K = estimateCameraIntrinsics(W, H, 50);
    const volume: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.03, heightM: 0.05 };

    const makeViews = (): OrbitScanView[] => {
      const views: OrbitScanView[] = [];
      for (let k = 0; k < 6; k++) {
        const az = (k * Math.PI) / 3;
        const eye: [number, number, number] = [Math.cos(az) * 0.16, Math.sin(az) * 0.16, 0.11];
        const pose = lookAtBoardPose(eye, [0, 0, 0.02]);
        const rgba = new Uint8ClampedArray(W * H * 4);
        for (let i = 0; i < rgba.length; i += 4) {
          rgba[i] = 242;
          rgba[i + 1] = 242;
          rgba[i + 2] = 242;
          rgba[i + 3] = 255;
        }
        // Bright red pillar in center (radius 14 mm, height 35 mm).
        for (let z = 0.002; z <= 0.035; z += 0.003) {
          for (let r = 0; r <= 0.014; r += 0.0035) {
            for (let a = 0; a < 12; a++) {
              const th = (2 * Math.PI * a) / 12;
              const p = projectBoardPoint(pose, K, [Math.cos(th) * r, Math.sin(th) * r, z]);
              const px = Math.round(p.u);
              const py = Math.round(p.v);
              for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                  const nx = px + dx;
                  const ny = py + dy;
                  if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                    const idx = (ny * W + nx) * 4;
                    rgba[idx] = 220;
                    rgba[idx + 1] = 40;
                    rgba[idx + 2] = 40;
                  }
                }
              }
            }
          }
        }
        views.push({ azimuthDeg: k * 60, elevationDeg: 32, width: W, height: H, rgba, intrinsics: K, pose });
      }
      return views;
    };

    const done: ScanWorkerSuccess[] = [];
    const errors: string[] = [];
    let resolveBoth!: () => void;
    const bothDone = new Promise<void>((r) => {
      resolveBoth = r;
    });

    const queue = new BackgroundScanQueue({
      onQueueChanged: () => {},
      onJobDone: (res) => {
        done.push(res);
        if (done.length === 2) resolveBoth();
      },
      onJobError: (_id, _name, msg) => errors.push(msg),
    });

    queue.enqueue({
      jobId: 'j1',
      kind: 'mini',
      name: 'First Mini',
      baseId: 'none',
      baseRotationDeg: 0,
      usingCoaster: true,
      volume,
      tagSpecs: getScanCoasterTags('mini'),
      views: makeViews(),
    });
    queue.enqueue({
      jobId: 'j2',
      kind: 'mini',
      name: 'Second Mini',
      baseId: 'ellipse-75x42',
      baseRotationDeg: 90,
      usingCoaster: true,
      volume,
      tagSpecs: getScanCoasterTags('mini'),
      views: makeViews(),
    });

    await bothDone;
    expect(errors).toEqual([]);
    expect(done.map((d) => d.name)).toEqual(['First Mini', 'Second Mini']);
    expect(done[0].baseId).toBe('none');
    expect(done[1].baseId).toBe('ellipse-75x42');
    expect(done[1].baseRotationDeg).toBe(90);
    expect(new DataView(done[0].glbBuffer).getUint32(0, true)).toBe(0x46546c67);
    expect(new DataView(done[1].glbBuffer).getUint32(0, true)).toBe(0x46546c67);
    expect(queue.pendingCount).toBe(0);
    queue.dispose();
  });

  it('acquires Screen Wake Lock while visible and triggers onHidden when app is backgrounded', async () => {
    const docListeners = new Map<string, Set<() => void>>();
    const winListeners = new Map<string, Set<() => void>>();
    let visibilityState: 'visible' | 'hidden' = 'visible';
    let wakeRequests = 0;
    let wakeReleases = 0;

    const origDocument = (globalThis as Record<string, unknown>).document;
    const origWindow = (globalThis as Record<string, unknown>).window;
    const origNavigator = (globalThis as Record<string, unknown>).navigator;

    Object.defineProperty(globalThis, 'document', {
      configurable: true,
      value: {
        get visibilityState() {
          return visibilityState;
        },
        addEventListener: (ev: string, fn: () => void) => {
          if (!docListeners.has(ev)) docListeners.set(ev, new Set());
          docListeners.get(ev)!.add(fn);
        },
        removeEventListener: (ev: string, fn: () => void) => {
          docListeners.get(ev)?.delete(fn);
        },
      },
    });

    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      value: {
        addEventListener: (ev: string, fn: () => void) => {
          if (!winListeners.has(ev)) winListeners.set(ev, new Set());
          winListeners.get(ev)!.add(fn);
        },
        removeEventListener: (ev: string, fn: () => void) => {
          winListeners.get(ev)?.delete(fn);
        },
      },
    });

    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        wakeLock: {
          request: async () => {
            wakeRequests++;
            const sentinel = {
              released: false,
              release: async () => {
                if (!sentinel.released) {
                  sentinel.released = true;
                  wakeReleases++;
                }
              },
              addEventListener: () => {},
            };
            return sentinel;
          },
        },
      },
    });

    try {
      let hiddenCount = 0;
      let visibleCount = 0;
      const wakeStates: boolean[] = [];

      const lifecycle = new AppPowerLifecycle({
        onWakeLockChanged: (active) => wakeStates.push(active),
        onHidden: () => hiddenCount++,
        onVisible: () => visibleCount++,
      });

      lifecycle.start();
      await Promise.resolve();
      expect(wakeRequests).toBe(1);
      expect(lifecycle.isWakeLockActive).toBe(true);
      expect(wakeStates.at(-1)).toBe(true);

      // Background the app -> must release wake lock and trigger onHidden immediately!
      visibilityState = 'hidden';
      for (const fn of docListeners.get('visibilitychange') ?? []) fn();
      await Promise.resolve();
      expect(hiddenCount).toBe(1);
      expect(wakeReleases).toBe(1);
      expect(lifecycle.isWakeLockActive).toBe(false);

      // Return to foreground -> must re-acquire wake lock and trigger onVisible!
      visibilityState = 'visible';
      for (const fn of docListeners.get('visibilitychange') ?? []) fn();
      await Promise.resolve();
      expect(visibleCount).toBe(1);
      expect(wakeRequests).toBe(2);
      expect(lifecycle.isWakeLockActive).toBe(true);

      lifecycle.dispose();
    } finally {
      Object.defineProperty(globalThis, 'document', { configurable: true, value: origDocument });
      Object.defineProperty(globalThis, 'window', { configurable: true, value: origWindow });
      Object.defineProperty(globalThis, 'navigator', { configurable: true, value: origNavigator });
    }
  });

  it('losslessly RLE-encodes foreground masks and exports full scan diagnostics on both success and failure', async () => {
    // 1. Exact pixel-for-pixel RLE round-trip
    const w = 16;
    const h = 10;
    const mask = new Uint8Array(w * h);
    for (let y = 2; y <= 7; y++) {
      for (let x = 4; x <= 11; x++) {
        mask[y * w + x] = 1;
      }
    }
    const rle = encodeBinaryMaskRle(mask, w, h);
    expect(rle.fgPixels).toBe(6 * 8);
    expect(rle.bbox).toEqual([4, 2, 11, 7]);
    expect(Array.from(decodeBinaryMaskRle(rle))).toEqual(Array.from(mask));

    // 2. End-to-end recorder + BackgroundScanQueue (success + failed empty scan both keep diagnostics!)
    const recorder = new DebugSessionRecorder();
    expect(recorder.enabled).toBe(false);
    recorder.recordEvent('ignored', 'Should not record while disabled');
    expect(recorder.eventCount).toBe(0);

    recorder.setEnabled(true);
    const W = 100;
    const H = 80;
    const K = estimateCameraIntrinsics(W, H, 50);
    const volume: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.03, heightM: 0.05 };

    const makeViews = (withObject: boolean): OrbitScanView[] => {
      const views: OrbitScanView[] = [];
      for (let k = 0; k < 5; k++) {
        const az = (2 * Math.PI * k) / 5;
        const eye: [number, number, number] = [Math.cos(az) * 0.16, Math.sin(az) * 0.16, 0.11];
        const pose = lookAtBoardPose(eye, [0, 0, 0.02]);
        const rgba = new Uint8ClampedArray(W * H * 4);
        for (let i = 0; i < rgba.length; i += 4) {
          rgba[i] = 240;
          rgba[i + 1] = 240;
          rgba[i + 2] = 240;
          rgba[i + 3] = 255;
        }
        if (withObject) {
          for (let z = 0.002; z <= 0.035; z += 0.003) {
            for (let r = 0; r <= 0.014; r += 0.0035) {
              for (let a = 0; a < 10; a++) {
                const th = (2 * Math.PI * a) / 10;
                const p = projectBoardPoint(pose, K, [Math.cos(th) * r, Math.sin(th) * r, z]);
                const px = Math.round(p.u);
                const py = Math.round(p.v);
                for (let dy = -1; dy <= 1; dy++) {
                  for (let dx = -1; dx <= 1; dx++) {
                    const nx = px + dx;
                    const ny = py + dy;
                    if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                      const idx = (ny * W + nx) * 4;
                      rgba[idx] = 35;
                      rgba[idx + 1] = 95;
                      rgba[idx + 2] = 225;
                    }
                  }
                }
              }
            }
          }
        }
        views.push({ azimuthDeg: k * 72, elevationDeg: 32, width: W, height: H, rgba, intrinsics: K, pose });
      }
      return views;
    };

    let finished = 0;
    let resolveAll!: () => void;
    const allDone = new Promise<void>((r) => {
      resolveAll = r;
    });

    const queue = new BackgroundScanQueue({
      onQueueChanged: () => {},
      onJobDone: (res) => {
        recorder.recordScanResult(res.jobId, res);
        if (++finished === 2) resolveAll();
      },
      onJobError: (jobId, _name, msg, diagnostics) => {
        recorder.recordScanError(jobId, msg, diagnostics);
        if (++finished === 2) resolveAll();
      },
    });

    const goodViews = makeViews(true);
    const badViews = makeViews(false);
    const tagSpecs = getScanCoasterTags('mini');

    recorder.recordScanQueued({
      jobId: 'dbg-good',
      kind: 'mini',
      name: 'Good Mini',
      baseId: 'none',
      baseRotationDeg: 0,
      usingCoaster: true,
      volume,
      tagSpecs,
      views: goodViews,
    });
    queue.enqueue({
      jobId: 'dbg-good',
      kind: 'mini',
      name: 'Good Mini',
      baseId: 'none',
      baseRotationDeg: 0,
      usingCoaster: true,
      volume,
      tagSpecs,
      views: goodViews,
      collectDiagnostics: true,
    });

    recorder.recordScanQueued({
      jobId: 'dbg-bad',
      kind: 'mini',
      name: 'Blank Failed Scan',
      baseId: 'none',
      baseRotationDeg: 0,
      usingCoaster: true,
      volume,
      tagSpecs,
      views: badViews,
    });
    queue.enqueue({
      jobId: 'dbg-bad',
      kind: 'mini',
      name: 'Blank Failed Scan',
      baseId: 'none',
      baseRotationDeg: 0,
      usingCoaster: true,
      volume,
      tagSpecs,
      views: badViews,
      collectDiagnostics: true,
    });

    await allDone;
    queue.dispose();

    const exported = recorder.exportJson({
      userAgent: 'Vitest',
      viewportW: 390,
      viewportH: 844,
      devicePixelRatio: 3,
      viewMode: 'ar',
      boardPresetId: 'banner-24x48',
      verticalFovDeg: 60,
      webGpuSupported: true,
      cameraVideoW: 1280,
      cameraVideoH: 720,
      assetCount: 1,
      terrainCount: 0,
      unitCount: 1,
    });

    expect(exported.filename).toMatch(/^ar-of-war-debug-.*\.json$/);
    expect(exported.scanCount).toBe(2);
    expect(exported.viewCount).toBe(10);

    const parsed = JSON.parse(exported.json) as DebugExportBundle;
    expect(parsed.schemaVersion).toBe('ar-of-war-debug-v1');
    expect(parsed.scans[0].status).toBe('done');
    expect(parsed.scans[0].result!.glbBase64.length).toBeGreaterThan(100);
    expect(parsed.scans[0].diagnostics!.views.length).toBe(5);
    expect(parsed.scans[0].diagnostics!.views[0].maskRle.fgPixels).toBeGreaterThan(20);

    // Even the failed blank scan retains full per-view calibrated poses & RLE masks for offline diagnosis!
    expect(parsed.scans[1].status).toBe('error');
    expect(parsed.scans[1].error).toContain('Could not isolate');
    expect(parsed.scans[1].diagnostics).toBeDefined();
    expect(parsed.scans[1].diagnostics!.views.length).toBe(5);
    expect(parsed.scans[1].diagnostics!.views[0].maskRle.fgPixels).toBe(0);
  });

  it('exposes in-progress and queued jobs via getJobs() and falls back to main thread on worker.onerror without losing pixels', async () => {
    const volume: ScanVolume = { centerXM: 0, centerYM: 0, baseZM: 0, radiusM: 0.04, heightM: 0.07 };
    const W = 96;
    const H = 96;
    const K = estimateCameraIntrinsics(W, H, 54);
    const makeGoodViews = (): OrbitScanView[] => {
      const views: OrbitScanView[] = [];
      for (let i = 0; i < 6; i++) {
        const az = (i * 2 * Math.PI) / 6;
        const eye: [number, number, number] = [Math.cos(az) * 0.16, Math.sin(az) * 0.16, 0.11];
        const pose = lookAtBoardPose(eye, [0, 0, 0.02]);
        const rgba = new Uint8ClampedArray(W * H * 4);
        for (let p = 0; p < rgba.length; p += 4) {
          rgba[p] = 240;
          rgba[p + 1] = 240;
          rgba[p + 2] = 240;
          rgba[p + 3] = 255;
        }
        for (let z = 0.002; z <= 0.036; z += 0.003) {
          for (let r = 0; r <= 0.014; r += 0.0035) {
            for (let a = 0; a < 10; a++) {
              const th = (2 * Math.PI * a) / 10;
              const pt = projectBoardPoint(pose, K, [Math.cos(th) * r, Math.sin(th) * r, z]);
              const px = Math.round(pt.u);
              const py = Math.round(pt.v);
              for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                  const nx = px + dx;
                  const ny = py + dy;
                  if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                    const idx = (ny * W + nx) * 4;
                    rgba[idx] = 210;
                    rgba[idx + 1] = 45;
                    rgba[idx + 2] = 45;
                  }
                }
              }
            }
          }
        }
        views.push({
          azimuthDeg: i * 60,
          elevationDeg: 32,
          width: W,
          height: H,
          rgba,
          intrinsics: K,
          pose,
        });
      }
      return views;
    };

    const fallbacks: string[] = [];
    const errors: string[] = [];
    const results: ScanWorkerSuccess[] = [];
    const snapshots: Array<{ name: string; state: 'building' | 'queued'; viewCount: number }[]> = [];

    let terminated = false;
    let resolveDone!: () => void;
    const donePromise = new Promise<void>((r) => {
      resolveDone = r;
    });

    const queue = new BackgroundScanQueue(
      {
        onQueueChanged: () => {
          snapshots.push(queue.getJobs().map((j) => ({ name: j.name, state: j.state, viewCount: j.viewCount })));
        },
        onFallback: (_id, name, reason) => {
          fallbacks.push(`${name}:${reason}`);
        },
        onJobError: (_id, name, msg) => {
          errors.push(`${name}:${msg}`);
          resolveDone();
        },
        onJobDone: (res) => {
          results.push(res);
          if (results.length === 2) resolveDone();
        },
      },
      {
        createWorker: () => {
          const fakeWorker = {
            onmessage: null as ((ev: MessageEvent) => void) | null,
            onerror: null as ((ev: ErrorEvent) => void) | null,
            postMessage: () => {
              // Simulate a stale hashed chunk 404 or worker failure firing asynchronously after transfer.
              setTimeout(() => {
                fakeWorker.onerror?.({ message: '' } as ErrorEvent);
              }, 10);
            },
            terminate: () => {
              terminated = true;
            },
          };
          return fakeWorker as unknown as Worker;
        },
      },
    );

    queue.enqueue({
      jobId: 'fallback-1',
      kind: 'mini',
      name: 'Fallback Marine',
      baseId: 'round-32',
      baseRotationDeg: 0,
      usingCoaster: false,
      volume,
      tagSpecs: [],
      views: makeGoodViews(),
    });
    queue.enqueue({
      jobId: 'fallback-2',
      kind: 'terrain',
      name: 'Fallback Ruin',
      baseId: 'none',
      baseRotationDeg: 0,
      usingCoaster: false,
      volume,
      tagSpecs: [],
      views: makeGoodViews(),
    });

    await donePromise;
    queue.dispose();

    expect(terminated).toBe(true);
    expect(errors).toEqual([]);
    expect(fallbacks.length).toBe(1);
    expect(results.map((r) => r.name)).toEqual(['Fallback Marine', 'Fallback Ruin']);
    expect(snapshots.some((s) => s.length === 2 && s[0].state === 'building' && s[1].state === 'queued')).toBe(true);
    expect(queue.getJobs()).toEqual([]);
  });

  it('removes a single placed unit without deleting its model template, and removes placed terrain cleanly', () => {
    const state: SiteState = {
      siteId: 's1',
      siteName: 'Site 1',
      colorHex: '#3b82f6',
      boardPresetId: 'banner-24x48',
      updatedAt: 1,
      assets: [
        {
          id: 'asset-scan-1',
          name: 'Intercessor',
          faction: 'Camera Scan',
          baseId: 'round-32',
          baseRotationDeg: 0,
          heightM: 0.04,
          colorHex: '#3b82f6',
          silhouette: 'custom-glb',
          glbHash: 'hash-u1',
        },
      ],
      units: [
        {
          id: 'u1',
          siteId: 's1',
          assetId: 'asset-scan-1',
          label: 'Intercessor',
          xM: 0.2,
          yM: 0.2,
          zM: 0,
          yawRad: 0,
          baseId: 'round-32',
          heightM: 0.04,
          colorHex: '#3b82f6',
          silhouette: 'custom-glb',
          glbHash: 'hash-u1',
          confidence: 1,
        },
        {
          id: 'u2',
          siteId: 's1',
          assetId: 'asset-scan-1',
          label: 'Intercessor',
          xM: 0.3,
          yM: 0.2,
          zM: 0,
          yawRad: 0,
          baseId: 'round-32',
          heightM: 0.04,
          colorHex: '#3b82f6',
          silhouette: 'custom-glb',
          glbHash: 'hash-u1',
          confidence: 1,
        },
      ],
      terrain: [
        {
          id: 't1',
          siteId: 's1',
          name: 'Scanned Ruin',
          xM: 0.4,
          yM: 0.4,
          zM: 0,
          yawRad: 0,
          widthM: 0.12,
          depthM: 0.12,
          heightM: 0.1,
          kind: 'custom-glb',
          glbHash: 'hash-t1',
          supportPlanes: [],
        },
      ],
    };

    const rmUnit = removeBoardPiece(state, { kind: 'unit', id: 'u1' });
    expect(rmUnit).toEqual({ removed: true });
    expect(state.units.map((u) => u.id)).toEqual(['u2']);
    // Asset template remains available in Models library even if all instances are later removed from the board.
    expect(removePlacedUnit(state, 'u2')).toBe(true);
    expect(state.units).toEqual([]);
    expect(state.assets.length).toBe(1);

    const rmTerrain = removeBoardPiece(state, { kind: 'terrain', id: 't1' });
    expect(rmTerrain).toEqual({ removed: true, orphanedGlbHash: 'hash-t1' });
    expect(state.terrain).toEqual([]);
  });

  it('localizes a miniature placed near grid tag #0 on banner-24x48 over a light patterned rug without baseline', () => {
    const preset = getBoardPreset('banner-24x48');
    const tag0 = preset.tags[0];
    const W = 180;
    const H = 135;
    const K = estimateCameraIntrinsics(W, H, 56);

    // Mini positioned near Tag #0 (inside the margin where old playOffsetXM = 127mm previously skipped!).
    const miniGt = { xM: 0.095, yM: 0.145, zM: 0, radiusM: 0.016, heightM: 0.044 };
    const lookTarget: [number, number, number] = [0.085, 0.125, 0.015];
    const bitGrid = getTag36h11Bits(tag0.id);
    const cellM = tag0.blackSizeM / TAG36H11_BLACK_CELLS;
    const halfTotal = (cellM * TAG36H11_TOTAL_CELLS) / 2;

    const frames: BinaryMaskFrame[] = [];
    for (let k = 0; k < 6; k++) {
      const az = -Math.PI * 0.72 + (Math.PI * 0.52 * k) / 5;
      const eye: [number, number, number] = [
        lookTarget[0] + Math.cos(az) * 0.28,
        lookTarget[1] + Math.sin(az) * 0.28,
        0.24,
      ];
      const pose = lookAtBoardPose(eye, lookTarget);
      const rgba = new Uint8ClampedArray(W * H * 4);

      for (let v = 0; v < H; v++) {
        for (let u = 0; u < W; u++) {
          const idx = (v * W + u) * 4;
          const pt = unprojectPixelToPlaneZ(pose, K, u + 0.5, v + 0.5, 0);
          let r = 165, g = 148, b = 124; // warm tan/beige living room rug
          if (pt) {
            const swirl = Math.sin(pt[0] * 110) * Math.cos(pt[1] * 110);
            r = Math.round(166 + swirl * 16);
            g = Math.round(148 + swirl * 14);
            b = Math.round(122 + swirl * 12);

            const dx = pt[0] - tag0.xM;
            const dy = pt[1] - tag0.yM;
            if (Math.abs(dx) <= halfTotal && Math.abs(dy) <= halfTotal) {
              const col = Math.floor((dx + halfTotal) / cellM);
              const row = Math.floor((halfTotal - dy) / cellM);
              const val =
                row === 0 || row === 9 || col === 0 || col === 9
                  ? 246
                  : row === 1 || row === 8 || col === 1 || col === 8
                    ? 14
                    : bitGrid[(row - 2) * 6 + (col - 2)] === 1
                      ? 246
                      : 14;
              r = val;
              g = val;
              b = val;
            }
          }
          rgba[idx] = r;
          rgba[idx + 1] = g;
          rgba[idx + 2] = b;
          rgba[idx + 3] = 255;
        }
      }

      // Render colorful orange-and-dark painted miniature over the rug.
      for (let z = 0; z <= miniGt.heightM; z += 0.0025) {
        for (let rad = 0; rad <= miniGt.radiusM; rad += 0.003) {
          const steps = rad === 0 ? 1 : 14;
          for (let a = 0; a < steps; a++) {
            const th = (2 * Math.PI * a) / steps;
            const p = projectBoardPoint(pose, K, [
              miniGt.xM + Math.cos(th) * rad,
              miniGt.yM + Math.sin(th) * rad,
              miniGt.zM + z,
            ]);
            const px = Math.round(p.u);
            const py = Math.round(p.v);
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                const nx = px + dx;
                const ny = py + dy;
                if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                  const idx = (ny * W + nx) * 4;
                  rgba[idx] = z > 0.015 ? 232 : 44;
                  rgba[idx + 1] = z > 0.015 ? 88 : 42;
                  rgba[idx + 2] = z > 0.015 ? 28 : 48;
                }
              }
            }
          }
        }
      }

      const mask = computeForegroundMaskFromRgba(rgba, W, H, null);
      clearTagQuadsFromMask(mask, W, H, pose, K, preset.tags);
      frames.push({ width: W, height: H, mask, intrinsics: K, pose, rgba });
    }

    const boundsM = computeSweepVisibleFloorBounds(frames, preset);
    // Must include the Anchor Tag #0 region around x = 0.095 m (even though playOffsetXM = 0.127 m!).
    expect(boundsM[0]).toBeLessThan(0.08);
    expect(boundsM[1]).toBeGreaterThan(0.11);

    const found = localizeMinisFromMasks(frames, [], { cellSizeM: 0.005, boundsM });
    expect(found.length).toBe(1);
    const errMm = Math.hypot(found[0].xM - miniGt.xM, found[0].yM - miniGt.yM) * 1000;
    expect(errMm).toBeLessThan(12.0);
  });

  it('relocates only existing placed units without ever adding, removing, or replacing models with defaults', () => {
    const customAsset: UnitAssetMeta = {
      id: 'scan-hash-custom',
      name: 'My Scanned Dreadnought',
      faction: 'Camera Scan',
      baseId: 'round-60',
      baseRotationDeg: 0,
      heightM: 0.068,
      footprintWidthM: 0.06,
      footprintDepthM: 0.06,
      colorHex: '#f97316',
      silhouette: 'custom-glb',
      glbHash: 'hash-custom-glb',
    };
    const scannedUnit: PlacedUnit = {
      id: 'site-scanned-1',
      siteId: 's1',
      assetId: customAsset.id,
      label: customAsset.name,
      xM: 0.889,
      yM: 0.584,
      zM: 0,
      yawRad: 0.2,
      baseId: 'round-60',
      heightM: 0.068,
      footprintWidthM: 0.06,
      footprintDepthM: 0.06,
      colorHex: '#f97316',
      silhouette: 'custom-glb',
      glbHash: 'hash-custom-glb',
      confidence: 1,
    };

    const assetMap = new Map<string, UnitAssetMeta>([
      [customAsset.id, customAsset],
      [
        'intercessor-32',
        {
          id: 'intercessor-32',
          name: 'Intercessor Marine (32mm)',
          faction: 'Astartes',
          baseId: 'round-32',
          heightM: 0.038,
          colorHex: '#3b82f6',
          silhouette: 'marine',
        },
      ],
    ]);

    // 4 clusters found in sweep (e.g. physical Dreadnought near Tag #0 + 3 spurious clusters):
    const detections = [
      {
        xM: 0.092,
        yM: 0.148,
        zM: 0,
        estimatedDiameterM: 0.058,
        estimatedHeightM: 0.066,
        occupancyScore: 0.96,
        supportPlaneId: 'floor-0',
      },
      {
        xM: 0.35,
        yM: 0.22,
        zM: 0,
        estimatedDiameterM: 0.032,
        estimatedHeightM: 0.038,
        occupancyScore: 0.71,
        supportPlaneId: 'floor-0',
      },
      {
        xM: 0.45,
        yM: 0.18,
        zM: 0,
        estimatedDiameterM: 0.034,
        estimatedHeightM: 0.04,
        occupancyScore: 0.68,
        supportPlaneId: 'floor-0',
      },
      {
        xM: 0.62,
        yM: 0.3,
        zM: 0,
        estimatedDiameterM: 0.04,
        estimatedHeightM: 0.036,
        occupancyScore: 0.65,
        supportPlaneId: 'floor-0',
      },
    ];

    // 1. Empty board stays empty (never spawns default models).
    expect(relocatePlacedUnits([], detections, assetMap)).toEqual({ units: [], matchedCount: 0 });

    // 2. Single scanned unit moves to matching physical cluster; extra clusters never spawn new units,
    // and unit retains its scanned identity/assetId/glbHash.
    const resSingle = relocatePlacedUnits([scannedUnit], detections, assetMap);
    expect(resSingle.matchedCount).toBe(1);
    expect(resSingle.units.length).toBe(1);
    expect(resSingle.units[0].id).toBe('site-scanned-1');
    expect(resSingle.units[0].assetId).toBe('scan-hash-custom');
    expect(resSingle.units[0].glbHash).toBe('hash-custom-glb');
    expect(resSingle.units[0].label).toBe('My Scanned Dreadnought');
    expect(resSingle.units[0].xM).toBeCloseTo(0.092, 4);
    expect(resSingle.units[0].yM).toBeCloseTo(0.148, 4);

    // 3. With 2 placed units and 1 detected cluster, unmatched unit stays untouched at its existing position.
    const secondUnit: PlacedUnit = {
      ...scannedUnit,
      id: 'site-other-2',
      xM: 1.1,
      yM: 0.7,
    };
    const resTwo = relocatePlacedUnits([scannedUnit, secondUnit], [detections[0]], assetMap);
    expect(resTwo.matchedCount).toBe(1);
    expect(resTwo.units.length).toBe(2);
    expect(resTwo.units[0].xM).toBeCloseTo(0.092, 4);
    expect(resTwo.units[1].xM).toBeCloseTo(1.1, 4);
    expect(resTwo.units[1].yM).toBeCloseTo(0.7, 4);
  });

  it('normalizes and parses P2P Uint8Array GLB blobs (even with non-zero byteOffset) instead of falling back to placeholders', async () => {
    const { glbBuffer } = await exportScanToGlb(
      {
        positions: new Float32Array([0, 0, 0, 0.03, 0, 0, 0, 0, 0.04]),
        normals: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]),
        colors: new Float32Array([255, 0, 0, 0, 255, 0, 0, 0, 255]),
        indices: new Uint32Array([0, 1, 2]),
        vertexCount: 3,
        triangleCount: 1,
        occupiedVoxels: 1,
        sizeM: [0.03, 0.01, 0.04],
      },
      'peer-test-mini',
    );
    const srcBytes = new Uint8Array(glbBuffer);
    // Simulate Trystero returning a Uint8Array view inside a larger backing buffer.
    const wrapped = new Uint8Array(srcBytes.length + 17);
    wrapped.set(srcBytes, 17);
    const peerUint8View = wrapped.subarray(17);

    const normalized = normalizeGlbArrayBuffer(peerUint8View);
    expect(normalized).toBeInstanceOf(ArrayBuffer);
    expect(normalized.byteLength).toBe(glbBuffer.byteLength);

    const parsed = await parseGlbToBoardObject(peerUint8View);
    expect(parsed.sizeM[2]).toBeGreaterThan(0.03);
    expect(parsed.object.children.length).toBeGreaterThan(0);
    const sig = extractObjectColorSignature(parsed.object);
    expect(sig).toBeDefined();
    expect(sig!.saturatedFrac).toBeGreaterThan(0.5);
  });

  it('localizes a stationary-webcam 105mm miniature to 1 ground cluster without oblique streaking or shadow false positives', () => {
    const preset = getBoardPreset('banner-24x48');
    const W = 420;
    const H = 240;
    const K = estimateCameraIntrinsics(W, H, 60);
    const look = lookAtBoardPose([0.50, -0.57, 0.67], [0.52, 0.25, 0.04]);
    const miniGt = { xM: 0.51, yM: 0.11, zM: 0, radiusM: 0.035, heightM: 0.105 };

    // Build baseline image (neutral patterned rug + dark table shadow cast in rear zone).
    const baseline = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = (y * W + x) * 4;
        const swirl = ((x + y) % 12 < 6 ? 18 : -12);
        baseline[idx] = 148 + swirl;
        baseline[idx + 1] = 148 + swirl;
        baseline[idx + 2] = 142 + swirl;
        baseline[idx + 3] = 255;
      }
    }

    // Current frame: identical rug, plus a 35% darker neutral shadow patch on back rug, plus orange 105mm mini.
    const curr = new Uint8ClampedArray(baseline);
    for (let y = 40; y < 90; y++) {
      for (let x = 220; x < 310; x++) {
        const idx = (y * W + x) * 4;
        curr[idx] = Math.round(curr[idx] * 0.64);
        curr[idx + 1] = Math.round(curr[idx + 1] * 0.64);
        curr[idx + 2] = Math.round(curr[idx + 2] * 0.64);
      }
    }
    for (let z = 0; z <= miniGt.heightM; z += 0.0025) {
      for (let rad = 0; rad <= miniGt.radiusM; rad += 0.003) {
        const steps = rad === 0 ? 1 : 12;
        for (let a = 0; a < steps; a++) {
          const th = (2 * Math.PI * a) / steps;
          const p = projectBoardPoint(look, K, [
            miniGt.xM + Math.cos(th) * rad,
            miniGt.yM + Math.sin(th) * rad,
            z,
          ]);
          const px = Math.round(p.u);
          const py = Math.round(p.v);
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const nx = px + dx;
              const ny = py + dy;
              if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                const idx = (ny * W + nx) * 4;
                curr[idx] = z > 0.015 ? 225 : 46;
                curr[idx + 1] = z > 0.015 ? 92 : 42;
                curr[idx + 2] = z > 0.015 ? 38 : 48;
              }
            }
          }
        }
      }
    }

    const mask = computeForegroundMaskFromRgba(curr, W, H, baseline);
    clearTagQuadsFromMask(mask, W, H, look, K, preset.tags);

    // 4 stationary frames from identical webcam pose (camSpreadM = 0).
    const frames: BinaryMaskFrame[] = Array.from({ length: 4 }, () => ({
      width: W,
      height: H,
      mask,
      intrinsics: K,
      pose: look,
      rgba: curr,
    }));
    const boundsM = computeSweepVisibleFloorBounds(frames, preset);
    const found = localizeMinisFromMasks(frames, [], { boundsM });
    expect(found.length).toBe(1);
    const errMm = Math.hypot(found[0].xM - miniGt.xM, found[0].yM - miniGt.yM) * 1000;
    expect(errMm).toBeLessThan(20);
    expect(found[0].colorSignature?.saturatedFrac ?? 0).toBeGreaterThan(0.2);
  });

  it('prefers matching painted colorSignature over closer-sized achromatic decoy when DINOv2 is unavailable', () => {
    const orangeAsset: UnitAssetMeta = {
      id: 'scan-armiger',
      name: 'Orange Armiger',
      faction: 'Custom Scan',
      baseId: 'none',
      heightM: 0.105,
      footprintWidthM: 0.09,
      footprintDepthM: 0.09,
      colorHex: '#ef4444',
      silhouette: 'custom-glb',
      glbHash: 'hash-armiger',
      colorSignature: {
        meanRgb: [0.43, 0.35, 0.38],
        accentRgb: [0.73, 0.53, 0.52],
        saturatedFrac: 0.22,
      },
    };
    const placed: PlacedUnit = {
      id: 'u-armiger',
      siteId: 's1',
      assetId: orangeAsset.id,
      label: orangeAsset.name,
      xM: 0.9,
      yM: 0.5,
      zM: 0,
      yawRad: 0,
      baseId: 'none',
      heightM: 0.105,
      footprintWidthM: 0.09,
      footprintDepthM: 0.09,
      colorHex: '#ef4444',
      silhouette: 'custom-glb',
      glbHash: 'hash-armiger',
      colorSignature: orangeAsset.colorSignature,
      confidence: 1,
    };

    const assetMap = new Map([[orangeAsset.id, orangeAsset]]);
    const detections = [
      // Black/achromatic decoy (notebook/table shadow) with identical height/diameter:
      {
        xM: 0.17,
        yM: 0.15,
        zM: 0,
        estimatedDiameterM: 0.09,
        estimatedHeightM: 0.105,
        occupancyScore: 1,
        supportPlaneId: 'floor-0',
        colorSignature: {
          meanRgb: [0.18, 0.18, 0.19] as [number, number, number],
          saturatedFrac: 0.005,
        },
      },
      // True painted orange miniature:
      {
        xM: 0.50,
        yM: 0.11,
        zM: 0,
        estimatedDiameterM: 0.11,
        estimatedHeightM: 0.13,
        occupancyScore: 0.98,
        supportPlaneId: 'floor-0',
        colorSignature: {
          meanRgb: [0.45, 0.36, 0.35] as [number, number, number],
          accentRgb: [0.65, 0.42, 0.38] as [number, number, number],
          saturatedFrac: 0.32,
        },
      },
    ];

    const res = relocatePlacedUnits([placed], detections, assetMap, undefined, [0, 1.778, 0, 1.1684]);
    expect(res.matchedCount).toBe(1);
    expect(res.units[0].xM).toBeCloseTo(0.5, 4);
    expect(res.units[0].yM).toBeCloseTo(0.11, 4);
  });

  it('pools unpooled 257x384 DINOv2 patch tensors down to a 384-d L2-normalized embedding', () => {
    const raw = new Float32Array(257 * 384);
    for (let t = 0; t < 257; t++) {
      raw[t * 384 + 0] = 3.0;
      raw[t * 384 + 5] = 4.0;
    }
    const pooled = poolDINOv2Embedding(raw);
    expect(pooled.length).toBe(384);
    expect(pooled[0]).toBeCloseTo(0.6, 5);
    expect(pooled[5]).toBeCloseTo(0.8, 5);
    const norm = Math.hypot(...pooled);
    expect(norm).toBeCloseTo(1.0, 5);
  });

  it('syncs only selectedUnitIds while treating unselected units as stationary anchors at their expected positions', () => {
    const unitA: PlacedUnit = {
      id: 'unit-A',
      siteId: 's1',
      assetId: 'intercessor-32',
      label: 'Stationary Marine',
      xM: 0.4,
      yM: 0.3,
      zM: 0,
      yawRad: 0.2,
      baseId: 'round-32',
      heightM: 0.038,
      colorHex: '#3b82f6',
      silhouette: 'marine',
      confidence: 1,
    };
    const unitB: PlacedUnit = {
      ...unitA,
      id: 'unit-B',
      label: 'Moved Marine',
      xM: 0.44,
      yM: 0.32,
    };

    const assetMap = new Map<string, UnitAssetMeta>([
      [
        'intercessor-32',
        {
          id: 'intercessor-32',
          name: 'Intercessor Marine (32mm)',
          faction: 'Astartes',
          baseId: 'round-32',
          heightM: 0.038,
          colorHex: '#3b82f6',
          silhouette: 'marine',
        },
      ],
    ]);

    const detections = [
      // Cluster still sitting near unselected stationary unitA (stronger occupancy, closer to old unitB!)
      {
        xM: 0.405,
        yM: 0.305,
        zM: 0,
        estimatedDiameterM: 0.032,
        estimatedHeightM: 0.038,
        occupancyScore: 0.99,
        supportPlaneId: 'floor-0',
      },
      // New physical position for moved unitB
      {
        xM: 0.78,
        yM: 0.56,
        zM: 0,
        estimatedDiameterM: 0.032,
        estimatedHeightM: 0.038,
        occupancyScore: 0.9,
        supportPlaneId: 'floor-0',
      },
    ];

    const res = relocatePlacedUnits([unitA, unitB], detections, assetMap, undefined, [0, 1.778, 0, 1.1684], ['unit-B']);
    expect(res.matchedCount).toBe(1);
    expect(res.units[0].xM).toBeCloseTo(0.4, 4);
    expect(res.units[0].yM).toBeCloseTo(0.3, 4);
    expect(res.units[1].xM).toBeCloseTo(0.78, 4);
    expect(res.units[1].yM).toBeCloseTo(0.56, 4);
  });

  it('supports strictly 3 boards (36x24, 4x2 ft, 11x8.5 US Letter) with exact 6-inch grids and unclipped 100% print PDFs', () => {
    const ids = Object.keys(BOARD_PRESETS).sort();
    expect(ids).toEqual(['banner-24x36', 'banner-24x48', 'letter-8.5x11']);

    const specs: Array<{
      id: 'banner-24x36' | 'banner-24x48' | 'letter-8.5x11';
      cols: number;
      rows: number;
      minEdgeClearanceIn: number;
      expectedMediaBox: string;
    }> = [
      { id: 'banner-24x36', cols: 6, rows: 4, minEdgeClearanceIn: 2.0, expectedMediaBox: '/MediaBox [0 0 2592.000 1728.000]' },
      { id: 'banner-24x48', cols: 8, rows: 4, minEdgeClearanceIn: 2.0, expectedMediaBox: '/MediaBox [0 0 3456.000 1728.000]' },
      { id: 'letter-8.5x11', cols: 2, rows: 2, minEdgeClearanceIn: 0.55, expectedMediaBox: '/MediaBox [0 0 792.000 612.000]' },
    ];

    for (const s of specs) {
      const preset = getBoardPreset(s.id);
      expect(preset.tags.length).toBe(s.cols * s.rows);

      // Verify exact 6.00" spacing along rows and columns, no Scan Coaster (#30..#33) collisions,
      // and strictly non-clipping quiet-zone clearances from all 4 margins!
      for (const tag of preset.tags) {
        expect(tag.id < 30 || tag.id > 33).toBe(true);
        const halfTotalM = ((tag.blackSizeM * TAG36H11_TOTAL_CELLS) / TAG36H11_BLACK_CELLS) * 0.5;
        const leftClearIn = (tag.xM - halfTotalM) / 0.0254;
        const rightClearIn = (preset.matWidthM - (tag.xM + halfTotalM)) / 0.0254;
        const bottomClearIn = (tag.yM - halfTotalM) / 0.0254;
        const topClearIn = (preset.matDepthM - (tag.yM + halfTotalM)) / 0.0254;
        expect(Math.min(leftClearIn, rightClearIn, bottomClearIn, topClearIn)).toBeGreaterThanOrEqual(
          s.minEdgeClearanceIn,
        );
      }

      const uniqueXs = [...new Set(preset.tags.map((t) => Math.round((t.xM / 0.0254) * 100) / 100))].sort((a, b) => a - b);
      const uniqueYs = [...new Set(preset.tags.map((t) => Math.round((t.yM / 0.0254) * 100) / 100))].sort((a, b) => a - b);
      expect(uniqueXs.length).toBe(s.cols);
      expect(uniqueYs.length).toBe(s.rows);
      for (let i = 1; i < uniqueXs.length; i++) {
        expect(uniqueXs[i] - uniqueXs[i - 1]).toBeCloseTo(6.0, 4);
      }
      for (let i = 1; i < uniqueYs.length; i++) {
        expect(uniqueYs[i] - uniqueYs[i - 1]).toBeCloseTo(6.0, 4);
      }

      const pdfBytes = buildBoardTrueScalePdf(preset);
      const text = new TextDecoder().decode(pdfBytes);
      expect(text.startsWith('%PDF-1.4\n')).toBe(true);
      expect(text).toContain(s.expectedMediaBox);
      expect(text).toContain('%%EOF');
      for (const tag of preset.tags) {
        expect(text).toContain(`TAG #${tag.id} \\(${Math.round(tag.blackSizeM * 1000)}mm\\)`);
      }
    }
  });

  it('centers every board tracking layout at the shared battlefield origin so all 3 boards align camera poses and bounds', () => {
    const p24x48 = getBoardPreset('banner-24x48');
    const tags24x48 = getBoardTrackingTags(p24x48);
    // Col 3 = 21", Col 4 = 27" around center X = 24" -> strictly symmetric +/-3" (+/-0.0762 m).
    const rowMidTags = tags24x48.filter((t) => Math.abs(t.yM - -3 * 0.0254) < 1e-4);
    expect(rowMidTags[3].xM).toBeCloseTo(-3 * 0.0254, 6);
    expect(rowMidTags[4].xM).toBeCloseTo(3 * 0.0254, 6);

    const p24x36 = getBoardPreset('banner-24x36');
    const tags24x36 = getBoardTrackingTags(p24x36);
    const pLetter = getBoardPreset('letter-8.5x11');
    const tagsLetter = getBoardTrackingTags(pLetter);
    // Letter 4 tags sit cleanly at (+/-3", +/-3") around shared center (0, 0).
    expect(tagsLetter.map((t) => [Math.round((t.xM / 0.0254) * 100) / 100, Math.round((t.yM / 0.0254) * 100) / 100])).toEqual([
      [-3, -3],
      [3, -3],
      [-3, 3],
      [3, 3],
    ]);

    const bounds24x48 = getBattlefieldBoundsM(p24x48);
    expect(bounds24x48[0]).toBeLessThan(-0.9);
    expect(bounds24x48[1]).toBeGreaterThan(0.9);
    expect(bounds24x48[2]).toBeLessThan(-0.6);
    expect(bounds24x48[3]).toBeGreaterThan(0.6);

    // Three players using DIFFERENT boards (4'x2' vs 36"x24" vs 11"x8.5" printer paper) pointing from the SAME
    // physical eye in battlefield coordinates solve the EXACT same battlefield camera pose!
    const trueEye: [number, number, number] = [0.12, -0.45, 0.52];
    const target: [number, number, number] = [0, 0, 0];
    const truePose = lookAtBoardPose(trueEye, target);
    const W = 640;
    const H = 480;
    const K = estimateCameraIntrinsics(W, H, 58);

    const projectVisibleTags = (trackingTags: ReturnType<typeof getBoardTrackingTags>): DetectedAprilTag[] => {
      const visible: DetectedAprilTag[] = [];
      for (const tag of trackingTags) {
        const wc = getTagBoardCorners(tag);
        const corners = wc.map((c) => projectBoardPoint(truePose, K, c));
        if (corners.every((p) => p.zCam > 0.1 && p.u >= 5 && p.u < W - 5 && p.v >= 5 && p.v < H - 5)) {
          visible.push({
            id: tag.id,
            corners: corners.map((p) => ({ x: p.u, y: p.v })) as DetectedAprilTag['corners'],
            center: {
              x: corners.reduce((s, p) => s + p.u, 0) / 4,
              y: corners.reduce((s, p) => s + p.v, 0) / 4,
            },
            hamming: 0,
            decisionMargin: 90,
          });
        }
      }
      return visible;
    };

    const poseA = solveBoardPoseFromTags(projectVisibleTags(tags24x48), tags24x48, K, 100);
    const poseB = solveBoardPoseFromTags(projectVisibleTags(tags24x36), tags24x36, K, 100);
    const poseC = solveBoardPoseFromTags(projectVisibleTags(tagsLetter), tagsLetter, K, 100);
    expect(poseA).not.toBeNull();
    expect(poseB).not.toBeNull();
    expect(poseC).not.toBeNull();
    const eyeA = getCameraCenterInBoard(poseA!);
    const eyeB = getCameraCenterInBoard(poseB!);
    const eyeC = getCameraCenterInBoard(poseC!);
    expect(Math.hypot(eyeA[0] - trueEye[0], eyeA[1] - trueEye[1], eyeA[2] - trueEye[2]) * 1000).toBeLessThan(2.0);
    expect(Math.hypot(eyeB[0] - trueEye[0], eyeB[1] - trueEye[1], eyeB[2] - trueEye[2]) * 1000).toBeLessThan(2.0);
    expect(Math.hypot(eyeC[0] - trueEye[0], eyeC[1] - trueEye[1], eyeC[2] - trueEye[2]) * 1000).toBeLessThan(2.0);

    // Sweeps centered around a unit outside the 11"x8.5" sheet or 24" banner (e.g. y = +0.42 m = +16.5" N)
    // and in negative quadrants still compute valid visible floor bounds.
    const camNorth = lookAtBoardPose([0.05, 0.05, 0.55], [0, 0.42, 0]);
    const camSouthWest = lookAtBoardPose([-0.2, -0.5, 0.5], [-0.25, -0.25, 0]);
    const sweepBounds = computeSweepVisibleFloorBounds(
      [
        { width: W, height: H, intrinsics: K, pose: camNorth },
        { width: W, height: H, intrinsics: K, pose: camSouthWest },
      ],
      pLetter,
    );
    expect(sweepBounds[0]).toBeLessThan(-0.2);
    expect(sweepBounds[2]).toBeLessThan(-0.2);
    expect(sweepBounds[3]).toBeGreaterThan(0.42);
  });

  it('normalizes legacy bottom-left SiteStates and merges mixed-board players around the shared battlefield origin', () => {
    const legacyCenterX = 35 * 0.0254;
    const legacyCenterY = 23 * 0.0254;

    // Player A uses banner-24x48 in canonical center-origin coordinates.
    const siteA: SiteState = {
      siteId: 'site-a',
      siteName: 'Banner 24x48 Player',
      colorHex: '#3b82f6',
      boardPresetId: 'banner-24x48',
      coordOrigin: 'center',
      terrain: [],
      units: [
        {
          id: 'u-a',
          siteId: 'site-a',
          assetId: 'intercessor-32',
          label: 'Center Scout',
          xM: 0,
          yM: 0,
          zM: 0,
          yawRad: 0,
          baseId: 'round-32',
          heightM: 0.038,
          colorHex: '#3b82f6',
          silhouette: 'marine',
          confidence: 1,
        },
      ],
      assets: [],
      updatedAt: 200,
    };

    // Player B has a legacy untagged SiteState on the retired 70x46" mat where center was at (35", 23").
    const siteB: SiteState = {
      siteId: 'site-b',
      siteName: 'Legacy 70x46 Player',
      colorHex: '#ef4444',
      boardPresetId: 'strike-force-1tag-slam' as unknown as SiteState['boardPresetId'],
      terrain: [
        {
          id: 't-b',
          siteId: 'site-b',
          name: 'Center Ruin',
          xM: legacyCenterX,
          yM: legacyCenterY,
          zM: 0,
          yawRad: 0,
          widthM: 0.15,
          depthM: 0.15,
          heightM: 0.12,
          kind: 'ruin-2story',
          supportPlanes: [
            {
              id: 'sp-1',
              zM: 0.06,
              minXM: legacyCenterX - 0.05,
              maxXM: legacyCenterX + 0.05,
              minYM: legacyCenterY - 0.05,
              maxYM: legacyCenterY + 0.05,
              label: 'Floor 2',
            },
          ],
        },
      ],
      units: [
        {
          id: 'u-b',
          siteId: 'site-b',
          assetId: 'intercessor-32',
          label: 'Opponent At Origin',
          xM: legacyCenterX,
          yM: legacyCenterY,
          zM: 0,
          yawRad: Math.PI,
          baseId: 'round-32',
          heightM: 0.038,
          colorHex: '#ef4444',
          silhouette: 'marine',
          confidence: 1,
        },
      ],
      assets: [],
      updatedAt: 300,
    };

    const normalizedB = normalizeSiteStateToBattlefieldOrigin(siteB);
    expect(normalizedB.coordOrigin).toBe('center');
    expect(normalizedB.boardPresetId).toBe('banner-24x48');
    expect(normalizedB.units[0].xM).toBeCloseTo(0, 6);
    expect(normalizedB.units[0].yM).toBeCloseTo(0, 6);
    expect(normalizedB.terrain[0].xM).toBeCloseTo(0, 6);
    expect(normalizedB.terrain[0].supportPlanes[0].minXM).toBeCloseTo(-0.05, 6);
    expect(normalizedB.terrain[0].supportPlanes[0].maxXM).toBeCloseTo(0.05, 6);

    const merged = mergeSiteStates(siteA, new Map([['site-b', siteB]]));
    expect(merged.length).toBe(2);
    expect(merged[0].units[0].xM).toBeCloseTo(0, 6);
    expect(merged[1].units[0].xM).toBeCloseTo(0, 6);
    expect(merged[1].units[0].yM).toBeCloseTo(0, 6);

    // buildSampleSkirmish also seeds terrain & units around shared origin (0, 0) regardless of board preset.
    const assets = createDefaultArmyCatalog('#3b82f6');
    const sk24x48 = buildSampleSkirmish(getBoardPreset('banner-24x48'), 's1', '#3b82f6', assets);
    const sk24x36 = buildSampleSkirmish(getBoardPreset('banner-24x36'), 's1', '#3b82f6', assets);
    expect(sk24x48.terrain[0].xM).toBeCloseTo(sk24x36.terrain[0].xM, 6);
    expect(sk24x48.terrain[0].yM).toBeCloseTo(sk24x36.terrain[0].yM, 6);
    expect(sk24x48.units[0].xM).toBeCloseTo(sk24x36.units[0].xM, 6);
  });

  it('builds capability-aware camera constraints for EV/AF phones vs fixed-focus UVC webcams and scales sweep intrinsics cleanly', async () => {
    // 1. Fixed-focus UVC webcam (eMeet C960 profile): no focusMode or exposureCompensation, uses brightness + auto WB.
    const webcamConstraints = buildOptimalCameraConstraintSet(
      {
        brightness: { min: 60, max: 225, step: 1 },
        contrast: { min: 60, max: 225, step: 1 },
        exposureMode: ['continuous'],
        whiteBalanceMode: ['manual', 'continuous'],
      },
      -15,
    );
    expect(webcamConstraints.focusMode).toBeUndefined();
    expect(webcamConstraints.whiteBalanceMode).toBe('continuous');
    expect(webcamConstraints.exposureMode).toBe('continuous');
    expect(webcamConstraints.brightness).toBe(109);
    expect(webcamConstraints.contrast).toBe(147);

    // 2. Android / motorized AF camera: sets continuous AF, continuous AE/WB, and quantized EV bias.
    const phoneConstraints = buildOptimalCameraConstraintSet(
      {
        focusMode: ['manual', 'single-shot', 'continuous'],
        exposureMode: ['manual', 'continuous'],
        exposureCompensation: { min: -2, max: 2, step: 0.25 },
        whiteBalanceMode: ['manual', 'continuous'],
      },
      -15,
    );
    expect(phoneConstraints.focusMode).toBe('continuous');
    expect(phoneConstraints.exposureMode).toBe('continuous');
    expect(phoneConstraints.whiteBalanceMode).toBe('continuous');
    expect(phoneConstraints.exposureCompensation).toBe(-0.5);

    // 3. Fixed-focus autofocus trigger cleanly reports unsupported without throwing.
    const fixedTrack = {
      readyState: 'live',
      getCapabilities: () => ({ brightness: { min: 60, max: 225, step: 1 } }),
      applyConstraints: async () => {},
    } as unknown as MediaStreamTrack;
    const afRes = await triggerSingleShotAutofocus(fixedTrack);
    expect(afRes.ok).toBe(false);
    expect(afRes.fixedFocus).toBe(true);

    // 4. Scaled sweep captures preserve 1280x720 detail while keeping pinhole intrinsics consistent.
    const detK = estimateCameraIntrinsics(800, 450, 60);
    const scaled = computeScaledSweepTarget(1920, 1080, 800, 450, detK, 1280);
    expect(scaled.width).toBe(1280);
    expect(scaled.height).toBe(720);
    expect(scaled.intrinsics.fx).toBeCloseTo(detK.fx * 1.6, 4);
    expect(scaled.intrinsics.cx).toBeCloseTo(detK.cx * 1.6, 4);
    expect(scaled.intrinsics.cy).toBeCloseTo(detK.cy * 1.6, 4);
  });

  it('computes selected focus centroid, parallax arc, blur rejection, and progressive hold-sweep prompts', () => {
    const mkUnit = (id: string, label: string, xM: number, yM: number, zM = 0): PlacedUnit => ({
      id,
      siteId: 's1',
      assetId: 'a1',
      label,
      xM,
      yM,
      zM,
      yawRad: 0,
      baseId: 'round-32',
      heightM: 0.04,
      colorHex: '#3b82f6',
      silhouette: 'marine',
      confidence: 1,
    });
    const u1 = mkUnit('u1', 'Armiger 1', 0.2, 0.1, 0);
    const u2 = mkUnit('u2', 'Armiger 2', 0.28, 0.16, 0.05);
    const far = mkUnit('u3', 'Backfield', -0.4, -0.3, 0);

    // 1. Selected subset focuses tightly around (u1, u2), ignoring distant `far`.
    const selFocus = computeSyncFocusTarget([u1, u2, far], ['u1', 'u2']);
    expect(selFocus).not.toBeNull();
    expect(selFocus!.centerXM).toBeCloseTo(0.24, 5);
    expect(selFocus!.centerYM).toBeCloseTo(0.13, 5);
    expect(selFocus!.centerZM).toBeCloseTo(0, 5);
    expect(selFocus!.label).toBe('2 selected units');

    // 2. Single-unit focus uses exact unit label.
    const singleFocus = computeSyncFocusTarget([u1, far], ['u1']);
    expect(singleFocus!.label).toBe('Armiger 1');

    // 3. Motion-blur rejection & minimum spatial/temporal spacing during hold capture.
    const centers: [number, number, number][] = [[0.24, -0.25, 0.35]];
    expect(shouldAcceptHoldSweepFrame(centers, [0.30, -0.25, 0.35], 1000, 1200, 19.0)).toBe(false); // blurry
    expect(shouldAcceptHoldSweepFrame(centers, [0.25, -0.25, 0.35], 1000, 1200, 3.0)).toBe(false); // < 4cm & < 320ms
    expect(shouldAcceptHoldSweepFrame(centers, [0.30, -0.25, 0.35], 1000, 1200, 3.0)).toBe(true); // >= 4cm crisp move

    // 4. Arc stats + prompt progression from need-pan -> good-arc -> ready.
    const lowFrames = [{ pose: lookAtBoardPose([0.24, -0.25, 0.35], [0.24, 0.13, 0]) }];
    const pLow = formatHoldSweepPrompt(computeSweepParallaxStats(lowFrames, selFocus), selFocus, true);
    expect(pLow.tone).toBe('need-pan');
    expect(pLow.headline).toContain('Pan around glowing ring');

    const wideFrames = [-0.22, -0.11, 0, 0.11, 0.22].map((dx) => ({
      pose: lookAtBoardPose([0.24 + dx, -0.25 + Math.abs(dx) * 0.2, 0.35], [0.24, 0.13, 0]),
    }));
    const wideStats = computeSweepParallaxStats(wideFrames, selFocus);
    expect(wideStats.spreadM).toBeGreaterThan(0.4);
    expect(wideStats.azimuthSpanDeg).toBeGreaterThan(50);
    const pReady = formatHoldSweepPrompt(wideStats, selFocus, true);
    expect(pReady.tone).toBe('ready');
    expect(pReady.headline).toContain('release Sync');
  });

  it('strictly gates poorly localized poses, motion blur, and flipped views while accepting valid multi-tag/SLAM snapshots', () => {
    const validPose: BoardCameraPose = {
      ...lookAtBoardPose([0.1, -0.45, 0.5], [0, 0, 0]),
      reprojErrorPx: 0.75,
      visibleTagIds: [0, 1],
    };
    const okQual = assessPoseLocalizationQuality(validPose, 'tag+slam', 24, 2.5);
    expect(okQual.valid).toBe(true);
    expect(okQual.score).toBeGreaterThan(30);

    // Rejects weak/noisy single-tag pose without strong SLAM support.
    const weakSingleTag: BoardCameraPose = {
      ...validPose,
      visibleTagIds: [0],
      reprojErrorPx: 1.9,
    };
    expect(assessPoseLocalizationQuality(weakSingleTag, 'tag-lock', 0, 1.0).valid).toBe(false);

    // Rejects motion-blurred frames during rapid panning.
    expect(assessPoseLocalizationQuality(validPose, 'tag+slam', 24, 15.0).valid).toBe(false);

    // Rejects underground / inverted camera glitches.
    const undergroundPose: BoardCameraPose = {
      ...lookAtBoardPose([0.1, -0.45, -0.2], [0, 0, 0]),
      reprojErrorPx: 0.5,
      visibleTagIds: [0, 1, 2],
    };
    expect(assessPoseLocalizationQuality(undergroundPose, 'tag-lock', 0, 0).valid).toBe(false);

    // Validates shareable LocalizedFrameSnapshot payloads from remote players.
    const K = estimateCameraIntrinsics(960, 540, 58);
    expect(
      isValidLocalizedSnapshot({
        frameId: 'peer-1-f1',
        siteId: 'peer-1',
        siteName: 'Opponent Table',
        colorHex: '#ef4444',
        pose: validPose,
        intrinsics: K,
        width: 960,
        height: 540,
        jpegDataUrl: 'data:image/jpeg;base64,/9j/4AAQ',
        reprojErrorPx: 0.75,
        tagCount: 2,
        slamInliers: 24,
        qualityLabel: '2 tags · 0.8px',
        capturedAtMs: Date.now(),
      }),
    ).toBe(true);
    expect(
      isValidLocalizedSnapshot({
        frameId: 'peer-1-bad',
        siteId: 'peer-1',
        siteName: 'Opponent Table',
        colorHex: '#ef4444',
        pose: weakSingleTag,
        intrinsics: K,
        width: 960,
        height: 540,
        jpegDataUrl: 'data:image/jpeg;base64,/9j/4AAQ',
        reprojErrorPx: 1.9,
        tagCount: 1,
        slamInliers: 0,
        qualityLabel: '1 tag · 1.9px',
        capturedAtMs: Date.now(),
      }),
    ).toBe(false);
  });

  it('aligns 3D Table orbit camera and ground target to match a recent localized AR viewpoint', () => {
    const eye: [number, number, number] = [0.22, -0.58, 0.46];
    const lookTarget: [number, number, number] = [0.18, 0.05, 0];
    const pose: BoardCameraPose = {
      ...lookAtBoardPose(eye, lookTarget),
      reprojErrorPx: 0.65,
      visibleTagIds: [0, 1],
    };
    // Exact 48-deg vertical FOV matching OrbitControls default -> camera position matches eye 1:1.
    const K48 = estimateCameraIntrinsics(1280, 720, 48);
    const orbitSameFov = computeOrbitViewFromArPose(pose, K48, 48);
    expect(orbitSameFov).not.toBeNull();
    expect(orbitSameFov!.target[0]).toBeCloseTo(lookTarget[0], 3);
    expect(orbitSameFov!.target[1]).toBeCloseTo(lookTarget[1], 3);
    expect(orbitSameFov!.target[2]).toBeCloseTo(0, 4);
    expect(orbitSameFov!.position[0]).toBeCloseTo(eye[0], 3);
    expect(orbitSameFov!.position[1]).toBeCloseTo(eye[1], 3);
    expect(orbitSameFov!.position[2]).toBeCloseTo(eye[2], 3);

    // Rejects upward-pointing poses when mapping to tabletop orbit view.
    const upwardPose: BoardCameraPose = {
      ...lookAtBoardPose([0, -0.5, 0.4], [0, 0, 1.2]),
      reprojErrorPx: 0.5,
      visibleTagIds: [0],
    };
    expect(computeOrbitViewFromArPose(upwardPose, K48, 48)).toBeNull();
  });

  it('places Sync pivot circle on the floor near camera frame center and ignores noisy AprilTag spikes in SLAM', () => {
    const W = 240;
    const H = 180;
    const K = estimateCameraIntrinsics(W, H, 64);
    const camPose = lookAtBoardPose([0.15, -0.45, 0.42], [0.15, 0.08, 0]);
    const floorTarget = computeCameraCenterFloorFocusTarget(camPose, K, 0.095, 'Armager', 1);
    expect(floorTarget).not.toBeNull();
    expect(floorTarget!.centerXM).toBeCloseTo(0.15, 3);
    expect(floorTarget!.centerYM).toBeCloseTo(0.08, 3);
    expect(floorTarget!.centerZM).toBe(0);

    // Build textured battlefield pattern for keypoint SLAM + noisy single-tag spikes.
    const preset = getBoardPreset('banner-24x36');
    const slam = new VisualFeatureSlam();
    slam.setBoardPreset(preset);

    const renderScene = (pose: BoardCameraPose): Uint8ClampedArray => {
      const rgba = new Uint8ClampedArray(W * H * 4);
      for (let v = 0; v < H; v++) {
        for (let u = 0; u < W; u++) {
          const pt = unprojectPixelToPlaneZ(pose, K, u + 0.5, v + 0.5, 0);
          let lum = 122;
          if (pt && Math.abs(pt[0]) <= 1.2 && Math.abs(pt[1]) <= 1.2) {
            // High-contrast 18 mm deterministic battlefield grid + textured tiles for dense Shi-Tomasi corners.
            const gx = Math.floor((pt[0] + 2) / 0.018);
            const gy = Math.floor((pt[1] + 2) / 0.018);
            const fx = (pt[0] + 2) / 0.018 - gx;
            const fy = (pt[1] + 2) / 0.018 - gy;
            const hash = ((gx * 73856093) ^ (gy * 19349663)) & 15;
            if (fx < 0.14 || fy < 0.14) {
              lum = 195;
            } else if (fx > 0.28 && fx < 0.72 && fy > 0.28 && fy < 0.72 && hash < 9) {
              lum = hash % 2 === 0 ? 235 : 42;
            } else if (((gx + gy) & 1) === 0) {
              lum = 92;
            }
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

    const tag0 = getBoardTrackingTags(preset)[0];
    const tagWc = getTagBoardCorners(tag0);
    const makeTagCorrs = (pose: BoardCameraPose, jitterPx = 0): Correspondence2D3D[] =>
      tagWc.map((wc, i) => {
        const p = projectBoardPoint(pose, K, wc);
        return {
          X: wc[0],
          Y: wc[1],
          Z: wc[2],
          u: p.u + (i % 2 === 0 ? jitterPx : -jitterPx),
          v: p.v + (i < 2 ? jitterPx : -jitterPx),
        };
      });

    // Step 0: bootstrap from clean anchor tag.
    const p0 = lookAtBoardPose([-0.2, -0.35, 0.35], [0, 0, 0]);
    const r0 = slam.processFrame(renderScene(p0), W, H, K, { ...p0, visibleTagIds: [tag0.id], reprojErrorPx: 0.2 }, makeTagCorrs(p0), 0);
    expect(r0.pose).not.toBeNull();

    // Steps 1..4: smooth pan where single tag suddenly emits a noisy / jumped pose spike (14 cm off + rotated!).
    for (let s = 1; s <= 4; s++) {
      const truePose = lookAtBoardPose([-0.2 + s * 0.015, -0.35, 0.35], [s * 0.015, 0, 0]);
      const rgba = renderScene(truePose);
      const noisyTagPose = s === 3 ? lookAtBoardPose([0.08, -0.52, 0.48], [0.1, 0.1, 0]) : truePose;
      const tagArg: BoardCameraPose = {
        ...noisyTagPose,
        visibleTagIds: [tag0.id],
        reprojErrorPx: s === 3 ? 2.1 : 0.25,
      };
      const res = slam.processFrame(rgba, W, H, K, tagArg, makeTagCorrs(noisyTagPose, s === 3 ? 2.0 : 0), s * 40);
      expect(res.pose).not.toBeNull();
      expect(res.inlierCount).toBeGreaterThanOrEqual(20);
      const estCam = getCameraCenterInBoard(res.pose!);
      const trueCam = getCameraCenterInBoard(truePose);
      const errMm = Math.hypot(estCam[0] - trueCam[0], estCam[1] - trueCam[1], estCam[2] - trueCam[2]) * 1000;
      expect(errMm).toBeLessThan(8.0);
    }

    // Calibrates vertical FOV cleanly from a single multi-tag frame.
    const multiTags = getBoardTrackingTags(preset).slice(0, 3);
    const portraitW = 800;
    const portraitH = 1422;
    const trueK = estimateCameraIntrinsics(portraitW, portraitH, 73);
    const framePose = lookAtBoardPose([-0.15, -0.5, 0.55], [-0.15, -0.15, 0]);
    const dets: DetectedAprilTag[] = multiTags.map((t) => ({
      id: t.id,
      corners: getTagBoardCorners(t).map((c) => {
        const p = projectBoardPoint(framePose, trueK, c);
        return { x: p.u, y: p.v };
      }) as DetectedAprilTag['corners'],
      center: { x: 0, y: 0 },
      hamming: 0,
      decisionMargin: 90,
    }));
    const cal = calibrateFovFromMultiTagFrame(dets, multiTags, portraitW, portraitH);
    expect(cal).not.toBeNull();
    expect(Math.abs(cal!.fovDeg - 73)).toBeLessThan(1.5);
  });

  it('computes permissive handheld lock confidence and merges multiple signed-in sites for one player side', () => {
    const camPose: BoardCameraPose = {
      ...lookAtBoardPose([0.1, -0.45, 0.5], [0, 0, 0]),
      reprojErrorPx: 0.45,
      visibleTagIds: [0],
    };
    const phoneHandheld = assessPoseLocalizationQuality(camPose, 'tag+slam', 42, 4.5);
    expect(phoneHandheld.valid).toBe(true);
    expect(phoneHandheld.confidencePct).toBeGreaterThanOrEqual(LOCKED_FRAME_CONFIDENCE_THRESHOLD);
    const tagPct = computeDetectedTagConfidencePct(85, phoneHandheld.confidencePct, phoneHandheld.valid, 0.45);
    expect(tagPct).toBeGreaterThanOrEqual(LOCKED_FRAME_CONFIDENCE_THRESHOLD);

    // Off-tag moderate SLAM support remains valid when cleanly tracked.
    const slamOffTag = assessPoseLocalizationQuality({ ...camPose, visibleTagIds: [], reprojErrorPx: 0.9 }, 'slam', 18, 2.0);
    expect(slamOffTag.valid).toBe(true);
    expect(slamOffTag.confidencePct).toBeGreaterThan(30);

    // Multi-site single-player: desktop + phone share `playerId` without duplicating units or losing deletions.
    const preset = getBoardPreset('banner-24x36');
    const desktop: SiteState = {
      siteId: 'site-desktop',
      siteName: 'Desktop Webcam',
      playerId: 'player-sam',
      playerName: 'Sam',
      colorHex: '#a855f7',
      boardPresetId: preset.id,
      coordOrigin: 'center',
      terrain: [],
      assets: [
        {
          id: 'asset-armiger',
          name: 'Armiger',
          faction: 'Knights',
          baseId: 'circle-100',
          baseRotationDeg: 0,
          heightM: 0.105,
          colorHex: '#a855f7',
          silhouette: 'custom-glb',
          glbHash: 'hash-armiger',
          updatedAt: 1000,
        },
      ],
      units: [
        {
          id: 'u-armiger-1',
          siteId: 'site-desktop',
          assetId: 'asset-armiger',
          label: 'Armiger',
          xM: 0.1,
          yM: 0.1,
          zM: 0,
          yawRad: 0,
          baseId: 'circle-100',
          heightM: 0.105,
          colorHex: '#a855f7',
          silhouette: 'custom-glb',
          glbHash: 'hash-armiger',
          confidence: 1,
          updatedAt: 1000,
        },
        {
          id: 'u-old-marine',
          siteId: 'site-desktop',
          assetId: 'asset-armiger',
          label: 'Removed Marine',
          xM: -0.1,
          yM: 0,
          zM: 0,
          yawRad: 0,
          baseId: 'circle-32',
          heightM: 0.04,
          colorHex: '#a855f7',
          silhouette: 'marine',
          confidence: 1,
          updatedAt: 900,
        },
      ],
      updatedAt: 1000,
    };

    const phone: SiteState = {
      siteId: 'site-phone',
      siteName: 'Pixel Phone',
      playerId: 'player-sam',
      playerName: 'Sam',
      colorHex: '#a855f7',
      boardPresetId: 'letter-8.5x11',
      coordOrigin: 'center',
      terrain: [],
      assets: [],
      units: [
        {
          id: 'u-armiger-1',
          siteId: 'site-phone',
          assetId: 'asset-armiger',
          label: 'Armiger',
          xM: 0.24,
          yM: 0.18,
          zM: 0,
          yawRad: 0.8,
          baseId: 'circle-100',
          heightM: 0.105,
          colorHex: '#a855f7',
          silhouette: 'custom-glb',
          glbHash: 'hash-armiger',
          confidence: 0.94,
          updatedAt: 2000,
        },
      ],
      tombstones: { 'u-old-marine': 1500 },
      updatedAt: 2000,
    };

    const opponent: SiteState = {
      siteId: 'site-opp',
      siteName: 'Opponent',
      colorHex: '#ef4444',
      boardPresetId: 'banner-24x48',
      coordOrigin: 'center',
      terrain: [],
      assets: [],
      units: [],
      updatedAt: 1500,
    };

    expect(getEffectivePlayerId(desktop)).toBe('player-sam');
    const merged = mergeSiteStates(desktop, new Map([['site-phone', phone], ['site-opp', opponent]]));
    // Two sides total (Sam across 2 devices + Opponent), zero duplicate `u-armiger-1`!
    expect(merged).toHaveLength(2);
    expect(merged[0].units).toHaveLength(1);
    expect(merged[0].units[0].id).toBe('u-armiger-1');
    expect(merged[0].units[0].xM).toBeCloseTo(0.24, 4);
    expect(merged[0].assets).toHaveLength(1);

    // Syncing remote phone update directly into desktop state adopts newer position & respects tombstone.
    const syncRes = syncPlayerSideInventory(desktop, phone);
    expect(syncRes.changed).toBe(true);
    expect(desktop.units).toHaveLength(1);
    expect(desktop.units[0].xM).toBeCloseTo(0.24, 4);
  });
});
