import {
  getBattlefieldBoundsM,
  getBoardPreset,
  getBoardTrackingTags,
  getTagBoardCorners,
} from '../board/boardConfig';
import {
  BoardCameraPose,
  BoardPreset,
  BoardTagSpec,
  CameraIntrinsics,
  ColorSignature,
  getEffectiveFootprintM,
  LocalizationRequest,
  LocalizationResult,
  PlacedUnit,
  SupportPlane,
  SweepKeyframe,
  TerrainPiece,
  UnitAssetMeta,
} from '../types/game';
import { RawGaussianSplatBuffers } from '../render/splatRasterizer';
import {
  encodeBinaryMaskRle,
  type LocalizationDebugTrace,
  type LocalizationFrameDebugTrace,
  type LocalizationUnitDebugTrace,
} from '../debug/debugRecorder';
import {
  getCameraCenterInBoard,
  projectBoardPoint,
  sanitizeCameraIntrinsicsDistortion,
  unprojectPixelToPlaneZ,
} from '../vision/pnpSolver';
import { DinoV2Matcher } from './dinov2Matcher';
import { estimateFoundPose, FoundPoseAssetMeta, FoundPoseCropObservation } from './foundPose';
import { solveMaxWeightBipartiteAssignment } from './hungarian';
import { refineInstanceMatteFallback } from './instanceMatting';
import { computePromptFrom3dTarget, getSharedPromptedSegmenter } from './promptedSegmenter';
import { refinePoseRenderAndCompare, RenderSilhouetteCallback } from './renderCompare';
import { refineSplatPoseIComMa } from './splatPoseRefiner';
import { triangulateReticleTargetOnPlane } from './syncSweep';
import {
  computeAdaptiveOrBaselineMask,
  computeGroundHomography3x3,
  computeTerrainAwareForegroundMask,
  extractTerrainBoxesFromPieces,
  isPixelOccludedByTerrain,
  rasterizePureTsTerrainDepthMap,
} from './terrainBaseline';
import { refineSplatPoseAsync } from './webgpuSplatRefiner';
import { getSharedXFeatKeypointEngine } from './xfeatKeypointPnp';

export interface BinaryMaskFrame {
  width: number;
  height: number;
  /** 1 = foreground miniature pixel, 0 = background (mat / static terrain). */
  mask: Uint8Array;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  /** Optional RGB pixels for dominant color / DINOv2 crop extraction. */
  rgba?: Uint8ClampedArray;
  /** Optional metric camera-space Z depth map of static terrain (meters; Infinity = open mat). */
  terrainDepthM?: Float32Array;
  /** Optional 3D-rendered static terrain baseline RGB/RGBA in this camera view. */
  terrainRgb?: Uint8ClampedArray;
  /** Optional scale-aligned per-pixel metric depth map (meters, Z_cam) for low-parallax 3D lifting. */
  depthMap?: Float32Array;
  /** Optional soft foreground alpha matte in [0, 1] from RMBG / GrabCut matting. */
  alphaMask?: Float32Array;
}

export interface DetectedMiniCandidate {
  xM: number;
  yM: number;
  zM: number;
  estimatedDiameterM: number;
  estimatedHeightM: number;
  occupancyScore: number;
  supportPlaneId: string;
  colorSignature?: ColorSignature;
}

export interface MultiViewCarvingOptions {
  /** Voxel / grid horizontal resolution in meters (default 5 mm). */
  cellSizeM?: number;
  /** Minimum fraction of observing views that must see foreground along the vertical column. */
  minOccupancy?: number;
  /** Minimum number of cameras observing a cell for valid triangulation. */
  minViews?: number;
  /** Region bounds to search [minX, maxX, minY, maxY] in meters. */
  boundsM?: [number, number, number, number];
  /** Optional static terrain pieces used for pure-TS 3D occlusion depth fallback when `terrainDepthM` isn't passed. */
  terrainPieces?: TerrainPiece[];
  /** Occlusion depth margin in meters (default 0.012 m). */
  terrainOcclusionEpsM?: number;
}

export interface TerrainAwareSweepKeyframe extends SweepKeyframe {
  terrainDepthM?: Float32Array | number[];
  terrainRgb?: Uint8ClampedArray | Uint8Array | number[];
  depthMap?: Float32Array | number[];
  alphaMask?: Float32Array | number[];
}

export interface TerrainAwareLocalizationRequest extends LocalizationRequest {
  terrainPieces?: TerrainPiece[];
  sweepFrames: TerrainAwareSweepKeyframe[];
  candidateAssets: FoundPoseAssetMeta[];
}

export interface ExecuteLocalizationOptions {
  terrainPieces?: TerrainPiece[];
  terrainDepthByFrame?: Array<Float32Array | undefined>;
  terrainRgbByFrame?: Array<Uint8ClampedArray | undefined>;
  depthMapByFrame?: Array<Float32Array | undefined>;
  alphaMaskByFrame?: Array<Float32Array | undefined>;
  renderSilhouette?: RenderSilhouetteCallback;
  /** Optional Gaussian Splat buffers keyed by `glbHash` or `assetId` for iComMa photometric pose refinement. */
  splatBuffersByKey?: ReadonlyMap<string, RawGaussianSplatBuffers>;
  /**
   * `'full'` runs full-board/multi-unit localization;
   * `'single-reticle'` enables fast 3-photo single-model localization using reticle-ray triangulation (works with zero baseline!);
   * `'finetune'` skips carving/DINOv2 and runs tight high-res mask-free SH2+Sobel LM polish (`±25 mm / ±25°`).
   */
  localizationMode?: 'full' | 'single-reticle' | 'finetune';
  /** Optional 3D board seed (e.g., from 3-ray AR crosshair triangulation) for `'single-reticle'` mode. */
  reticleSeedM?: { xM: number; yM: number; zM?: number };
  /** Offload fine SH2 Gauss-Newton/LM pose polish to WebGPU compute shaders when available. */
  useWebGpuRefiner?: boolean;
  /** Enable XFeat ONNX (or rBRIEF fallback) rendered-vs-real 2D-3D planar SE(2) PnP priors. */
  useXfeatPnp?: boolean;
  /** Enable SlimSAM prompted local ROI segmentation when baseline masks are absent or weak. */
  usePromptedSegmentation?: boolean;
  useRenderCompare?: boolean;
  refineMasksWithMatting?: boolean;
  collectDebugTrace?: boolean;
  /** Optional custom image decoder (used in headless Node tests/replay scripts without browser DOM). */
  decodeDataUrl?: (dataUrl: string, width: number, height: number) => Promise<Uint8ClampedArray>;
}

/**
 * Multi-view vertical-column space carving over known horizontal support planes (floor + elevated ruins).
 *
 * Because Warhammer 40k miniatures stand upright (> 2 cm tall) on known horizontal surfaces:
 *   1. Each candidate cell (X, Y, z_plane) is tested across multiple vertical heights along the
 *      upright column (z_plane + 6 mm, +16 mm, +26 mm) in every calibrated sweep camera.
 *   2. Shadows and flat glare on the cutting mat fail the elevated column checks and vanish.
 *   3. Higher support planes (e.g., 2nd-story ruins) are resolved first and claim their rays so
 *      elevated models don't create false ghost blobs on the floor below.
 *   4. Tightly packed melee clusters are separated via peak detection and non-overlapping base packing.
 */
export function localizeMinisFromMasks(
  frames: BinaryMaskFrame[],
  supportPlanes: SupportPlane[],
  options: MultiViewCarvingOptions = {},
): DetectedMiniCandidate[] {
  if (frames.length === 0) return [];

  const cellSizeM = options.cellSizeM ?? 0.005; // 5 mm grid -> sub-cm accuracy
  const minOccupancy = options.minOccupancy ?? 0.62;
  const minViews = Math.min(frames.length, options.minViews ?? (frames.length >= 2 ? 2 : 1));

  // Ensure floor plane z = 0 is always present.
  const planes: SupportPlane[] = supportPlanes.slice();
  const hasFloor = planes.some((p) => Math.abs(p.zM) < 0.005);
  if (!hasFloor) {
    const [minX, maxX, minY, maxY] = options.boundsM ?? [0, 1.8, 0, 1.2];
    planes.push({
      id: 'floor-0',
      zM: 0,
      minXM: minX,
      maxXM: maxX,
      minYM: minY,
      maxYM: maxY,
      label: 'Mat Floor',
    });
  }

  // Sort highest support planes first so minis on 2nd-story ruins claim their foreground pixels before floor.
  planes.sort((a, b) => b.zM - a.zM);

  const occlusionEpsM = options.terrainOcclusionEpsM ?? 0.012;
  const fallbackBoxes =
    options.terrainPieces && options.terrainPieces.length > 0
      ? extractTerrainBoxesFromPieces(options.terrainPieces, planes)
      : options.terrainPieces === undefined && planes.some((p) => p.zM > 0.01)
        ? extractTerrainBoxesFromPieces([], planes)
        : [];
  const frameTerrainDepths: Array<Float32Array | undefined> = frames.map((f) => {
    if (f.terrainDepthM && f.terrainDepthM.length >= f.width * f.height) {
      return f.terrainDepthM;
    }
    if (fallbackBoxes.length > 0) {
      return rasterizePureTsTerrainDepthMap(f.width, f.height, f.pose, f.intrinsics, fallbackBoxes);
    }
    return undefined;
  });

  // Clone masks so higher-plane confirmed detections can mask out their silhouettes before checking floor.
  const workingMasks = frames.map((f) => new Uint8Array(f.mask));
  const camSpreadM = computeCameraSpreadM(frames);

  // Low-parallax sweeps (e.g., stationary TV webcam or steady handheld pose) lack baseline parallax to carve
  // vertical rays; unprojecting 2D foreground connected components (or monocular depthMap) avoids
  // slicing one tall mini into dozens of oblique trailing streak clusters.
  if (camSpreadM < 0.09) {
    const lowParallax = localizeLowParallaxComponents(
      frames,
      workingMasks,
      planes,
      options.boundsM,
      frameTerrainDepths,
      occlusionEpsM,
    );
    if (lowParallax.length > 0) {
      return resolveBaseOverlaps(lowParallax);
    }
  }

  const candidates: DetectedMiniCandidate[] = [];

  const columnOffsetsM = [0.004, 0.013, 0.024];

  for (const plane of planes) {
    const minX = options.boundsM ? Math.max(plane.minXM, options.boundsM[0]) : plane.minXM;
    const maxX = options.boundsM ? Math.min(plane.maxXM, options.boundsM[1]) : plane.maxXM;
    const minY = options.boundsM ? Math.max(plane.minYM, options.boundsM[2]) : plane.minYM;
    const maxY = options.boundsM ? Math.min(plane.maxYM, options.boundsM[3]) : plane.maxYM;
    if (maxX <= minX || maxY <= minY) continue;

    const cols = Math.ceil((maxX - minX) / cellSizeM);
    const rows = Math.ceil((maxY - minY) / cellSizeM);
    if (cols <= 0 || rows <= 0 || cols * rows > 400_000) continue;

    const scoreGrid = new Float32Array(cols * rows);

    for (let r = 0; r < rows; r++) {
      const yM = minY + (r + 0.5) * cellSizeM;
      for (let c = 0; c < cols; c++) {
        const xM = minX + (c + 0.5) * cellSizeM;
        let seenViews = 0;
        let occludedViews = 0;
        let hitScoreSum = 0;

        for (let fIdx = 0; fIdx < frames.length; fIdx++) {
          const f = frames[fIdx];
          const mask = workingMasks[fIdx];
          const tDepth = frameTerrainDepths[fIdx];
          let visibleSamples = 0;
          let occludedSamples = 0;
          let hitSamples = 0;

          for (let s = 0; s < columnOffsetsM.length; s++) {
            const proj = projectBoardPoint(f.pose, f.intrinsics, [xM, yM, plane.zM + columnOffsetsM[s]]);
            if (proj.zCam <= 0.04) continue;
            const px = Math.round(proj.u);
            const py = Math.round(proj.v);
            if (px < 0 || px >= f.width || py < 0 || py >= f.height) continue;

            // Check terrain occlusion depth BEFORE counting this camera view so cover walls don't erase hidden minis.
            if (isPixelOccludedByTerrain(tDepth, f.width, f.height, px, py, proj.zCam, occlusionEpsM)) {
              occludedSamples++;
              continue;
            }

            visibleSamples++;
            if (mask[py * f.width + px] > 0) {
              // Soft depth-consistency bonus/guard when aligned per-frame depthMap is provided
              if (f.depthMap && f.depthMap.length >= f.width * f.height) {
                const dm = f.depthMap[py * f.width + px];
                if (Number.isFinite(dm) && dm > 0.04 && Math.abs(dm - proj.zCam) > 0.14) {
                  hitSamples += 0.35;
                } else {
                  hitSamples += 1;
                }
              } else {
                hitSamples++;
              }
            }
          }

          if (visibleSamples === 0 && occludedSamples > 0) {
            occludedViews++;
            continue;
          }
          if (visibleSamples >= 2 || (occludedSamples > 0 && visibleSamples >= 1)) {
            seenViews++;
            hitScoreSum += hitSamples / visibleSamples;
          }
        }

        const effectiveMinViews =
          occludedViews > 0 && frames.length - occludedViews >= 1
            ? Math.min(minViews, Math.max(1, frames.length - occludedViews))
            : minViews;
        // Require >= 2 unoccluded views unless depthMap confirms the single unoccluded view.
        if (seenViews >= effectiveMinViews && (seenViews >= minViews || frames.some((fr) => Boolean(fr.depthMap)))) {
          scoreGrid[r * cols + c] = hitScoreSum / seenViews;
        }
      }
    }

    // Extract connected clusters & split merged base-to-base blobs into individual peaks.
    const blobs = extractPeaksFromScoreGrid(scoreGrid, cols, rows, minX, minY, cellSizeM, minOccupancy);

    for (const blob of blobs) {
      // Estimate physical height H by probing upward along the vertical axis from plane.zM.
      const estHeightM = estimateColumnHeight(
        frames,
        workingMasks,
        blob.xM,
        blob.yM,
        plane.zM,
        minViews,
        frameTerrainDepths,
        occlusionEpsM,
      );
      if (estHeightM < 0.016) continue; // reject flat < 16 mm noise

      const colorSignature = extractCandidateColorFromFrames(
        frames,
        workingMasks,
        blob.xM,
        blob.yM,
        plane.zM,
        blob.diameterM,
        estHeightM,
      );

      candidates.push({
        xM: blob.xM,
        yM: blob.yM,
        zM: plane.zM,
        estimatedDiameterM: blob.diameterM,
        estimatedHeightM: estHeightM,
        occupancyScore: blob.score,
        supportPlaneId: plane.id,
        colorSignature,
      });

      // Suppress foreground pixels belonging to this confirmed elevated model so it doesn't ghost onto floor 0.
      if (plane.zM > 0.01) {
        suppressCylinderInMasks(frames, workingMasks, blob.xM, blob.yM, plane.zM, blob.diameterM * 0.6, estHeightM);
      }
    }
  }

  // Enforce non-overlapping Citadel base separation on identical support levels.
  return resolveBaseOverlaps(candidates);
}

function computeCameraSpreadM(frames: BinaryMaskFrame[]): number {
  if (frames.length <= 1) return 0;
  const centers = frames.map((f) => getCameraCenterInBoard(f.pose));
  let maxDist = 0;
  for (let i = 0; i < centers.length; i++) {
    for (let j = i + 1; j < centers.length; j++) {
      const d = Math.hypot(
        centers[i][0] - centers[j][0],
        centers[i][1] - centers[j][1],
        centers[i][2] - centers[j][2],
      );
      if (d > maxDist) maxDist = d;
    }
  }
  return maxDist;
}

function localizeLowParallaxComponents(
  frames: BinaryMaskFrame[],
  workingMasks: Uint8Array[],
  planes: SupportPlane[],
  boundsM?: [number, number, number, number],
  frameTerrainDepths?: Array<Float32Array | undefined>,
  occlusionEpsM = 0.012,
): DetectedMiniCandidate[] {
  const refIdx = frames.length >> 1;
  const ref = frames[refIdx];
  const W = ref.width;
  const H = ref.height;
  const n = W * H;
  const refTerrainDepth = frameTerrainDepths?.[refIdx] ?? ref.terrainDepthM;
  const hasRefDepth = Boolean(ref.depthMap && ref.depthMap.length >= n);

  // Build temporal consensus mask aligned to the reference view so single-frame flicker vanishes.
  const consensus = new Uint8Array(n);
  const minVoteCount = frames.length >= 3 ? Math.ceil(frames.length * 0.55) : 1;
  const homographies = frames.map((f, idx) =>
    idx === refIdx ? null : computeGroundHomography3x3(ref.pose, ref.intrinsics, f.pose, f.intrinsics),
  );

  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (workingMasks[refIdx][row + x] === 0) continue;
      let votes = 1;
      for (let fIdx = 0; fIdx < frames.length; fIdx++) {
        if (fIdx === refIdx) continue;
        const Hm = homographies[fIdx];
        let ux = x;
        let vy = y;
        if (Hm) {
          const w = Hm[6] * x + Hm[7] * y + Hm[8];
          if (Math.abs(w) < 1e-6) continue;
          ux = Math.round((Hm[0] * x + Hm[1] * y + Hm[2]) / w);
          vy = Math.round((Hm[3] * x + Hm[4] * y + Hm[5]) / w);
        }
        const fm = workingMasks[fIdx];
        let hit = false;
        for (let dy = -1; dy <= 1 && !hit; dy++) {
          const ny = vy + dy;
          if (ny < 0 || ny >= frames[fIdx].height) continue;
          const fRow = ny * frames[fIdx].width;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = ux + dx;
            if (nx >= 0 && nx < frames[fIdx].width && fm[fRow + nx] > 0) {
              hit = true;
              break;
            }
          }
        }
        if (hit) votes++;
      }
      if (votes >= minVoteCount) {
        consensus[row + x] = 1;
      }
    }
  }

  // Extract 2D connected components (with 2-px bridge radius so thin limbs/bases stay unified).
  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);
  const camCenter = getCameraCenterInBoard(ref.pose);
  const candidates: DetectedMiniCandidate[] = [];
  const invFx = 1 / Math.max(1e-6, ref.intrinsics.fx);
  const invFy = 1 / Math.max(1e-6, ref.intrinsics.fy);
  const rMat = ref.pose.R;

  const maxNoiseArea = Math.round(n * 0.16);
  for (let i = 0; i < n; i++) {
    if (consensus[i] === 0 || visited[i] === 1) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;

    const ys: number[] = [];
    const xs: number[] = [];
    const depthPts: [number, number, number][] = [];
    let minU = W;
    let maxU = 0;
    let minV = H;
    let maxV = 0;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let satR = 0;
    let satG = 0;
    let satB = 0;
    let satCnt = 0;

    while (head < tail) {
      const idx = queue[head++];
      const py = (idx / W) | 0;
      const px = idx - py * W;
      xs.push(px);
      ys.push(py);
      if (px < minU) minU = px;
      if (px > maxU) maxU = px;
      if (py < minV) minV = py;
      if (py > maxV) maxV = py;

      if (hasRefDepth) {
        const zCam = ref.depthMap![idx];
        if (
          Number.isFinite(zCam) &&
          zCam > 0.06 &&
          zCam < 2.2 &&
          !isPixelOccludedByTerrain(refTerrainDepth, W, H, px, py, zCam, occlusionEpsM)
        ) {
          const xCam = (px + 0.5 - ref.intrinsics.cx) * invFx * zCam;
          const yCam = (py + 0.5 - ref.intrinsics.cy) * invFy * zCam;
          const wx = camCenter[0] + rMat[0] * xCam + rMat[3] * yCam + rMat[6] * zCam;
          const wy = camCenter[1] + rMat[1] * xCam + rMat[4] * yCam + rMat[7] * zCam;
          const wz = camCenter[2] + rMat[2] * xCam + rMat[5] * yCam + rMat[8] * zCam;
          if (wz >= -0.02 && wz <= 0.45) {
            depthPts.push([wx, wy, wz]);
          }
        }
      }

      if (ref.rgba) {
        const rp = idx * 4;
        const r = ref.rgba[rp] / 255;
        const g = ref.rgba[rp + 1] / 255;
        const b = ref.rgba[rp + 2] / 255;
        sumR += r;
        sumG += g;
        sumB += b;
        if (Math.max(r, g, b) - Math.min(r, g, b) > 0.12) {
          satR += r;
          satG += g;
          satB += b;
          satCnt++;
        }
      }

      for (let dy = -2; dy <= 2; dy++) {
        const ny = py + dy;
        if (ny < 0 || ny >= H) continue;
        const nRow = ny * W;
        for (let dx = -2; dx <= 2; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = px + dx;
          if (nx < 0 || nx >= W) continue;
          const nIdx = nRow + nx;
          if (visited[nIdx] === 0 && consensus[nIdx] > 0) {
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }
      }
    }

    const area = xs.length;
    if (area < 45 || area > maxNoiseArea) continue;

    // Depth-assisted 3D lifting when scale-aligned per-frame depthMap is available.
    if (depthPts.length >= 12) {
      const zs = depthPts.map((p) => p[2]).sort((a, b) => a - b);
      const zLow = zs[Math.floor(zs.length * 0.1)];
      const zHigh = zs[Math.min(zs.length - 1, Math.floor(zs.length * 0.96))];
      const lowerPts = depthPts.filter((p) => p[2] <= zLow + (zHigh - zLow) * 0.55);
      const dXs = lowerPts.map((p) => p[0]).sort((a, b) => a - b);
      const dYs = lowerPts.map((p) => p[1]).sort((a, b) => a - b);
      const medX = dXs[dXs.length >> 1];
      const medY = dYs[dYs.length >> 1];

      let bestPlane: SupportPlane | null = null;
      let bestZDiff = Infinity;
      for (const plane of planes) {
        const minX = boundsM ? Math.max(plane.minXM, boundsM[0]) : plane.minXM;
        const maxX = boundsM ? Math.min(plane.maxXM, boundsM[1]) : plane.maxXM;
        const minY = boundsM ? Math.max(plane.minYM, boundsM[2]) : plane.minYM;
        const maxY = boundsM ? Math.min(plane.maxYM, boundsM[3]) : plane.maxYM;
        if (medX < minX || medX > maxX || medY < minY || medY > maxY) continue;
        const dz = Math.abs(plane.zM - zLow);
        if (dz < bestZDiff) {
          bestZDiff = dz;
          bestPlane = plane;
        }
      }

      if (bestPlane && bestZDiff <= 0.05) {
        const estHeightM = Math.max(0.016, Math.min(0.23, zHigh - bestPlane.zM));
        const spanX = dXs[Math.floor(dXs.length * 0.9)] - dXs[Math.floor(dXs.length * 0.1)];
        const spanY = dYs[Math.floor(dYs.length * 0.9)] - dYs[Math.floor(dYs.length * 0.1)];
        const estDiamM = Math.max(0.024, Math.min(0.24, Math.max(spanX, spanY) * 1.05));
        const colorSignature: ColorSignature | undefined = ref.rgba
          ? {
              meanRgb: [sumR / area, sumG / area, sumB / area],
              accentRgb: satCnt > 0 ? [satR / satCnt, satG / satCnt, satB / satCnt] : undefined,
              saturatedFrac: satCnt / area,
            }
          : undefined;
        candidates.push({
          xM: medX,
          yM: medY,
          zM: bestPlane.zM,
          estimatedDiameterM: estDiamM,
          estimatedHeightM: estHeightM,
          occupancyScore: Math.min(1, 0.78 + Math.min(0.22, area / 1800)),
          supportPlaneId: bestPlane.id,
          colorSignature,
        });
        continue;
      }
    }

    // Locate the ground-contact pixel at bottom 94th percentile of the 2D silhouette.
    const sortedY = ys.slice().sort((a, b) => a - b);
    const vBot = sortedY[Math.min(sortedY.length - 1, Math.floor(sortedY.length * 0.94))];
    const bottomBandXs: number[] = [];
    for (let k = 0; k < area; k++) {
      if (ys[k] >= vBot - 5 && ys[k] <= maxV) {
        bottomBandXs.push(xs[k]);
      }
    }
    bottomBandXs.sort((a, b) => a - b);
    const uBot = bottomBandXs.length > 0 ? bottomBandXs[bottomBandXs.length >> 1] : (minU + maxU) * 0.5;

    // Pick matching horizontal support plane (highest elevated plane containing projection, else floor z=0).
    let chosenPt: [number, number, number] | null = null;
    let chosenPlane: SupportPlane | null = null;
    for (const plane of planes) {
      const minX = boundsM ? Math.max(plane.minXM, boundsM[0]) : plane.minXM;
      const maxX = boundsM ? Math.min(plane.maxXM, boundsM[1]) : plane.maxXM;
      const minY = boundsM ? Math.max(plane.minYM, boundsM[2]) : plane.minYM;
      const maxY = boundsM ? Math.min(plane.maxYM, boundsM[3]) : plane.maxYM;
      if (maxX <= minX || maxY <= minY) continue;
      const pt = unprojectPixelToPlaneZ(ref.pose, ref.intrinsics, uBot, vBot, plane.zM);
      if (!pt) continue;
      if (pt[0] < minX || pt[0] > maxX || pt[1] < minY || pt[1] > maxY) continue;
      chosenPt = pt;
      chosenPlane = plane;
      break;
    }
    if (!chosenPt || !chosenPlane) continue;

    const camDist = Math.hypot(
      chosenPt[0] - camCenter[0],
      chosenPt[1] - camCenter[1],
      chosenPt[2] - camCenter[2],
    );
    if (camDist < 0.1 || camDist > 1.75) continue;

    // Binary search physical height h above support plane so [x, y, z + h] projects to top row minV.
    let lo = 0.004;
    let hi = 0.25;
    for (let it = 0; it < 14; it++) {
      const mid = (lo + hi) * 0.5;
      const topProj = projectBoardPoint(ref.pose, ref.intrinsics, [
        chosenPt[0],
        chosenPt[1],
        chosenPlane.zM + mid,
      ]);
      if (topProj.zCam <= 0.04 || topProj.v > minV) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const estHeightM = (lo + hi) * 0.5;
    if (estHeightM < 0.016 || estHeightM > 0.23) continue;

    const estDiamM = Math.max(
      0.024,
      Math.min(0.24, ((maxU - minU + 1) * camDist) / Math.max(120, ref.intrinsics.fx)),
    );
    if (estDiamM > 0.22 && area > n * 0.08) continue;

    // Nudge ground contact ~25% of base radius along the horizontal camera ray so base center matches ground contact.
    const rayDx = chosenPt[0] - camCenter[0];
    const rayDy = chosenPt[1] - camCenter[1];
    const rayLen = Math.hypot(rayDx, rayDy);
    const nudgeM = Math.min(0.014, estDiamM * 0.16);
    const xM = rayLen > 1e-4 ? chosenPt[0] + (rayDx / rayLen) * nudgeM : chosenPt[0];
    const yM = rayLen > 1e-4 ? chosenPt[1] + (rayDy / rayLen) * nudgeM : chosenPt[1];

    const colorSignature: ColorSignature | undefined = ref.rgba
      ? {
          meanRgb: [sumR / area, sumG / area, sumB / area],
          accentRgb: satCnt > 0 ? [satR / satCnt, satG / satCnt, satB / satCnt] : undefined,
          saturatedFrac: satCnt / area,
        }
      : undefined;

    candidates.push({
      xM,
      yM,
      zM: chosenPlane.zM,
      estimatedDiameterM: estDiamM,
      estimatedHeightM: estHeightM,
      occupancyScore: Math.min(1, 0.72 + Math.min(0.28, area / 1800)),
      supportPlaneId: chosenPlane.id,
      colorSignature,
    });
  }

  return candidates;
}

function extractCandidateColorFromFrames(
  frames: BinaryMaskFrame[],
  masks: Uint8Array[],
  xM: number,
  yM: number,
  zM: number,
  diameterM: number,
  heightM: number,
): ColorSignature | undefined {
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let cnt = 0;
  let satR = 0;
  let satG = 0;
  let satB = 0;
  let satCnt = 0;
  const r = Math.max(0.025, diameterM * 0.55);

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (!f.rgba) continue;
    const pts: [number, number, number][] = [
      [xM - r, yM - r, zM],
      [xM + r, yM + r, zM],
      [xM - r, yM + r, zM + heightM],
      [xM + r, yM - r, zM + heightM],
    ];
    let minU = f.width;
    let maxU = 0;
    let minV = f.height;
    let maxV = 0;
    for (const pt of pts) {
      const p = projectBoardPoint(f.pose, f.intrinsics, pt);
      if (p.zCam <= 0.04) continue;
      minU = Math.min(minU, p.u);
      maxU = Math.max(maxU, p.u);
      minV = Math.min(minV, p.v);
      maxV = Math.max(maxV, p.v);
    }
    const x0 = Math.max(0, Math.floor(minU));
    const x1 = Math.min(f.width - 1, Math.ceil(maxU));
    const y0 = Math.max(0, Math.floor(minV));
    const y1 = Math.min(f.height - 1, Math.ceil(maxV));
    for (let y = y0; y <= y1; y += 2) {
      const row = y * f.width;
      for (let x = x0; x <= x1; x += 2) {
        if (masks[i][row + x] === 0) continue;
        const p = (row + x) * 4;
        const cr = f.rgba[p] / 255;
        const cg = f.rgba[p + 1] / 255;
        const cb = f.rgba[p + 2] / 255;
        sumR += cr;
        sumG += cg;
        sumB += cb;
        cnt++;
        if (Math.max(cr, cg, cb) - Math.min(cr, cg, cb) > 0.12) {
          satR += cr;
          satG += cg;
          satB += cb;
          satCnt++;
        }
      }
    }
  }

  if (cnt < 8) return undefined;
  return {
    meanRgb: [sumR / cnt, sumG / cnt, sumB / cnt],
    accentRgb: satCnt > 0 ? [satR / satCnt, satG / satCnt, satB / satCnt] : undefined,
    saturatedFrac: satCnt / cnt,
  };
}

function extractPeaksFromScoreGrid(
  grid: Float32Array,
  cols: number,
  rows: number,
  minX: number,
  minY: number,
  cellSizeM: number,
  threshold: number,
): { xM: number; yM: number; diameterM: number; score: number }[] {
  const visited = new Uint8Array(cols * rows);
  const queue = new Int32Array(cols * rows);
  const out: { xM: number; yM: number; diameterM: number; score: number }[] = [];

  for (let i = 0; i < cols * rows; i++) {
    if (grid[i] < threshold || visited[i] === 1) continue;

    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;

    const cells: { c: number; r: number; s: number }[] = [];
    while (head < tail) {
      const idx = queue[head++];
      const r = (idx / cols) | 0;
      const c = idx - r * cols;
      cells.push({ c, r, s: grid[idx] });

      const neighbors = [
        r > 0 ? idx - cols : -1,
        r < rows - 1 ? idx + cols : -1,
        c > 0 ? idx - 1 : -1,
        c < cols - 1 ? idx + 1 : -1,
      ];
      for (const nb of neighbors) {
        if (nb >= 0 && visited[nb] === 0 && grid[nb] >= threshold) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }

    const areaM2 = cells.length * cellSizeM * cellSizeM;
    // Ignore tiny speckle (< 14 mm equiv diameter).
    if (areaM2 < 0.00015) continue;

    // Only attempt splitting if blob is wide enough to hold multiple touching bases (> 54 mm equiv diameter)
    // AND contains distinct local maxima separated by a score valley (so single 50-60 mm hulls stay intact).
    const eqDiam = 2 * Math.sqrt(areaM2 / Math.PI);
    const localPeaks =
      eqDiam > 0.054
        ? findSeparatedPeaks(cells, grid, cols, rows, cellSizeM, 0.028)
        : [];

    if (localPeaks.length > 1) {
      for (const pk of localPeaks) {
        out.push({
          xM: minX + (pk.c + 0.5) * cellSizeM,
          yM: minY + (pk.r + 0.5) * cellSizeM,
          diameterM: Math.max(0.025, Math.min(0.06, eqDiam / Math.sqrt(localPeaks.length))),
          score: pk.s,
        });
      }
    } else {
      // Concentrate centroid on the dense visual-hull core so partial-arc silhouette tails do not skew base position.
      let maxS = 0;
      for (const cell of cells) {
        if (cell.s > maxS) maxS = cell.s;
      }
      const coreCutoff = maxS * 0.92;
      let wSum = 0;
      let cx = 0;
      let cy = 0;
      for (const cell of cells) {
        const baseW = cell.s * cell.s;
        const w = cell.s >= coreCutoff ? baseW * baseW : baseW * 0.15;
        wSum += w;
        cx += (cell.c + 0.5) * w;
        cy += (cell.r + 0.5) * w;
      }
      out.push({
        xM: minX + (cx / wSum) * cellSizeM,
        yM: minY + (cy / wSum) * cellSizeM,
        diameterM: Math.max(0.025, Math.min(0.16, eqDiam)),
        score: maxS,
      });
    }
  }

  return out;
}

function findSeparatedPeaks(
  cells: { c: number; r: number; s: number }[],
  grid: Float32Array,
  cols: number,
  rows: number,
  cellSizeM: number,
  minSepM: number,
): { c: number; r: number; s: number }[] {
  // Smooth score with a 3x3 box filter to locate interior peak maxima rather than fringe rim cells.
  const smooth = new Float32Array(cols * rows);
  for (const { c, r } of cells) {
    let sum = 0;
    let cnt = 0;
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        const nr = r + dr;
        const nc = c + dc;
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
          sum += grid[nr * cols + nc];
          cnt++;
        }
      }
    }
    smooth[r * cols + c] = cnt > 0 ? sum / cnt : 0;
  }

  const scored = cells
    .map(({ c, r }) => ({ c, r, s: smooth[r * cols + c], raw: grid[r * cols + c] }))
    .filter((pt) => pt.raw >= 0.72)
    .sort((a, b) => b.s - a.s);

  const minSepCellsSq = (minSepM / cellSizeM) ** 2;
  const peaks: { c: number; r: number; s: number }[] = [];

  for (const pt of scored) {
    // Reject rim slope cells that are strictly lower than a close neighbor.
    let isLocalMax = true;
    for (let dr = -1; dr <= 1 && isLocalMax; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        if (dr === 0 && dc === 0) continue;
        const nr = pt.r + dr;
        const nc = pt.c + dc;
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && smooth[nr * cols + nc] > pt.s + 0.015) {
          isLocalMax = false;
          break;
        }
      }
    }
    if (!isLocalMax) continue;

    // Accept the top peak, and any additional peak separated by both minSepM and a measurable valley dip.
    let validSecondary = peaks.length === 0;
    if (!validSecondary) {
      validSecondary = peaks.every((p) => {
        if ((p.c - pt.c) ** 2 + (p.r - pt.r) ** 2 < minSepCellsSq) return false;
        const steps = Math.max(4, Math.ceil(Math.hypot(p.c - pt.c, p.r - pt.r)));
        let minOnLine = Infinity;
        for (let k = 1; k < steps; k++) {
          const t = k / steps;
          const lc = Math.round(p.c + (pt.c - p.c) * t);
          const lr = Math.round(p.r + (pt.r - p.r) * t);
          minOnLine = Math.min(minOnLine, smooth[lr * cols + lc]);
        }
        return minOnLine < Math.min(p.s, pt.s) * 0.92;
      });
    }
    if (validSecondary) {
      peaks.push({ c: pt.c, r: pt.r, s: pt.s });
    }
  }
  return peaks;
}

function estimateColumnHeight(
  frames: BinaryMaskFrame[],
  masks: Uint8Array[],
  xM: number,
  yM: number,
  zBaseM: number,
  minViews: number,
  frameTerrainDepths?: Array<Float32Array | undefined>,
  occlusionEpsM = 0.012,
): number {
  let maxZ = 0;
  for (let h = 0.008; h <= 0.16; h += 0.004) {
    let seen = 0;
    let hits = 0;
    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      const proj = projectBoardPoint(f.pose, f.intrinsics, [xM, yM, zBaseM + h]);
      if (proj.zCam <= 0.04) continue;
      const px = Math.round(proj.u);
      const py = Math.round(proj.v);
      if (px < 0 || px >= f.width || py < 0 || py >= f.height) continue;
      const tDepth = frameTerrainDepths?.[i] ?? f.terrainDepthM;
      if (isPixelOccludedByTerrain(tDepth, f.width, f.height, px, py, proj.zCam, occlusionEpsM)) {
        continue;
      }
      seen++;
      // Check 3x3 neighborhood to tolerate slender banners/helmets.
      let found = false;
      for (let dy = -1; dy <= 1 && !found; dy++) {
        for (let dx = -1; dx <= 1 && !found; dx++) {
          const nx = px + dx;
          const ny = py + dy;
          if (nx >= 0 && nx < f.width && ny >= 0 && ny < f.height && masks[i][ny * f.width + nx] > 0) {
            found = true;
          }
        }
      }
      if (found) hits++;
    }
    const reqViews = Math.min(minViews, Math.max(1, seen));
    if (seen > 0 && seen >= reqViews && hits / seen >= 0.5) {
      maxZ = h;
    } else if (h > 0.024 && maxZ > 0) {
      break;
    }
  }
  return maxZ;
}

/**
 * Projects an accurate 3D upright cylinder (or oriented elliptical cylinder) silhouette into each
 * mask frame via ray-cylinder intersection, instead of zeroing a coarse 2D axis-aligned box.
 */
export function suppressCylinderInMasks(
  frames: BinaryMaskFrame[],
  masks: Uint8Array[],
  cx: number,
  cy: number,
  cz: number,
  radiusM: number,
  heightM: number,
  radiusYM = radiusM,
  yawRad = 0,
): void {
  const rx = Math.max(0.003, radiusM);
  const ry = Math.max(0.003, radiusYM);
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);

  const samplePts: [number, number, number][] = [];
  for (const dz of [0, heightM]) {
    for (let a = 0; a < 8; a++) {
      const ang = (Math.PI * 2 * a) / 8;
      const lx = Math.cos(ang) * rx;
      const ly = Math.sin(ang) * ry;
      samplePts.push([
        cx + lx * cosY - ly * sinY,
        cy + lx * sinY + ly * cosY,
        cz + dz,
      ]);
    }
  }

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const mask = masks[i];
    let minU = f.width;
    let maxU = -1;
    let minV = f.height;
    let maxV = -1;
    let anyInFront = false;
    for (const pt of samplePts) {
      const p = projectBoardPoint(f.pose, f.intrinsics, pt);
      if (p.zCam <= 0.04) continue;
      anyInFront = true;
      minU = Math.min(minU, Math.floor(p.u));
      maxU = Math.max(maxU, Math.ceil(p.u));
      minV = Math.min(minV, Math.floor(p.v));
      maxV = Math.max(maxV, Math.ceil(p.v));
    }
    if (!anyInFront) continue;
    minU = Math.max(0, minU);
    maxU = Math.min(f.width - 1, maxU);
    minV = Math.max(0, minV);
    maxV = Math.min(f.height - 1, maxV);
    if (maxU < minU || maxV < minV) continue;

    const { R } = f.pose;
    const cam = getCameraCenterInBoard(f.pose);
    const invFx = 1 / Math.max(1e-6, f.intrinsics.fx);
    const invFy = 1 / Math.max(1e-6, f.intrinsics.fy);

    const relX = cam[0] - cx;
    const relY = cam[1] - cy;
    const ox = (relX * cosY + relY * sinY) / rx;
    const oy = (-relX * sinY + relY * cosY) / ry;
    const oz = cam[2];

    const r0x = (R[0] * cosY + R[1] * sinY) / rx;
    const r0y = (-R[0] * sinY + R[1] * cosY) / ry;
    const r0z = R[2];
    const r1x = (R[3] * cosY + R[4] * sinY) / rx;
    const r1y = (-R[3] * sinY + R[4] * cosY) / ry;
    const r1z = R[5];
    const r2x = (R[6] * cosY + R[7] * sinY) / rx;
    const r2y = (-R[6] * sinY + R[7] * cosY) / ry;
    const r2z = R[8];

    const stepDx = r0x * invFx;
    const stepDy = r0y * invFx;
    const stepDz = r0z * invFx;

    for (let y = minV; y <= maxV; y++) {
      const row = y * f.width;
      const dCamY = (y + 0.5 - f.intrinsics.cy) * invFy;
      const dCamX0 = (minU + 0.5 - f.intrinsics.cx) * invFx;
      let dx = r0x * dCamX0 + r1x * dCamY + r2x;
      let dy = r0y * dCamX0 + r1y * dCamY + r2y;
      let dz = r0z * dCamX0 + r1z * dCamY + r2z;

      for (let x = minU; x <= maxU; x++) {
        if (mask[row + x] > 0) {
          const a = dx * dx + dy * dy;
          let tXy0 = -Infinity;
          let tXy1 = Infinity;
          let xyHit = true;
          if (a < 1e-10) {
            if (ox * ox + oy * oy > 1) xyHit = false;
          } else {
            const b = 2 * (ox * dx + oy * dy);
            const c = ox * ox + oy * oy - 1;
            const disc = b * b - 4 * a * c;
            if (disc < 0) {
              xyHit = false;
            } else {
              const sq = Math.sqrt(disc);
              tXy0 = (-b - sq) / (2 * a);
              tXy1 = (-b + sq) / (2 * a);
            }
          }

          if (xyHit) {
            let tZ0 = -Infinity;
            let tZ1 = Infinity;
            let zHit = true;
            if (Math.abs(dz) < 1e-8) {
              if (oz < cz || oz > cz + heightM) zHit = false;
            } else {
              const t1 = (cz - oz) / dz;
              const t2 = (cz + heightM - oz) / dz;
              tZ0 = Math.min(t1, t2);
              tZ1 = Math.max(t1, t2);
            }

            if (zHit) {
              const tEnter = Math.max(0.04, tXy0, tZ0);
              const tExit = Math.min(tXy1, tZ1);
              if (tEnter <= tExit) {
                mask[row + x] = 0;
              }
            }
          }
        }
        dx += stepDx;
        dy += stepDy;
        dz += stepDz;
      }
    }
  }
}

/**
 * Light iterative repulsion ensuring adjacent detected minis on the same floor don't physically overlap
 * beyond their base radii (preserves sub-cm contact accuracy in melee clusters).
 */
export function resolveBaseOverlaps(candidates: DetectedMiniCandidate[]): DetectedMiniCandidate[] {
  const out = candidates.map((c) => ({ ...c }));
  for (let iter = 0; iter < 6; iter++) {
    for (let i = 0; i < out.length; i++) {
      for (let j = i + 1; j < out.length; j++) {
        if (Math.abs(out[i].zM - out[j].zM) > 0.02) continue;
        const minDist = 0.5 * (out[i].estimatedDiameterM + out[j].estimatedDiameterM) * 0.9;
        const dx = out[j].xM - out[i].xM;
        const dy = out[j].yM - out[i].yM;
        const d = Math.hypot(dx, dy);
        if (d > 1e-5 && d < minDist) {
          const push = (minDist - d) * 0.5;
          const ux = dx / d;
          const uy = dy / d;
          out[i].xM -= ux * push;
          out[i].yM -= uy * push;
          out[j].xM += ux * push;
          out[j].yM += uy * push;
        }
      }
    }
  }
  return out;
}

/**
 * Computes the horizontal [minX, maxX, minY, maxY] ground region actually observed across sweep
 * frames, clamped to a generous padded perimeter around the mat (including marginal anchor tags
 * like Tag #0 on 44x60" Strike Force presets).
 */
export function computeSweepVisibleFloorBounds(
  frames: { width: number; height: number; intrinsics: CameraIntrinsics; pose: BoardCameraPose }[],
  preset: BoardPreset,
  marginM = 0.14,
): [number, number, number, number] {
  const [fullMinX, fullMaxX, fullMinY, fullMaxY] = getBattlefieldBoundsM(preset);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let hits = 0;

  for (const f of frames) {
    const cam = getCameraCenterInBoard(f.pose);
    for (let ry = 1; ry <= 5; ry++) {
      const v = (ry / 6) * (f.height - 1);
      for (let rx = 0; rx <= 6; rx++) {
        const u = (rx / 6) * (f.width - 1);
        const pt = unprojectPixelToPlaneZ(f.pose, f.intrinsics, u + 0.5, v + 0.5, 0);
        if (!pt) continue;
        const dist = Math.hypot(pt[0] - cam[0], pt[1] - cam[1], pt[2] - cam[2]);
        if (dist > 1.6) continue;
        minX = Math.min(minX, pt[0]);
        maxX = Math.max(maxX, pt[0]);
        minY = Math.min(minY, pt[1]);
        maxY = Math.max(maxY, pt[1]);
        hits++;
      }
    }
  }

  if (hits < 3 || !Number.isFinite(minX)) {
    return [fullMinX, fullMaxX, fullMinY, fullMaxY];
  }

  const bx0 = Math.max(fullMinX, minX - marginM);
  const bx1 = Math.min(fullMaxX, maxX + marginM);
  const by0 = Math.max(fullMinY, minY - marginM);
  const by1 = Math.min(fullMaxY, maxY + marginM);
  if (bx1 <= bx0 + 0.04 || by1 <= by0 + 0.04) {
    return [fullMinX, fullMaxX, fullMinY, fullMaxY];
  }
  return [bx0, bx1, by0, by1];
}

/**
 * Zeroes out projected AprilTag paper regions (including white quiet-zone border) from a binary
 * foreground mask so high-contrast fiducials never register as miniature foreground blobs.
 */
export function clearTagQuadsFromMask(
  mask: Uint8Array,
  width: number,
  height: number,
  pose: BoardCameraPose,
  K: CameraIntrinsics,
  tags: BoardTagSpec[],
): void {
  const expand = 1.34;
  for (const tag of tags) {
    const worldCorners = getTagBoardCorners(tag);
    const pts: { x: number; y: number }[] = [];
    let minU = width;
    let maxU = -1;
    let minV = height;
    let maxV = -1;
    let valid = true;

    for (const c of worldCorners) {
      const ex: [number, number, number] = [
        tag.xM + (c[0] - tag.xM) * expand,
        tag.yM + (c[1] - tag.yM) * expand,
        tag.zM + (c[2] - tag.zM) * expand,
      ];
      const p = projectBoardPoint(pose, K, ex);
      if (p.zCam <= 0.04) {
        valid = false;
        break;
      }
      pts.push({ x: p.u, y: p.v });
      if (p.u < minU) minU = p.u;
      if (p.u > maxU) maxU = p.u;
      if (p.v < minV) minV = p.v;
      if (p.v > maxV) maxV = p.v;
    }
    if (!valid) continue;

    const x0 = Math.max(0, Math.floor(minU));
    const x1 = Math.min(width - 1, Math.ceil(maxU));
    const y0 = Math.max(0, Math.floor(minV));
    const y1 = Math.min(height - 1, Math.ceil(maxV));
    if (x1 < x0 || y1 < y0) continue;

    const sign = (ax: number, ay: number, bx: number, by: number, px: number, py: number) =>
      (bx - ax) * (py - ay) - (by - ay) * (px - ax);

    for (let y = y0; y <= y1; y++) {
      const py = y + 0.5;
      const row = y * width;
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5;
        const s0 = sign(pts[0].x, pts[0].y, pts[1].x, pts[1].y, px, py);
        const s1 = sign(pts[1].x, pts[1].y, pts[2].x, pts[2].y, px, py);
        const s2 = sign(pts[2].x, pts[2].y, pts[3].x, pts[3].y, px, py);
        const s3 = sign(pts[3].x, pts[3].y, pts[0].x, pts[0].y, px, py);
        if ((s0 >= 0 && s1 >= 0 && s2 >= 0 && s3 >= 0) || (s0 <= 0 && s1 <= 0 && s2 <= 0 && s3 <= 0)) {
          mask[row + x] = 0;
        }
      }
    }
  }
}

/**
 * Computes a foreground mask from an RGBA sweep image.
 * If a matching empty-terrain baseline image is available (similar viewpoint), performs
 * illumination-normalized difference; otherwise adapts cleanly to dark cutting mats or general desks.
 */
export function computeForegroundMaskFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  baselineRgba?: Uint8ClampedArray | null,
): Uint8Array {
  return computeAdaptiveOrBaselineMask(rgba, width, height, baselineRgba, null);
}

function toFloat32ArrayOpt(v: Float32Array | number[] | undefined): Float32Array | undefined {
  if (!v) return undefined;
  return v instanceof Float32Array ? v : new Float32Array(v);
}

function toUint8ClampedOpt(v: Uint8ClampedArray | Uint8Array | number[] | undefined): Uint8ClampedArray | undefined {
  if (!v) return undefined;
  return v instanceof Uint8ClampedArray ? v : new Uint8ClampedArray(v);
}

const LOCALIZATION_MAX_WORK_DIM = 640;

function computeWorkDims(w: number, h: number, maxDim = LOCALIZATION_MAX_WORK_DIM): { w: number; h: number; scaled: boolean } {
  const maxSide = Math.max(w, h);
  if (maxSide <= maxDim || w <= 0 || h <= 0) return { w, h, scaled: false };
  const ratio = maxDim / maxSide;
  return {
    w: Math.max(16, Math.round(w * ratio)),
    h: Math.max(16, Math.round(h * ratio)),
    scaled: true,
  };
}

function scaleCameraIntrinsics(K: CameraIntrinsics, nw: number, nh: number): CameraIntrinsics {
  const sx = nw / Math.max(1, K.width);
  const sy = nh / Math.max(1, K.height);
  return {
    ...K,
    fx: K.fx * sx,
    fy: K.fy * sy,
    cx: K.cx * sx,
    cy: K.cy * sy,
    width: nw,
    height: nh,
  };
}

function downscaleRgbaNearest(src: Uint8ClampedArray, sw: number, sh: number, dw: number, dh: number): Uint8ClampedArray {
  if (sw === dw && sh === dh) return src;
  const out = new Uint8ClampedArray(dw * dh * 4);
  const xScale = sw / dw;
  const yScale = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.floor((y + 0.5) * yScale));
    const sRow = sy * sw;
    const dRow = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.floor((x + 0.5) * xScale));
      const sp = (sRow + sx) * 4;
      const dp = (dRow + x) * 4;
      out[dp] = src[sp];
      out[dp + 1] = src[sp + 1];
      out[dp + 2] = src[sp + 2];
      out[dp + 3] = src[sp + 3];
    }
  }
  return out;
}

function downscaleFloat32Nearest(
  src: Float32Array | undefined,
  sw: number,
  sh: number,
  dw: number,
  dh: number,
): Float32Array | undefined {
  if (!src || (sw === dw && sh === dh)) return src;
  if (src.length < sw * sh) return undefined;
  const out = new Float32Array(dw * dh);
  const xScale = sw / dw;
  const yScale = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.floor((y + 0.5) * yScale));
    const sRow = sy * sw;
    const dRow = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.floor((x + 0.5) * xScale));
      out[dRow + x] = src[sRow + sx];
    }
  }
  return out;
}

/**
 * End-to-end localization runner executed identically on either:
 *   - Local Phone WebGPU/CPU, OR
 *   - Remote Desktop Compute Peer (via P2P WebRTC RPC).
 */
export async function executeLocalizationJob(
  req: TerrainAwareLocalizationRequest,
  matcher: DinoV2Matcher,
  computeBackend: LocalizationResult['computeBackend'],
  onProgress?: (msg: string) => void,
  options: ExecuteLocalizationOptions = {},
): Promise<LocalizationResult> {
  const t0 = performance.now();
  const collectTrace = Boolean(options.collectDebugTrace || req.collectDebugTrace);
  const preset = getBoardPreset(req.boardPresetId);

  onProgress?.(`Decoding ${req.sweepFrames.length} calibrated sweep frames...`);
  const decodedSweeps: BinaryMaskFrame[] = [];
  const frameTraces: LocalizationFrameDebugTrace[] = [];
  let fgSum = 0;

  const terrainPieces = options.terrainPieces ?? req.terrainPieces;
  const fallbackBoxes =
    terrainPieces && terrainPieces.length > 0
      ? extractTerrainBoxesFromPieces(terrainPieces, req.supportPlanes)
      : req.supportPlanes.some((p) => p.zM > 0.01)
        ? extractTerrainBoxesFromPieces([], req.supportPlanes)
        : [];

  const decodeFrame = options.decodeDataUrl ?? decodeDataUrlToRgba;
  const locMode = options.localizationMode ?? 'full';

  // Fast-path: Post-Placement Single-Model Fine-Tuning (`mode: 'finetune'`).
  // Skips empty-board baseline subtraction, full-board space carving, and DINOv2 completely,
  // running high-res mask-free 3-channel white-balanced SH2 + 3x3 Sobel edge LM within ±25mm / ±25°.
  if (locMode === 'finetune' && req.existingUnits && req.existingUnits.length > 0) {
    const targetFilter = req.selectedUnitIds && req.selectedUnitIds.length > 0 ? new Set(req.selectedUnitIds) : null;
    const targetUnits = req.existingUnits.filter((u) => !targetFilter || targetFilter.has(u.id));
    if (targetUnits.length > 0 && req.sweepFrames.length > 0) {
      onProgress?.(`Fine-tuning ${targetUnits[0].label} on ${req.sweepFrames.length} crisp shot(s)...`);
      for (let sIdx = 0; sIdx < req.sweepFrames.length; sIdx++) {
        const sf = req.sweepFrames[sIdx];
        const rawRgba = await decodeFrame(sf.jpegDataUrl, sf.width, sf.height);
        const safeK = sanitizeCameraIntrinsicsDistortion(sf.intrinsics);
        const dims = computeWorkDims(sf.width, sf.height, 720);
        const workW = dims.w;
        const workH = dims.h;
        const workK = dims.scaled ? scaleCameraIntrinsics(safeK, workW, workH) : safeK;
        const rgba = dims.scaled ? downscaleRgbaNearest(rawRgba, sf.width, sf.height, workW, workH) : rawRgba;
        const emptyMask = new Uint8Array(workW * workH);
        decodedSweeps.push({
          width: workW,
          height: workH,
          mask: emptyMask,
          intrinsics: workK,
          pose: sf.pose,
          rgba,
        });
      }

      const outUnits = req.existingUnits.map((u) => ({ ...u }));
      let matchedFine = 0;
      const fineTraces: LocalizationUnitDebugTrace[] = [];

      for (let ui = 0; ui < outUnits.length; ui++) {
        const before = req.existingUnits[ui];
        const u = outUnits[ui];
        const isTarget = !targetFilter || targetFilter.has(u.id);
        const splatBuf =
          (u.glbHash ? options.splatBuffersByKey?.get(u.glbHash) : undefined) ??
          options.splatBuffersByKey?.get(u.assetId);
        let splatRefinement: LocalizationUnitDebugTrace['splatRefinement'];

        if (isTarget && splatBuf && splatBuf.count > 0) {
          const fp = getEffectiveFootprintM(u);
          const widthM = Math.max(fp.widthM, u.footprintWidthM ?? 0);
          const depthM = Math.max(fp.depthM, u.footprintDepthM ?? 0);
          const fineOpts = {
            initialX: u.xM,
            initialY: u.yM,
            zM: u.zM,
            initialYawRad: u.yawRad,
            widthM,
            depthM,
            heightM: u.heightM,
            mode: 'finetune' as const,
            maskFree: true,
            maxShiftM: 0.025,
            maxYawDeltaRad: 0.42,
            fineRoiSize: 112,
            maxSplats: 4200,
            maxFrames: Math.min(4, decodedSweeps.length),
            iterations: 10,
            collectDebugTrace: collectTrace,
          };
          const sr = options.useWebGpuRefiner
            ? await refineSplatPoseAsync(splatBuf, decodedSweeps, fineOpts)
            : refineSplatPoseIComMa(splatBuf, decodedSweeps, fineOpts);
          if (sr.combinedScore > 0.15) {
            u.xM = sr.xM;
            u.yM = sr.yM;
            u.yawRad = sr.yawRad;
            u.confidence = Math.min(0.99, Math.max(u.confidence, sr.photometricScore));
            matchedFine++;
          }
          if (collectTrace) {
            splatRefinement = {
              initialX: before.xM,
              initialY: before.yM,
              initialYawRad: before.yawRad,
              widthM,
              depthM,
              heightM: u.heightM,
              maxYawDeltaRad: 0.42,
              photometricScore: sr.photometricScore,
              iouScore: sr.iouScore,
              combinedScore: sr.combinedScore,
              iterations: sr.iterations,
              trace: sr.debugTrace,
            };
          }
        }
        if (collectTrace) {
          fineTraces.push({
            unitId: before.id,
            label: before.label,
            assetId: before.assetId,
            glbHash: before.glbHash,
            wasSelected: isTarget,
            hadSplatBuffer: Boolean(splatBuf && splatBuf.count > 0),
            hadAssetTemplates: false,
            beforePose: { xM: before.xM, yM: before.yM, zM: before.zM, yawRad: before.yawRad, confidence: before.confidence },
            matchedDetIndex: isTarget ? 0 : null,
            ...(splatRefinement ? { splatRefinement } : {}),
            afterPose: { xM: u.xM, yM: u.yM, zM: u.zM, yawRad: u.yawRad, confidence: u.confidence },
          });
        }
      }

      const camSpreadFine = computeCameraSpreadM(decodedSweeps);
      return {
        jobId: req.jobId,
        siteId: req.siteId,
        units: outUnits,
        computeBackend,
        elapsedMs: Math.round(performance.now() - t0),
        diagnostics: {
          framesUsed: decodedSweeps.length,
          foregroundPixelsAvg: 0,
          clustersFound: targetUnits.length,
          matchedUnits: matchedFine,
          dinov2Used: false,
          searchBoundsM: getBattlefieldBoundsM(preset),
          baselineMatchedFrames: 0,
          camSpreadM: Math.round(camSpreadFine * 1000) / 1000,
          clusters: targetUnits.map((u) => ({
            xM: Math.round(u.xM * 1000) / 1000,
            yM: Math.round(u.yM * 1000) / 1000,
            zM: Math.round(u.zM * 1000) / 1000,
            diameterM: Math.round((u.footprintWidthM ?? 0.04) * 1000) / 1000,
            heightM: Math.round(u.heightM * 1000) / 1000,
            occ: 1,
          })),
        },
        ...(collectTrace
          ? { debugTrace: { frames: [], clustersAll: [], unitTraces: fineTraces } }
          : {}),
      };
    }
  }

  // Decode baseline frames if provided, sanitizing runaway distortion & capping working dims to 640 px.
  const baselineImages = await Promise.all(
    req.baselineFrames.map(async (bf) => {
      const rawImg = await decodeFrame(bf.jpegDataUrl, bf.width, bf.height);
      const safeK = sanitizeCameraIntrinsicsDistortion(bf.intrinsics);
      const dims = computeWorkDims(bf.width, bf.height);
      const img = dims.scaled ? downscaleRgbaNearest(rawImg, bf.width, bf.height, dims.w, dims.h) : rawImg;
      const intrinsics = dims.scaled ? scaleCameraIntrinsics(safeK, dims.w, dims.h) : safeK;
      return {
        pose: bf.pose,
        intrinsics,
        width: dims.w,
        height: dims.h,
        camCenter: getCameraCenterInBoard(bf.pose),
        img,
      };
    }),
  );

  let baselineMatchedFrames = 0;
  for (let sIdx = 0; sIdx < req.sweepFrames.length; sIdx++) {
    const sf = req.sweepFrames[sIdx];
    const rawRgba = await decodeFrame(sf.jpegDataUrl, sf.width, sf.height);
    const safeK = sanitizeCameraIntrinsicsDistortion(sf.intrinsics);
    const dims = computeWorkDims(sf.width, sf.height);
    const workW = dims.w;
    const workH = dims.h;
    const workK = dims.scaled ? scaleCameraIntrinsics(safeK, workW, workH) : safeK;
    const rgba = dims.scaled ? downscaleRgbaNearest(rawRgba, sf.width, sf.height, workW, workH) : rawRgba;
    const camC = getCameraCenterInBoard(sf.pose);

    const rawTerrainDepthM = options.terrainDepthByFrame?.[sIdx] ?? toFloat32ArrayOpt(sf.terrainDepthM);
    const terrainDepthM =
      (dims.scaled ? downscaleFloat32Nearest(rawTerrainDepthM, sf.width, sf.height, workW, workH) : rawTerrainDepthM) ??
      (fallbackBoxes.length > 0
        ? rasterizePureTsTerrainDepthMap(workW, workH, sf.pose, workK, fallbackBoxes)
        : undefined);
    const rawTerrainRgb = options.terrainRgbByFrame?.[sIdx] ?? toUint8ClampedOpt(sf.terrainRgb);
    const terrainRgb =
      rawTerrainRgb && dims.scaled
        ? downscaleRgbaNearest(rawTerrainRgb, sf.width, sf.height, workW, workH)
        : rawTerrainRgb;
    const rawDepthMap = options.depthMapByFrame?.[sIdx] ?? toFloat32ArrayOpt(sf.depthMap);
    const depthMap = dims.scaled ? downscaleFloat32Nearest(rawDepthMap, sf.width, sf.height, workW, workH) : rawDepthMap;
    const rawAlphaMask = options.alphaMaskByFrame?.[sIdx] ?? toFloat32ArrayOpt(sf.alphaMask);
    let alphaMask = dims.scaled ? downscaleFloat32Nearest(rawAlphaMask, sf.width, sf.height, workW, workH) : rawAlphaMask;

    // Pick closest calibrated baseline view within 0.45 m.
    let bestBase: (typeof baselineImages)[number] | null = null;
    let bestBaseIdx: number | null = null;
    let bestDist = 0.45;
    for (let bi = 0; bi < baselineImages.length; bi++) {
      const b = baselineImages[bi];
      const d = Math.hypot(
        camC[0] - b.camCenter[0],
        camC[1] - b.camCenter[1],
        camC[2] - b.camCenter[2],
      );
      if (d < bestDist) {
        bestDist = d;
        bestBase = b;
        bestBaseIdx = bi;
      }
    }

    let mask = computeTerrainAwareForegroundMask({
      currRgba: rgba,
      currPose: sf.pose,
      currK: workK,
      width: workW,
      height: workH,
      terrainDepthM,
      terrainRgb,
      baselineRgba: bestBase?.img ?? null,
      baselinePose: bestBase?.pose ?? null,
      baselineK: bestBase?.intrinsics ?? null,
      baselineWidth: bestBase?.width,
      baselineHeight: bestBase?.height,
    });
    if (bestBase) {
      baselineMatchedFrames++;
    }

    const countMask = (m: Uint8Array) => {
      let s = 0;
      for (let i = 0; i < m.length; i++) s += m[i];
      return s;
    };
    const fgPixelsBeforeMatting = collectTrace ? countMask(mask) : 0;

    if (options.refineMasksWithMatting && !alphaMask) {
      const refined = refineInstanceMatteFallback(rgba, mask, workW, workH);
      alphaMask = refined.alphaMask;
      mask = refined.mask;
    }

    const fgPixelsAfterMatting = collectTrace ? countMask(mask) : 0;

    // Remove projected AprilTags + white border paper from foreground mask before 3D carving.
    clearTagQuadsFromMask(mask, workW, workH, sf.pose, workK, getBoardTrackingTags(preset));

    const count = countMask(mask);
    fgSum += count;

    if (collectTrace) {
      frameTraces.push({
        frameIndex: sf.frameIndex,
        width: workW,
        height: workH,
        pose: {
          R: sf.pose.R.slice(),
          t: [...sf.pose.t] as [number, number, number],
          reprojErrorPx: sf.pose.reprojErrorPx,
          visibleTagIds: sf.pose.visibleTagIds.slice(),
          timestampMs: sf.pose.timestampMs,
        },
        intrinsics: { ...workK },
        matchedBaselineIndex: bestBaseIdx,
        matchedBaselineDistM: bestBase ? Math.round(bestDist * 10000) / 10000 : null,
        hadTerrainDepth: Boolean(terrainDepthM),
        hadTerrainRgb: Boolean(terrainRgb),
        hadDepthMap: Boolean(depthMap),
        hadAlphaMask: Boolean(alphaMask),
        fgPixelsBeforeMatting,
        fgPixelsAfterMatting,
        fgPixelsFinal: count,
        maskRle: encodeBinaryMaskRle(mask, workW, workH),
      });
    }

    decodedSweeps.push({
      width: workW,
      height: workH,
      mask,
      intrinsics: workK,
      pose: sf.pose,
      rgba,
      terrainDepthM,
      terrainRgb,
      depthMap,
      alphaMask,
    });
  }

  onProgress?.('Running multi-view support-plane space carving...');
  const isDesk = preset.id === 'letter-8.5x11';
  const searchBoundsM = computeSweepVisibleFloorBounds(decodedSweeps, preset);
  const searchAreaM2 = Math.max(0.01, (searchBoundsM[1] - searchBoundsM[0]) * (searchBoundsM[3] - searchBoundsM[2]));
  const adaptiveCellSizeM = Math.max(isDesk ? 0.004 : 0.005, Math.sqrt(searchAreaM2 / 40_000));
  const camSpreadM = computeCameraSpreadM(decodedSweeps);
  const detected = localizeMinisFromMasks(decodedSweeps, req.supportPlanes, {
    cellSizeM: adaptiveCellSizeM,
    boundsM: searchBoundsM,
    terrainPieces,
  });

  // Single-Model 3-Photo Reticle Fast-Path: when a reticle seed is provided (or triangulated from
  // the 3 shots' crosshair rays), inject a direct 3D candidate if baseline carving missed it or
  // no empty-board baseline existed, and optionally segment its tight ROI with SlimSAM!
  let reticleUsedMaskFree = false;
  if (locMode === 'single-reticle' && req.existingUnits && req.existingUnits.length > 0) {
    const selFilter = req.selectedUnitIds?.length ? new Set(req.selectedUnitIds) : null;
    const singleU = req.existingUnits.find((u) => !selFilter || selFilter.has(u.id));
    if (singleU) {
      const planeZ = singleU.zM + singleU.heightM * 0.4;
      const seed =
        options.reticleSeedM ??
        triangulateReticleTargetOnPlane(decodedSweeps, planeZ) ??
        null;
      if (seed) {
        const nearbyCarved = detected.filter((d) => Math.hypot(d.xM - seed.xM, d.yM - seed.yM) <= 0.14);
        if (nearbyCarved.length > 0 && baselineMatchedFrames > 0) {
          // Keep only carved clusters near the user's 3-shot crosshair so far desk clutter is ignored.
          detected.length = 0;
          detected.push(...nearbyCarved);
        } else {
          const fp = getEffectiveFootprintM(singleU);
          const seedDet: DetectedMiniCandidate = {
            xM: seed.xM,
            yM: seed.yM,
            zM: options.reticleSeedM?.zM ?? singleU.zM,
            estimatedDiameterM: fp.nominalDiamM,
            estimatedHeightM: singleU.heightM,
            occupancyScore: 0.92,
            supportPlaneId: 'reticle-seed',
          };
          // Replace noisy un-baselined clusters strictly with the user's reticle-triangulated target!
          detected.length = 0;
          detected.push(seedDet);
          // Populate prompted local segmentation masks around the reticle seed (SlimSAM on WebGPU or GrabCut)
          if (options.usePromptedSegmentation) {
            const seg = getSharedPromptedSegmenter();
            for (const f of decodedSweeps) {
              if (!f.rgba) continue;
              const prompt = computePromptFrom3dTarget(f.pose, f.intrinsics, f.width, f.height, {
                xM: seedDet.xM,
                yM: seedDet.yM,
                zM: seedDet.zM,
                radiusM: fp.nominalDiamM * 0.55,
                heightM: singleU.heightM,
              });
              if (!prompt) continue;
              const segRes = await seg.segmentPromptedRoi(
                f.rgba, f.width, f.height, prompt.roi, prompt.positivePoints, prompt.negativePoints,
                { existingMask: f.mask, useNeural: true },
              );
              if (segRes.fgPixels >= 24) {
                f.mask = segRes.mask;
                f.alphaMask = segRes.alphaMask;
              }
            }
          } else if (baselineMatchedFrames === 0) {
            reticleUsedMaskFree = true;
          }
        }
      }
    }
  }
  const clusterSummary = detected.slice(0, 8).map((d) => ({
    xM: Math.round(d.xM * 1000) / 1000,
    yM: Math.round(d.yM * 1000) / 1000,
    zM: Math.round(d.zM * 1000) / 1000,
    diameterM: Math.round(d.estimatedDiameterM * 1000) / 1000,
    heightM: Math.round(d.estimatedHeightM * 1000) / 1000,
    occ: Math.round(d.occupancyScore * 100) / 100,
  }));

  const wantsPatches = req.candidateAssets.some((a) =>
    a.templates?.some((t) => Boolean(t.patchTokens && t.patchTokens.length > 0)),
  );
  const buildObservationsForDet = async (
    det: DetectedMiniCandidate,
    footprint?: CropBoxFootprint,
  ): Promise<FoundPoseCropObservation[]> => {
    const crops = extractBestMiniCrops(decodedSweeps, det, 4, footprint);
    const obs: FoundPoseCropObservation[] = [];
    for (const crop of crops) {
      if (wantsPatches && typeof matcher.embedCanvasWithPatches === 'function') {
        const res = await matcher.embedCanvasWithPatches(crop.canvas);
        obs.push({
          cameraAzimuthRad: crop.cameraAzimuthRad,
          cameraElevationDeg: crop.cameraElevationDeg,
          embedding: res.embedding,
          cropRect: crop.cropRect,
          pose: crop.pose,
          intrinsics: crop.intrinsics,
          patchGridSize: res.gridSize,
          patchTokens: res.patchTokens,
          patchFgMask: crop.patchFgMask,
        });
      } else {
        const embedding = await matcher.embedCanvas(crop.canvas);
        obs.push({
          cameraAzimuthRad: crop.cameraAzimuthRad,
          cameraElevationDeg: crop.cameraElevationDeg,
          embedding,
          cropRect: crop.cropRect,
          pose: crop.pose,
          intrinsics: crop.intrinsics,
          patchFgMask: crop.patchFgMask,
        });
      }
    }
    return obs;
  };

  if (req.existingUnits !== undefined) {
    if (req.existingUnits.length === 0 || detected.length === 0) {
      return {
        jobId: req.jobId,
        siteId: req.siteId,
        units: req.existingUnits.map((u) => ({ ...u })),
        computeBackend,
        elapsedMs: Math.round(performance.now() - t0),
        diagnostics: {
          framesUsed: decodedSweeps.length,
          foregroundPixelsAvg: decodedSweeps.length > 0 ? Math.round(fgSum / decodedSweeps.length) : 0,
          clustersFound: detected.length,
          matchedUnits: 0,
          dinov2Used: false,
          searchBoundsM,
          baselineMatchedFrames,
          camSpreadM: Math.round(camSpreadM * 1000) / 1000,
          clusters: clusterSummary,
        },
        ...(collectTrace
          ? {
              debugTrace: {
                frames: frameTraces,
                clustersAll: detected,
                unitTraces: req.existingUnits.map((u) => ({
                  unitId: u.id,
                  label: u.label,
                  assetId: u.assetId,
                  glbHash: u.glbHash,
                  wasSelected: !req.selectedUnitIds?.length || req.selectedUnitIds.includes(u.id),
                  hadSplatBuffer: Boolean(
                    (u.glbHash ? options.splatBuffersByKey?.get(u.glbHash) : undefined) ??
                      options.splatBuffersByKey?.get(u.assetId),
                  ),
                  hadAssetTemplates: false,
                  beforePose: { xM: u.xM, yM: u.yM, zM: u.zM, yawRad: u.yawRad, confidence: u.confidence },
                  matchedDetIndex: null,
                  afterPose: { xM: u.xM, yM: u.yM, zM: u.zM, yawRad: u.yawRad, confidence: u.confidence },
                })),
              },
            }
          : {}),
      };
    }

    let dinov2Used = false;
    const assetById = new Map<string, FoundPoseAssetMeta>(req.candidateAssets.map((a) => [a.id, a]));
    const targetFilter = req.selectedUnitIds && req.selectedUnitIds.length > 0 ? new Set(req.selectedUnitIds) : null;
    const movableUnits = req.existingUnits.filter((u) => !targetFilter || targetFilter.has(u.id));
    const movableTemplateUnits = movableUnits.filter(
      (u) => (assetById.get(u.assetId)?.templates?.length ?? 0) > 0,
    );
    const hasUnitTemplates = movableTemplateUnits.length > 0;
    const allMovableHaveSplats =
      Boolean(options.splatBuffersByKey && options.splatBuffersByKey.size > 0) &&
      movableUnits.length > 0 &&
      movableUnits.every((u) => {
        const sb =
          (u.glbHash ? options.splatBuffersByKey!.get(u.glbHash) : undefined) ??
          options.splatBuffersByKey!.get(u.assetId);
        return Boolean(sb && sb.count > 0);
      });
    // Single-unit 3DGS fast-path: direct 3DGS cluster scoring + 360-deg iComMa refinement
    // removes multi-model ambiguity without loading/running ViT-S DINOv2 on every cluster crop.
    const skipDinov2ForSingleSplat =
      allMovableHaveSplats && (movableUnits.length === 1 || detected.length === 1);
    if (req.useDinov2 && hasUnitTemplates && !skipDinov2ForSingleSplat) {
      try {
        await matcher.ensureLoaded(onProgress);
        dinov2Used = true;
      } catch {
        dinov2Used = false;
      }
    }

    const detObs: Array<FoundPoseCropObservation[] | null> = [];
    const detObsByUnitId = new Map<string, Array<FoundPoseCropObservation[] | null>>();
    if (dinov2Used) {
      const obsByProfileKey = new Map<string, Array<FoundPoseCropObservation[] | null>>();
      for (const u of movableTemplateUnits) {
        const asset = assetById.get(u.assetId);
        const fp = getEffectiveFootprintM(u);
        const widthM = Math.max(fp.widthM, u.footprintWidthM ?? 0, asset?.footprintWidthM ?? 0);
        const depthM = Math.max(fp.depthM, u.footprintDepthM ?? 0, asset?.footprintDepthM ?? 0);
        const heightM = Math.max(u.heightM, asset?.heightM ?? 0);
        const profileKey = `${Math.round(Math.max(widthM, depthM) * 200)}x${Math.round(heightM * 200)}`;
        let obsList = obsByProfileKey.get(profileKey);
        if (!obsList) {
          obsList = [];
          for (let j = 0; j < detected.length; j++) {
            obsList.push(await buildObservationsForDet(detected[j], { widthM, depthM, heightM }));
          }
          obsByProfileKey.set(profileKey, obsList);
        }
        detObsByUnitId.set(u.id, obsList);
      }
    }

    const { units, matchedCount, matchedIndices, visualMatchedIndices, unitMatchDetails } = relocatePlacedUnitsCore(
      req.existingUnits,
      detected,
      assetById,
      dinov2Used ? { matcher, detObs, detObsByUnitId } : undefined,
      getBattlefieldBoundsM(preset),
      req.selectedUnitIds,
      options.splatBuffersByKey && options.splatBuffersByKey.size > 0
        ? { frames: decodedSweeps, splatBuffersByKey: options.splatBuffersByKey }
        : undefined,
    );

    const refineOptions: ExecuteLocalizationOptions = collectTrace
      ? { ...options, collectDebugTrace: true }
      : options;
    const refineTraceByUnit = new Map<
      number,
      {
        splatRefinement?: LocalizationUnitDebugTrace['splatRefinement'];
        renderCompareRefinement?: LocalizationUnitDebugTrace['renderCompareRefinement'];
      }
    >();
    if (options.useRenderCompare !== false && decodedSweeps.length > 0 && matchedIndices.length > 0) {
      for (const ui of matchedIndices) {
        const u = units[ui];
        const splatBuf =
          (u.glbHash ? options.splatBuffersByKey?.get(u.glbHash) : undefined) ??
          options.splatBuffersByKey?.get(u.assetId);
        const fp = getEffectiveFootprintM(u);
        const widthM = Math.max(fp.widthM, u.footprintWidthM ?? 0);
        const depthM = Math.max(fp.depthM, u.footprintDepthM ?? 0);

        // Optional SlimSAM prompted local segmentation if baseline mask is weak on this matched cluster
        if (options.usePromptedSegmentation && splatBuf && splatBuf.count > 0) {
          const seg = getSharedPromptedSegmenter();
          for (const f of decodedSweeps) {
            if (!f.rgba) continue;
            const prompt = computePromptFrom3dTarget(f.pose, f.intrinsics, f.width, f.height, {
              xM: u.xM,
              yM: u.yM,
              zM: u.zM,
              radiusM: Math.max(widthM, depthM) * 0.55,
              heightM: u.heightM,
            });
            if (!prompt) continue;
            const rw = prompt.roi.x1 - prompt.roi.x0 + 1;
            const rh = prompt.roi.y1 - prompt.roi.y0 + 1;
            let curFg = 0;
            for (let y = prompt.roi.y0; y <= prompt.roi.y1; y++) {
              const row = y * f.width;
              for (let x = prompt.roi.x0; x <= prompt.roi.x1; x++) {
                if (f.mask[row + x] > 0) curFg++;
              }
            }
            if (curFg < rw * rh * 0.16) {
              const segRes = await seg.segmentPromptedRoi(
                f.rgba, f.width, f.height, prompt.roi, prompt.positivePoints, prompt.negativePoints,
                { existingMask: f.mask, useNeural: true },
              );
              if (segRes.fgPixels >= 24) {
                f.mask = segRes.mask;
                f.alphaMask = segRes.alphaMask;
              }
            }
          }
        }

        // Optional XFeat 2D-3D planar SE(2) keypoint PnP prior (handles heavy occlusion & look-alike minis)
        let extraYawHypothesesRad: number[] | undefined;
        if (options.useXfeatPnp && splatBuf && splatBuf.count > 0) {
          try {
            const xfeat = getSharedXFeatKeypointEngine();
            const kpPose = await xfeat.estimatePoseForSplatModel(
              u.glbHash ?? u.assetId,
              splatBuf,
              { widthM, depthM, heightM: u.heightM },
              decodedSweeps,
              u.zM,
              { searchCenterM: { xM: u.xM, yM: u.yM, maxRadiusM: 0.06 }, useNeural: true, maxFrames: 3 },
            );
            if (kpPose && kpPose.inliers >= 4) {
              extraYawHypothesesRad = [kpPose.yawRad];
            }
          } catch {
            // non-fatal; proceed with 3DGS LM refinement
          }
        }

        if (splatBuf && splatBuf.count > 0 && (options.useWebGpuRefiner || extraYawHypothesesRad || reticleUsedMaskFree)) {
          const initialX = u.xM;
          const initialY = u.yM;
          const initialYawRad = u.yawRad;
          const sOpts = {
            initialX,
            initialY,
            zM: u.zM,
            initialYawRad,
            widthM,
            depthM,
            heightM: u.heightM,
            maxShiftM: reticleUsedMaskFree ? 0.045 : 0.028,
            maxYawDeltaRad: Math.PI,
            checkFlip180: true,
            maskFree: reticleUsedMaskFree,
            extraYawHypothesesRad,
            maxFrames: 6,
            collectDebugTrace: collectTrace,
          };
          const sr = options.useWebGpuRefiner
            ? await refineSplatPoseAsync(splatBuf, decodedSweeps, sOpts)
            : refineSplatPoseIComMa(splatBuf, decodedSweeps, sOpts);
          if (sr.combinedScore > 0.12) {
            u.xM = sr.xM;
            u.yM = sr.yM;
            u.yawRad = sr.yawRad;
          }
          if (collectTrace) {
            refineTraceByUnit.set(ui, {
              splatRefinement: {
                initialX,
                initialY,
                initialYawRad,
                widthM,
                depthM,
                heightM: u.heightM,
                maxYawDeltaRad: Math.PI,
                photometricScore: sr.photometricScore,
                iouScore: sr.iouScore,
                combinedScore: sr.combinedScore,
                iterations: sr.iterations,
                trace: sr.debugTrace,
              },
            });
          }
        } else {
          const rTrace = refineLocalizedUnitPose(u, decodedSweeps, visualMatchedIndices.has(ui), refineOptions);
          if (collectTrace && rTrace) {
            refineTraceByUnit.set(ui, rTrace);
          }
        }
      }
    }

    let debugTrace: LocalizationDebugTrace | undefined;
    if (collectTrace) {
      const unitTraces: LocalizationUnitDebugTrace[] = req.existingUnits.map((before, ui) => {
        const after = units[ui];
        const matchMeta = unitMatchDetails.get(ui);
        const rTrace = refineTraceByUnit.get(ui);
        const splatBuf =
          (before.glbHash ? options.splatBuffersByKey?.get(before.glbHash) : undefined) ??
          options.splatBuffersByKey?.get(before.assetId);
        return {
          unitId: before.id,
          label: before.label,
          assetId: before.assetId,
          glbHash: before.glbHash,
          wasSelected: !targetFilter || targetFilter.has(before.id),
          hadSplatBuffer: Boolean(splatBuf && splatBuf.count > 0),
          hadAssetTemplates: (assetById.get(before.assetId)?.templates?.length ?? 0) > 0,
          beforePose: {
            xM: before.xM,
            yM: before.yM,
            zM: before.zM,
            yawRad: before.yawRad,
            confidence: before.confidence,
          },
          matchedDetIndex: matchMeta ? matchMeta.detIndex : null,
          ...(matchMeta ? { matchedCluster: detected[matchMeta.detIndex] } : {}),
          ...(matchMeta?.visualMatch ? { visualMatch: matchMeta.visualMatch } : {}),
          ...(matchMeta?.splatPairMatch ? { splatPairMatch: matchMeta.splatPairMatch } : {}),
          ...(rTrace?.splatRefinement ? { splatRefinement: rTrace.splatRefinement } : {}),
          ...(rTrace?.renderCompareRefinement ? { renderCompareRefinement: rTrace.renderCompareRefinement } : {}),
          afterPose: {
            xM: after.xM,
            yM: after.yM,
            zM: after.zM,
            yawRad: after.yawRad,
            confidence: after.confidence,
          },
        };
      });
      debugTrace = { frames: frameTraces, clustersAll: detected, unitTraces };
    }

    return {
      jobId: req.jobId,
      siteId: req.siteId,
      units,
      computeBackend,
      elapsedMs: Math.round(performance.now() - t0),
      diagnostics: {
        framesUsed: decodedSweeps.length,
        foregroundPixelsAvg: decodedSweeps.length > 0 ? Math.round(fgSum / decodedSweeps.length) : 0,
        clustersFound: detected.length,
        matchedUnits: matchedCount,
        dinov2Used,
        searchBoundsM,
        baselineMatchedFrames,
        camSpreadM: Math.round(camSpreadM * 1000) / 1000,
        clusters: clusterSummary,
      },
      ...(debugTrace ? { debugTrace } : {}),
    };
  }

  let dinov2Used = false;
  if (req.useDinov2 && detected.length > 0 && req.candidateAssets.some((a) => (a.templates?.length ?? 0) > 0)) {
    try {
      await matcher.ensureLoaded(onProgress);
      dinov2Used = true;
    } catch {
      dinov2Used = false;
    }
  }

  const units: PlacedUnit[] = [];
  const discoveryUnitTraces: LocalizationUnitDebugTrace[] = [];
  for (let i = 0; i < detected.length; i++) {
    const det = detected[i];
    let matchedAsset: UnitAssetMeta | undefined;
    let yawRad = 0;
    let xM = det.xM;
    let yM = det.yM;
    let confidence = det.occupancyScore;
    let usedVisualForDet = false;
    let visualTrace: LocalizationUnitDebugTrace['visualMatch'];

    if (dinov2Used && req.candidateAssets.length > 0) {
      const obs = await buildObservationsForDet(det);
      const cropRects = obs.map((o) => o.cropRect).filter((r): r is NonNullable<typeof r> => Boolean(r));
      const fpMatch = wantsPatches
        ? estimateFoundPose(obs, req.candidateAssets, det.estimatedDiameterM, det.estimatedHeightM, {
            supportZM: det.zM,
            initialCenterM: { xM: det.xM, yM: det.yM },
          })
        : null;
      if (fpMatch) {
        matchedAsset = fpMatch.asset;
        yawRad = fpMatch.yawRad;
        if (fpMatch.usedPatchPnp && fpMatch.xM !== undefined && fpMatch.yM !== undefined) {
          xM = fpMatch.xM;
          yM = fpMatch.yM;
        }
        confidence = Math.min(0.99, 0.5 * det.occupancyScore + 0.5 * fpMatch.confidence);
        usedVisualForDet = (matchedAsset.templates?.length ?? 0) > 0;
        visualTrace = {
          attempted: true,
          matched: usedVisualForDet,
          method: fpMatch.usedPatchPnp ? 'foundpose-pnp' : 'dinov2-global',
          yawRad: fpMatch.yawRad,
          xM: fpMatch.xM,
          yM: fpMatch.yM,
          confidence: fpMatch.confidence,
          inliers: fpMatch.inliers,
          cropCount: obs.length,
          cropRects,
        };
      } else {
        const match = matcher.matchMultiViewCrops(obs, req.candidateAssets, det.estimatedDiameterM, det.estimatedHeightM);
        if (match) {
          matchedAsset = match.asset;
          yawRad = match.yawRad;
          confidence = Math.min(0.99, 0.5 * det.occupancyScore + 0.5 * match.confidence);
          usedVisualForDet = (matchedAsset.templates?.length ?? 0) > 0;
          visualTrace = {
            attempted: true,
            matched: usedVisualForDet,
            method: 'dinov2-global',
            yawRad: match.yawRad,
            confidence: match.confidence,
            cropCount: obs.length,
            cropRects,
          };
        }
      }
    }

    if (!matchedAsset) {
      matchedAsset = matchAssetByGeometry(req.candidateAssets, det.estimatedDiameterM, det.estimatedHeightM);
    }

    const baseId = matchedAsset?.baseId ?? `circle-r${Math.max(5, Math.round(det.estimatedDiameterM * 500))}`;
    const candidateUnit: PlacedUnit = {
      id: `${req.siteId}-scan-${Date.now()}-${i}`,
      siteId: req.siteId,
      assetId: matchedAsset?.id ?? 'generic-mini',
      label: matchedAsset?.name ?? `Detected Unit ${i + 1}`,
      xM,
      yM,
      zM: det.zM,
      yawRad,
      baseId,
      baseRotationDeg: matchedAsset?.baseRotationDeg ?? 0,
      heightM: matchedAsset?.heightM ?? det.estimatedHeightM,
      footprintWidthM: matchedAsset?.footprintWidthM ?? det.estimatedDiameterM,
      footprintDepthM: matchedAsset?.footprintDepthM ?? det.estimatedDiameterM,
      colorHex: matchedAsset?.colorHex ?? '#3b82f6',
      silhouette: matchedAsset?.silhouette ?? 'marine',
      glbHash: matchedAsset?.glbHash,
      confidence,
    };

    const beforePose = {
      xM: candidateUnit.xM,
      yM: candidateUnit.yM,
      zM: candidateUnit.zM,
      yawRad: candidateUnit.yawRad,
      confidence: candidateUnit.confidence,
    };
    const rTrace =
      options.useRenderCompare !== false && decodedSweeps.length > 0
        ? refineLocalizedUnitPose(
            candidateUnit,
            decodedSweeps,
            usedVisualForDet,
            collectTrace ? { ...options, collectDebugTrace: true } : options,
          )
        : undefined;

    if (collectTrace) {
      const splatBuf =
        (candidateUnit.glbHash ? options.splatBuffersByKey?.get(candidateUnit.glbHash) : undefined) ??
        options.splatBuffersByKey?.get(candidateUnit.assetId);
      discoveryUnitTraces.push({
        unitId: candidateUnit.id,
        label: candidateUnit.label,
        assetId: candidateUnit.assetId,
        glbHash: candidateUnit.glbHash,
        wasSelected: true,
        hadSplatBuffer: Boolean(splatBuf && splatBuf.count > 0),
        hadAssetTemplates: (matchedAsset?.templates?.length ?? 0) > 0,
        beforePose,
        matchedDetIndex: i,
        matchedCluster: det,
        ...(visualTrace ? { visualMatch: visualTrace } : {}),
        ...(rTrace?.splatRefinement ? { splatRefinement: rTrace.splatRefinement } : {}),
        ...(rTrace?.renderCompareRefinement ? { renderCompareRefinement: rTrace.renderCompareRefinement } : {}),
        afterPose: {
          xM: candidateUnit.xM,
          yM: candidateUnit.yM,
          zM: candidateUnit.zM,
          yawRad: candidateUnit.yawRad,
          confidence: candidateUnit.confidence,
        },
      });
    }

    units.push(candidateUnit);
  }

  return {
    jobId: req.jobId,
    siteId: req.siteId,
    units,
    computeBackend,
    elapsedMs: Math.round(performance.now() - t0),
    diagnostics: {
      framesUsed: decodedSweeps.length,
      foregroundPixelsAvg: decodedSweeps.length > 0 ? Math.round(fgSum / decodedSweeps.length) : 0,
      clustersFound: detected.length,
      matchedUnits: units.length,
      dinov2Used,
      searchBoundsM,
      baselineMatchedFrames,
      camSpreadM: Math.round(camSpreadM * 1000) / 1000,
      clusters: clusterSummary,
    },
    ...(collectTrace
      ? {
          debugTrace: {
            frames: frameTraces,
            clustersAll: detected,
            unitTraces: discoveryUnitTraces,
          },
        }
      : {}),
  };
}

/**
 * Matches detected 3D physical clusters 1-to-1 onto already-placed board units and returns
 * relocated copies without ever adding new units, removing existing units, or changing assets.
 *
 * When `selectedUnitIds` is non-empty, only those selected units may move; unselected units keep
 * their positions and reserve any physical cluster detected near their expected footprint so
 * stationary minis are not stolen by moved/selected units.
 */
export function relocatePlacedUnits(
  existingUnits: PlacedUnit[],
  detections: DetectedMiniCandidate[],
  assetById: ReadonlyMap<string, FoundPoseAssetMeta>,
  visual?: {
    matcher: DinoV2Matcher;
    detObs: (FoundPoseCropObservation[] | null)[];
  },
  boardBoundsM?: [number, number, number, number],
  selectedUnitIds?: string[],
): { units: PlacedUnit[]; matchedCount: number } {
  const { units, matchedCount } = relocatePlacedUnitsCore(
    existingUnits,
    detections,
    assetById,
    visual,
    boardBoundsM,
    selectedUnitIds,
  );
  return { units, matchedCount };
}

export interface RelocatePairDebugDetail {
  detIndex: number;
  visualMatch?: LocalizationUnitDebugTrace['visualMatch'];
  splatPairMatch?: LocalizationUnitDebugTrace['splatPairMatch'];
}

export function relocatePlacedUnitsCore(
  existingUnits: PlacedUnit[],
  detections: DetectedMiniCandidate[],
  assetById: ReadonlyMap<string, FoundPoseAssetMeta>,
  visual?: {
    matcher: DinoV2Matcher;
    detObs: (FoundPoseCropObservation[] | null)[];
    detObsByUnitId?: ReadonlyMap<string, Array<FoundPoseCropObservation[] | null>>;
  },
  boardBoundsM?: [number, number, number, number],
  selectedUnitIds?: string[],
  splatMatch?: {
    frames: BinaryMaskFrame[];
    splatBuffersByKey: ReadonlyMap<string, RawGaussianSplatBuffers>;
  },
): {
  units: PlacedUnit[];
  matchedCount: number;
  matchedIndices: number[];
  visualMatchedIndices: Set<number>;
  unitMatchDetails: Map<number, RelocatePairDebugDetail>;
} {
  const out = existingUnits.map((u) => ({ ...u }));
  if (out.length === 0 || detections.length === 0) {
    return {
      units: out,
      matchedCount: 0,
      matchedIndices: [],
      visualMatchedIndices: new Set(),
      unitMatchDetails: new Map(),
    };
  }

  const targetFilter = selectedUnitIds && selectedUnitIds.length > 0 ? new Set(selectedUnitIds) : null;
  const usedUnits = new Set<number>();
  const usedDets = new Set<number>();

  // Reserve clusters near unselected units first so they act as stationary physical anchors.
  if (targetFilter) {
    for (let ui = 0; ui < out.length; ui++) {
      if (targetFilter.has(out[ui].id)) continue;
      usedUnits.add(ui);
      const u = out[ui];
      const footprint = getEffectiveFootprintM(u);
      const claimRadiusM = Math.max(0.055, footprint.nominalDiamM * 0.75 + 0.03);
      let bestDi = -1;
      let bestDist = Infinity;
      for (let di = 0; di < detections.length; di++) {
        if (usedDets.has(di)) continue;
        const det = detections[di];
        if (Math.abs(det.zM - u.zM) > 0.04) continue;
        const d = Math.hypot(det.xM - u.xM, det.yM - u.yM);
        if (d <= claimRadiusM && d < bestDist) {
          bestDist = d;
          bestDi = di;
        }
      }
      if (bestDi >= 0) {
        usedDets.add(bestDi);
      }
    }
  }

  const movableUnitIndices: number[] = [];
  for (let ui = 0; ui < out.length; ui++) {
    if (!usedUnits.has(ui)) movableUnitIndices.push(ui);
  }
  const availableDetIndices: number[] = [];
  for (let di = 0; di < detections.length; di++) {
    if (!usedDets.has(di)) availableDetIndices.push(di);
  }

  if (movableUnitIndices.length === 0 || availableDetIndices.length === 0) {
    return {
      units: out,
      matchedCount: 0,
      matchedIndices: [],
      visualMatchedIndices: new Set(),
      unitMatchDetails: new Map(),
    };
  }

  interface PairMeta {
    yawRad?: number;
    foundX?: number;
    foundY?: number;
    confidence: number;
    usedVisualMatch: boolean;
    visualMatch?: LocalizationUnitDebugTrace['visualMatch'];
    splatPairMatch?: LocalizationUnitDebugTrace['splatPairMatch'];
  }

  const scoreMatrix: number[][] = [];
  const forbidden: boolean[][] = [];
  const pairMeta: PairMeta[][] = [];

  for (let r = 0; r < movableUnitIndices.length; r++) {
    const ui = movableUnitIndices[r];
    const unit = out[ui];
    const footprint = getEffectiveFootprintM(unit);
    const asset = assetById.get(unit.assetId);
    const modelColorSig = asset?.colorSignature ?? unit.colorSignature;

    const scoreRow: number[] = [];
    const forbRow: boolean[] = [];
    const metaRow: PairMeta[] = [];

    for (let c = 0; c < availableDetIndices.length; c++) {
      const di = availableDetIndices[c];
      const det = detections[di];
      const sizeErr =
        Math.abs(footprint.nominalDiamM - det.estimatedDiameterM) * 1.8 +
        Math.abs(unit.heightM - det.estimatedHeightM) * 1.2;
      let score = det.occupancyScore * 1.2 - sizeErr;

      // Prefer relocating user's scanned/uploaded custom GLB models cleanly ahead of generic defaults.
      if (unit.silhouette === 'custom-glb' || unit.glbHash) {
        score += 0.14;
      }

      if (boardBoundsM) {
        const insideBoard =
          det.xM >= boardBoundsM[0] &&
          det.xM <= boardBoundsM[1] &&
          det.yM >= boardBoundsM[2] &&
          det.yM <= boardBoundsM[3];
        if (!insideBoard) score -= 0.45;
      }

      const dist = Math.hypot(unit.xM - det.xM, unit.yM - det.yM);
      if (dist < 0.25) {
        score += (0.25 - dist) * 0.4;
      }

      let colorScore = 0;
      if (modelColorSig && det.colorSignature) {
        colorScore = compareColorSignatures(modelColorSig, det.colorSignature);
        score += colorScore;
      }

      let yawRad: number | undefined;
      let foundX: number | undefined;
      let foundY: number | undefined;
      let confidence = det.occupancyScore;
      let usedVisualMatch = false;
      let visualMatch: LocalizationUnitDebugTrace['visualMatch'];
      let splatPairMatch: LocalizationUnitDebugTrace['splatPairMatch'];
      const obs = visual?.detObsByUnitId?.get(unit.id)?.[di] ?? visual?.detObs[di];
      if (visual && obs && asset?.templates?.length) {
        const cropRects = obs.map((o) => o.cropRect).filter((cr): cr is NonNullable<typeof cr> => Boolean(cr));
        const hasPatches = asset.templates.some((t) => Boolean(t.patchTokens && t.patchTokens.length > 0));
        const fpMatch = hasPatches
          ? estimateFoundPose(obs, [asset], det.estimatedDiameterM, det.estimatedHeightM, {
              supportZM: det.zM,
              initialCenterM: { xM: det.xM, yM: det.yM },
            })
          : null;
        if (fpMatch) {
          yawRad = fpMatch.yawRad;
          if (fpMatch.usedPatchPnp && fpMatch.xM !== undefined && fpMatch.yM !== undefined) {
            foundX = fpMatch.xM;
            foundY = fpMatch.yM;
          }
          score += (fpMatch.confidence - 0.5) * 1.2;
          confidence = Math.min(0.99, 0.5 * det.occupancyScore + 0.5 * fpMatch.confidence);
          usedVisualMatch = true;
          visualMatch = {
            attempted: true,
            matched: true,
            method: fpMatch.usedPatchPnp ? 'foundpose-pnp' : 'dinov2-global',
            yawRad: fpMatch.yawRad,
            xM: fpMatch.xM,
            yM: fpMatch.yM,
            confidence: fpMatch.confidence,
            inliers: fpMatch.inliers,
            cropCount: obs.length,
            cropRects,
          };
        } else {
          const match = visual.matcher.matchMultiViewCrops(obs, [asset], det.estimatedDiameterM, det.estimatedHeightM);
          if (match) {
            yawRad = match.yawRad;
            score += (match.confidence - 0.5) * 1.2;
            confidence = Math.min(0.99, 0.5 * det.occupancyScore + 0.5 * match.confidence);
            usedVisualMatch = true;
            visualMatch = {
              attempted: true,
              matched: true,
              method: 'dinov2-global',
              yawRad: match.yawRad,
              confidence: match.confidence,
              cropCount: obs.length,
              cropRects,
            };
          } else {
            visualMatch = {
              attempted: true,
              matched: false,
              method: 'none',
              cropCount: obs.length,
              cropRects,
            };
          }
        }
      }

      // Score competing pairs directly with a fast coarse 3DGS photometric alignment whenever a
      // splat buffer is available (even alongside DINOv2!) so off-board clutter or wrong-class
      // clusters cannot outscore a true photometric 3DGS match.
      const pairCount = movableUnitIndices.length * availableDetIndices.length;
      let splatInvisible = false;
      if (
        splatMatch &&
        splatMatch.frames.length > 0 &&
        (movableUnitIndices.length > 1 || availableDetIndices.length > 1) &&
        pairCount <= 16 &&
        sizeErr < 0.3
      ) {
        const splatBuf =
          (unit.glbHash ? splatMatch.splatBuffersByKey.get(unit.glbHash) : undefined) ??
          splatMatch.splatBuffersByKey.get(unit.assetId);
        if (splatBuf && splatBuf.count > 0) {
          const sr = refineSplatPoseIComMa(splatBuf, splatMatch.frames, {
            initialX: det.xM,
            initialY: det.yM,
            zM: det.zM,
            initialYawRad: yawRad ?? unit.yawRad,
            widthM: Math.max(footprint.widthM, unit.footprintWidthM ?? 0),
            depthM: Math.max(footprint.depthM, unit.footprintDepthM ?? 0),
            heightM: unit.heightM,
            maxShiftM: 0.022,
            maxYawDeltaRad: Math.PI,
            maxFrames: 3,
            iterations: 4,
            maxSplats: 800,
          });
          if (sr.combinedScore < 0.12) {
            score -= 1.2;
            splatInvisible = sr.combinedScore < 0.08;
          } else {
            score += (sr.combinedScore - 0.45) * 2.4;
          }
          splatPairMatch = {
            combinedScore: sr.combinedScore,
            photometricScore: sr.photometricScore,
            iouScore: sr.iouScore,
            yawRad: sr.yawRad,
          };
          if (sr.combinedScore > 0.45) {
            yawRad = sr.yawRad;
            foundX = sr.xM;
            foundY = sr.yM;
            confidence = Math.min(0.99, 0.45 * det.occupancyScore + 0.55 * sr.combinedScore);
          }
        }
      }

      scoreRow.push(score);
      // Refuse severely mismatched achromatic noise or off-screen invisible splat placements.
      forbRow.push(splatInvisible || (score < 0.1 && colorScore < -0.25));
      metaRow.push({ yawRad, foundX, foundY, confidence, usedVisualMatch, visualMatch, splatPairMatch });
    }

    scoreMatrix.push(scoreRow);
    forbidden.push(forbRow);
    pairMeta.push(metaRow);
  }

  const assignment = solveMaxWeightBipartiteAssignment(scoreMatrix, { forbidden });
  let matchedCount = 0;
  const matchedIndices: number[] = [];
  const visualMatchedIndices = new Set<number>();
  const unitMatchDetails = new Map<number, RelocatePairDebugDetail>();

  for (const a of assignment) {
    const ui = movableUnitIndices[a.row];
    const di = availableDetIndices[a.col];
    const meta = pairMeta[a.row][a.col];
    const det = detections[di];
    const target = out[ui];

    target.xM = meta.foundX ?? det.xM;
    target.yM = meta.foundY ?? det.yM;
    target.zM = det.zM;
    if (meta.yawRad !== undefined) {
      target.yawRad = meta.yawRad;
    }
    target.confidence = meta.confidence;
    matchedCount++;
    matchedIndices.push(ui);
    if (meta.usedVisualMatch) {
      visualMatchedIndices.add(ui);
    }
    unitMatchDetails.set(ui, {
      detIndex: di,
      ...(meta.visualMatch ? { visualMatch: meta.visualMatch } : {}),
      ...(meta.splatPairMatch ? { splatPairMatch: meta.splatPairMatch } : {}),
    });
  }

  return { units: out, matchedCount, matchedIndices, visualMatchedIndices, unitMatchDetails };
}

export function refineLocalizedUnitPose(
  unit: PlacedUnit,
  decodedSweeps: BinaryMaskFrame[],
  unitHadVisualMatch: boolean,
  options: ExecuteLocalizationOptions,
): {
  splatRefinement?: LocalizationUnitDebugTrace['splatRefinement'];
  renderCompareRefinement?: LocalizationUnitDebugTrace['renderCompareRefinement'];
} | void {
  const fp = getEffectiveFootprintM(unit);
  const widthM = Math.max(fp.widthM, unit.footprintWidthM ?? 0);
  const depthM = Math.max(fp.depthM, unit.footprintDepthM ?? 0);
  const splatBuf =
    (unit.glbHash ? options.splatBuffersByKey?.get(unit.glbHash) : undefined) ??
    options.splatBuffersByKey?.get(unit.assetId);
  if (splatBuf && splatBuf.count > 0) {
    const initialX = unit.xM;
    const initialY = unit.yM;
    const initialYawRad = unit.yawRad;
    const sr = refineSplatPoseIComMa(splatBuf, decodedSweeps, {
      initialX,
      initialY,
      zM: unit.zM,
      initialYawRad,
      widthM,
      depthM,
      heightM: unit.heightM,
      maxShiftM: 0.028,
      // Always search full 360-deg (12 x 30 deg coarse angles) for 2DGS splats so noisy
      // or 90-180 deg wrong initial/DINOv2 yaw priors cannot trap refinement in a wrong basin.
      maxYawDeltaRad: Math.PI,
      checkFlip180: true,
      maxFrames: 6,
      collectDebugTrace: options.collectDebugTrace,
    });
    const splatRefinement: LocalizationUnitDebugTrace['splatRefinement'] = options.collectDebugTrace
      ? {
          initialX,
          initialY,
          initialYawRad,
          widthM,
          depthM,
          heightM: unit.heightM,
          maxYawDeltaRad: Math.PI,
          photometricScore: sr.photometricScore,
          iouScore: sr.iouScore,
          combinedScore: sr.combinedScore,
          iterations: sr.iterations,
          trace: sr.debugTrace,
        }
      : undefined;
    if (sr.combinedScore > 0.12) {
      unit.xM = sr.xM;
      unit.yM = sr.yM;
      unit.yawRad = sr.yawRad;
      return splatRefinement ? { splatRefinement } : undefined;
    }
  }

  const rcInitialX = unit.xM;
  const rcInitialY = unit.yM;
  const rcInitialYaw = unit.yawRad;
  const rcMaxYaw = unitHadVisualMatch ? 0.35 : Math.PI;
  const rc = refinePoseRenderAndCompare(decodedSweeps, {
    initialX: rcInitialX,
    initialY: rcInitialY,
    zM: unit.zM,
    initialYawRad: rcInitialYaw,
    widthM,
    depthM,
    heightM: unit.heightM,
    silhouetteKind: unit.silhouette,
    renderSilhouette: options.renderSilhouette,
    maxShiftM: 0.018,
    maxYawDeltaRad: rcMaxYaw,
  });
  const renderCompareRefinement: LocalizationUnitDebugTrace['renderCompareRefinement'] = options.collectDebugTrace
    ? {
        initialX: rcInitialX,
        initialY: rcInitialY,
        initialYawRad: rcInitialYaw,
        maxYawDeltaRad: rcMaxYaw,
        xM: rc.xM,
        yM: rc.yM,
        yawRad: rc.yawRad,
        iouScore: rc.iouScore,
        chamferScore: rc.chamferScore,
        combinedScore: rc.combinedScore,
      }
    : undefined;
  if (rc.combinedScore > 0.05) {
    unit.xM = rc.xM;
    unit.yM = rc.yM;
    unit.yawRad = rc.yawRad;
  }
  return renderCompareRefinement ? { renderCompareRefinement } : undefined;
}

function compareColorSignatures(a: ColorSignature, b: ColorSignature): number {
  const cos = (x: [number, number, number], y: [number, number, number]) => {
    const nx = Math.hypot(x[0], x[1], x[2]);
    const ny = Math.hypot(y[0], y[1], y[2]);
    if (nx < 1e-4 || ny < 1e-4) return 0;
    return (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) / (nx * ny);
  };

  let score = 0;
  // Compare dominant saturated paint accents when model is chromatic (e.g., orange/blue/red miniatures).
  if (a.saturatedFrac > 0.08) {
    if (b.saturatedFrac < 0.025) {
      // Strong penalty only for clearly chromatic painted models; metallic/silver models with
      // slight ambient tint (0.08..0.22) receive only a mild nudge so cool lighting doesn't reject them.
      score -= a.saturatedFrac > 0.22 ? 0.55 : 0.12;
    } else if (a.accentRgb && b.accentRgb) {
      const accentSim = cos(a.accentRgb, b.accentRgb);
      // Compare chromatic ratio deviations (hue invariance across room exposure).
      const aRg = a.accentRgb[0] - a.accentRgb[1];
      const aRb = a.accentRgb[0] - a.accentRgb[2];
      const bRg = b.accentRgb[0] - b.accentRgb[1];
      const bRb = b.accentRgb[0] - b.accentRgb[2];
      const hueDiff = Math.abs(aRg - bRg) + Math.abs(aRb - bRb);
      score += (accentSim - 0.85) * 2.5 + (0.28 - hueDiff) * 0.9;
    }
  }

  const meanSim = cos(a.meanRgb, b.meanRgb);
  const lumA = (a.meanRgb[0] + a.meanRgb[1] + a.meanRgb[2]) / 3;
  const lumB = (b.meanRgb[0] + b.meanRgb[1] + b.meanRgb[2]) / 3;
  score += (meanSim - 0.88) * 1.2 - Math.abs(lumA - lumB) * 0.35;
  return Math.max(-0.9, Math.min(0.95, score));
}

function matchAssetByGeometry(
  assets: UnitAssetMeta[],
  diamM: number,
  heightM: number,
): UnitAssetMeta | undefined {
  let best: UnitAssetMeta | undefined;
  let bestErr = Infinity;
  for (const a of assets) {
    const footprint = getEffectiveFootprintM(a);
    let err = Math.abs(footprint.nominalDiamM - diamM) * 2 + Math.abs(a.heightM - heightM);
    // Slightly prefer user-uploaded / scanned custom GLB models over generic built-in templates when sizes match closely.
    if (a.silhouette === 'custom-glb' || a.glbHash) {
      err -= 0.012;
    }
    if (err < bestErr) {
      bestErr = err;
      best = a;
    }
  }
  return best;
}

export interface CropBoxFootprint {
  widthM?: number;
  depthM?: number;
  footprintWidthM?: number;
  footprintDepthM?: number;
  heightM?: number;
}

export interface MaskedCropBuffer {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  cameraAzimuthRad: number;
  cameraElevationDeg: number;
  cropRect: { x0: number; y0: number; width: number; height: number };
  pose: BoardCameraPose;
  intrinsics: CameraIntrinsics;
  patchFgMask: Float32Array;
}

/**
 * Pure-TS foreground-masked 160x160 crop extractor filling background pixels (`mask === 0`)
 * with `#111418` (`rgb(17, 20, 24)`) to match canonical DINOv2 template backgrounds, and selecting
 * up to `maxCrops = 4` crops across diverse camera azimuths.
 */
export function extractMaskedMiniCropBuffers(
  frames: BinaryMaskFrame[],
  det: DetectedMiniCandidate,
  maxCrops = 4,
  footprint?: CropBoxFootprint,
): MaskedCropBuffer[] {
  const candidates: (MaskedCropBuffer & { area: number; fgRatio: number })[] = [];
  const CROP_SZ = 160;
  const PATCH_GRID = 16;
  const BG_R = 17;
  const BG_G = 20;
  const BG_B = 24;

  const fpW = footprint?.footprintWidthM ?? footprint?.widthM ?? 0;
  const fpD = footprint?.footprintDepthM ?? footprint?.depthM ?? 0;
  const cropHorizM = Math.max(det.estimatedDiameterM, fpW, fpD);
  const cropHeightM = Math.max(det.estimatedHeightM, footprint?.heightM ?? 0);
  const r = cropHorizM * 0.65;
  const z0 = det.zM;
  const z1 = det.zM + cropHeightM;
  // Project all 8 bounding corners so elongated or oblique views never clip upper limbs or bases.
  const corners: [number, number, number][] = [
    [det.xM - r, det.yM - r, z0],
    [det.xM + r, det.yM - r, z0],
    [det.xM - r, det.yM + r, z0],
    [det.xM + r, det.yM + r, z0],
    [det.xM - r, det.yM - r, z1],
    [det.xM + r, det.yM - r, z1],
    [det.xM - r, det.yM + r, z1],
    [det.xM + r, det.yM + r, z1],
  ];

  for (const f of frames) {
    if (!f.rgba) continue;
    const centerProj = projectBoardPoint(f.pose, f.intrinsics, [
      det.xM,
      det.yM,
      det.zM + cropHeightM * 0.5,
    ]);
    if (
      centerProj.zCam <= 0.05 ||
      centerProj.u < -f.width * 0.25 ||
      centerProj.u > f.width * 1.25 ||
      centerProj.v < -f.height * 0.25 ||
      centerProj.v > f.height * 1.25
    ) {
      continue;
    }
    if (
      isPixelOccludedByTerrain(
        f.terrainDepthM,
        f.width,
        f.height,
        centerProj.u,
        centerProj.v,
        centerProj.zCam,
        0.012,
      )
    ) {
      continue;
    }
    let minU = f.width;
    let maxU = 0;
    let minV = f.height;
    let maxV = 0;
    for (const c of corners) {
      const p = projectBoardPoint(f.pose, f.intrinsics, c);
      if (p.zCam <= 0.05) continue;
      minU = Math.min(minU, p.u);
      maxU = Math.max(maxU, p.u);
      minV = Math.min(minV, p.v);
      maxV = Math.max(maxV, p.v);
    }
    const pad = 6;
    const x0 = Math.max(0, Math.floor(minU - pad));
    const y0 = Math.max(0, Math.floor(minV - pad));
    const x1 = Math.min(f.width, Math.ceil(maxU + pad));
    const y1 = Math.min(f.height, Math.ceil(maxV + pad));
    const cw = x1 - x0;
    const ch = y1 - y0;
    if (cw < 16 || ch < 16 || cw * ch > f.width * f.height * 0.75) continue;

    const outRgba = new Uint8ClampedArray(CROP_SZ * CROP_SZ * 4);
    const patchFgSum = new Float32Array(PATCH_GRID * PATCH_GRID);
    const patchFgCnt = new Uint16Array(PATCH_GRID * PATCH_GRID);
    const hasAlpha = Boolean(f.alphaMask && f.alphaMask.length >= f.width * f.height);
    let fgPixels = 0;

    for (let dy = 0; dy < CROP_SZ; dy++) {
      const sy = Math.min(f.height - 1, y0 + Math.floor(((dy + 0.5) / CROP_SZ) * ch));
      const pyGrid = Math.min(PATCH_GRID - 1, Math.floor((dy * PATCH_GRID) / CROP_SZ));
      const sRow = sy * f.width;
      const dRow = dy * CROP_SZ;

      for (let dx = 0; dx < CROP_SZ; dx++) {
        const sx = Math.min(f.width - 1, x0 + Math.floor(((dx + 0.5) / CROP_SZ) * cw));
        const pxGrid = Math.min(PATCH_GRID - 1, Math.floor((dx * PATCH_GRID) / CROP_SZ));
        const sIdx = sRow + sx;
        const dp = (dRow + dx) * 4;
        const pIdx = pyGrid * PATCH_GRID + pxGrid;
        patchFgCnt[pIdx]++;

        if (f.mask[sIdx] > 0) {
          fgPixels++;
          const sp = sIdx * 4;
          // Never allow a failed/zeroed alphaMask to wipe out validated foreground mask pixels in DINOv2 crops.
          const rawA = hasAlpha ? Math.max(0, Math.min(1, f.alphaMask![sIdx])) : 1;
          const alpha = rawA >= 0.35 ? rawA : 1;
          outRgba[dp] = Math.round(f.rgba[sp] * alpha + BG_R * (1 - alpha));
          outRgba[dp + 1] = Math.round(f.rgba[sp + 1] * alpha + BG_G * (1 - alpha));
          outRgba[dp + 2] = Math.round(f.rgba[sp + 2] * alpha + BG_B * (1 - alpha));
          outRgba[dp + 3] = 255;
          patchFgSum[pIdx] += alpha;
        } else {
          // Neutral #111418 fill matching canonical template background
          outRgba[dp] = BG_R;
          outRgba[dp + 1] = BG_G;
          outRgba[dp + 2] = BG_B;
          outRgba[dp + 3] = 255;
        }
      }
    }

    if (fgPixels < 16) continue;

    const patchFgMask = new Float32Array(PATCH_GRID * PATCH_GRID);
    for (let k = 0; k < patchFgMask.length; k++) {
      patchFgMask[k] = patchFgCnt[k] > 0 ? patchFgSum[k] / patchFgCnt[k] : 0;
    }

    const cam = getCameraCenterInBoard(f.pose);
    const dx = cam[0] - det.xM;
    const dy = cam[1] - det.yM;
    const dz = cam[2] - det.zM;
    const horiz = Math.hypot(dx, dy);

    candidates.push({
      rgba: outRgba,
      width: CROP_SZ,
      height: CROP_SZ,
      cameraAzimuthRad: Math.atan2(dy, dx),
      cameraElevationDeg: (Math.atan2(dz, horiz) * 180) / Math.PI,
      cropRect: { x0, y0, width: cw, height: ch },
      pose: f.pose,
      intrinsics: f.intrinsics,
      patchFgMask,
      area: cw * ch,
      fgRatio: fgPixels / (CROP_SZ * CROP_SZ),
    });
  }

  if (candidates.length <= maxCrops) {
    return candidates.sort((a, b) => b.area - a.area);
  }

  // Greedy diverse-azimuth selection weighted by crop pixel area and angular separation.
  candidates.sort((a, b) => b.area * (0.5 + b.fgRatio) - a.area * (0.5 + a.fgRatio));
  const maxArea = Math.max(1, candidates[0].area);
  const chosen: typeof candidates = [candidates[0]];
  const used = new Set<number>([0]);

  while (chosen.length < maxCrops) {
    let bestIdx = -1;
    let bestScore = -Infinity;
    for (let i = 0; i < candidates.length; i++) {
      if (used.has(i)) continue;
      let minAng = Math.PI;
      for (const ch of chosen) {
        const d = Math.abs(
          Math.atan2(
            Math.sin(candidates[i].cameraAzimuthRad - ch.cameraAzimuthRad),
            Math.cos(candidates[i].cameraAzimuthRad - ch.cameraAzimuthRad),
          ),
        );
        if (d < minAng) minAng = d;
      }
      const score = 0.42 * (candidates[i].area / maxArea) + 0.58 * (minAng / Math.PI);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    used.add(bestIdx);
    chosen.push(candidates[bestIdx]);
  }

  return chosen;
}

export function extractBestMiniCrops(
  frames: BinaryMaskFrame[],
  det: DetectedMiniCandidate,
  maxCrops = 4,
  footprint?: CropBoxFootprint,
): {
  canvas: HTMLCanvasElement;
  cameraAzimuthRad: number;
  cameraElevationDeg: number;
  cropRect: { x0: number; y0: number; width: number; height: number };
  pose: BoardCameraPose;
  intrinsics: CameraIntrinsics;
  patchFgMask: Float32Array;
}[] {
  if (typeof document === 'undefined') return [];
  const buffers = extractMaskedMiniCropBuffers(frames, det, maxCrops, footprint);
  const out: {
    canvas: HTMLCanvasElement;
    cameraAzimuthRad: number;
    cameraElevationDeg: number;
    cropRect: { x0: number; y0: number; width: number; height: number };
    pose: BoardCameraPose;
    intrinsics: CameraIntrinsics;
    patchFgMask: Float32Array;
  }[] = [];

  for (const buf of buffers) {
    const crop = document.createElement('canvas');
    crop.width = buf.width;
    crop.height = buf.height;
    const cctx = crop.getContext('2d');
    if (!cctx) continue;
    cctx.putImageData(new ImageData(new Uint8ClampedArray(buf.rgba), buf.width, buf.height), 0, 0);
    out.push({
      canvas: crop,
      cameraAzimuthRad: buf.cameraAzimuthRad,
      cameraElevationDeg: buf.cameraElevationDeg,
      cropRect: buf.cropRect,
      pose: buf.pose,
      intrinsics: buf.intrinsics,
      patchFgMask: buf.patchFgMask,
    });
  }
  return out;
}

async function decodeDataUrlToRgba(
  dataUrl: string,
  width: number,
  height: number,
): Promise<Uint8ClampedArray> {
  const img = new Image();
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error('Failed to decode sweep frame image.'));
    img.src = dataUrl;
  });
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas unavailable');
  ctx.drawImage(img, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height).data;
}
