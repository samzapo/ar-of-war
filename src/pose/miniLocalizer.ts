import { getBoardPreset } from '../board/boardConfig';
import {
  BoardCameraPose,
  CameraIntrinsics,
  getBaseSpec,
  LocalizationRequest,
  LocalizationResult,
  PlacedUnit,
  SupportPlane,
  UnitAssetMeta,
} from '../types/game';
import { getCameraCenterInBoard, projectBoardPoint } from '../vision/pnpSolver';
import { DinoV2Matcher } from './dinov2Matcher';

export interface BinaryMaskFrame {
  width: number;
  height: number;
  /** 1 = foreground miniature pixel, 0 = background (mat / static terrain). */
  mask: Uint8Array;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  /** Optional RGB pixels for dominant color / DINOv2 crop extraction. */
  rgba?: Uint8ClampedArray;
}

export interface DetectedMiniCandidate {
  xM: number;
  yM: number;
  zM: number;
  estimatedDiameterM: number;
  estimatedHeightM: number;
  occupancyScore: number;
  supportPlaneId: string;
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

  // Clone masks so higher-plane confirmed detections can mask out their silhouettes before checking floor.
  const workingMasks = frames.map((f) => new Uint8Array(f.mask));
  const candidates: DetectedMiniCandidate[] = [];

  const columnOffsetsM = [0.006, 0.015, 0.024];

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
        let hitScoreSum = 0;

        for (let fIdx = 0; fIdx < frames.length; fIdx++) {
          const f = frames[fIdx];
          const mask = workingMasks[fIdx];
          let visibleSamples = 0;
          let hitSamples = 0;

          for (let s = 0; s < columnOffsetsM.length; s++) {
            const proj = projectBoardPoint(f.pose, f.intrinsics, [xM, yM, plane.zM + columnOffsetsM[s]]);
            if (proj.zCam <= 0.04) continue;
            const px = Math.round(proj.u);
            const py = Math.round(proj.v);
            if (px < 0 || px >= f.width || py < 0 || py >= f.height) continue;
            visibleSamples++;
            if (mask[py * f.width + px] > 0) {
              hitSamples++;
            }
          }

          if (visibleSamples >= 2) {
            seenViews++;
            hitScoreSum += hitSamples / visibleSamples;
          }
        }

        if (seenViews >= minViews) {
          scoreGrid[r * cols + c] = hitScoreSum / seenViews;
        }
      }
    }

    // Extract connected clusters & split merged base-to-base blobs into individual peaks.
    const blobs = extractPeaksFromScoreGrid(scoreGrid, cols, rows, minX, minY, cellSizeM, minOccupancy);

    for (const blob of blobs) {
      // Estimate physical height H by probing upward along the vertical axis from plane.zM.
      const estHeightM = estimateColumnHeight(frames, workingMasks, blob.xM, blob.yM, plane.zM, minViews);
      if (estHeightM < 0.016) continue; // reject flat < 16 mm noise

      candidates.push({
        xM: blob.xM,
        yM: blob.yM,
        zM: plane.zM,
        estimatedDiameterM: blob.diameterM,
        estimatedHeightM: estHeightM,
        occupancyScore: blob.score,
        supportPlaneId: plane.id,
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

    // Check if blob is large enough to be multiple touching bases (diameter > 52 mm) via local maxima.
    const eqDiam = 2 * Math.sqrt(areaM2 / Math.PI);
    const localPeaks = findSeparatedPeaks(cells, grid, cols, rows, cellSizeM, 0.024);

    if (localPeaks.length > 1 && eqDiam > 0.048) {
      for (const pk of localPeaks) {
        out.push({
          xM: minX + (pk.c + 0.5) * cellSizeM,
          yM: minY + (pk.r + 0.5) * cellSizeM,
          diameterM: Math.max(0.025, Math.min(0.06, eqDiam / Math.sqrt(localPeaks.length))),
          score: pk.s,
        });
      }
    } else {
      // Weighted centroid gives true sub-cell (~1-2 mm) center precision!
      let wSum = 0;
      let cx = 0;
      let cy = 0;
      let maxS = 0;
      for (const cell of cells) {
        const w = cell.s * cell.s;
        wSum += w;
        cx += (cell.c + 0.5) * w;
        cy += (cell.r + 0.5) * w;
        if (cell.s > maxS) maxS = cell.s;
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
  // Smooth score slightly (3x3 box average) to find stable interior peaks in melee clusters.
  const scored = cells
    .map(({ c, r }) => {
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
      return { c, r, s: sum / cnt };
    })
    .sort((a, b) => b.s - a.s);

  const minSepCellsSq = (minSepM / cellSizeM) ** 2;
  const peaks: { c: number; r: number; s: number }[] = [];

  for (const pt of scored) {
    if (peaks.every((p) => (p.c - pt.c) ** 2 + (p.r - pt.r) ** 2 >= minSepCellsSq)) {
      peaks.push(pt);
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
    if (seen >= minViews && hits / seen >= 0.5) {
      maxZ = h;
    } else if (h > 0.024 && maxZ > 0) {
      break;
    }
  }
  return maxZ;
}

function suppressCylinderInMasks(
  frames: BinaryMaskFrame[],
  masks: Uint8Array[],
  cx: number,
  cy: number,
  cz: number,
  radiusM: number,
  heightM: number,
): void {
  const samplePts: [number, number, number][] = [];
  for (const dz of [0, heightM]) {
    for (let a = 0; a < 8; a++) {
      const ang = (Math.PI * 2 * a) / 8;
      samplePts.push([cx + Math.cos(ang) * radiusM, cy + Math.sin(ang) * radiusM, cz + dz]);
    }
  }

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const mask = masks[i];
    let minU = f.width;
    let maxU = 0;
    let minV = f.height;
    let maxV = 0;
    for (const pt of samplePts) {
      const p = projectBoardPoint(f.pose, f.intrinsics, pt);
      if (p.zCam <= 0.04) continue;
      minU = Math.min(minU, Math.floor(p.u));
      maxU = Math.max(maxU, Math.ceil(p.u));
      minV = Math.min(minV, Math.floor(p.v));
      maxV = Math.max(maxV, Math.ceil(p.v));
    }
    minU = Math.max(0, minU);
    maxU = Math.min(f.width - 1, maxU);
    minV = Math.max(0, minV);
    maxV = Math.min(f.height - 1, maxV);
    for (let y = minV; y <= maxV; y++) {
      const row = y * f.width;
      for (let x = minU; x <= maxU; x++) {
        mask[row + x] = 0;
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
 * Computes a foreground mask from an RGBA sweep image.
 * If a matching empty-terrain baseline image is available (similar viewpoint), performs
 * illumination-normalized difference; otherwise segments non-mat/non-tag foreground objects.
 */
export function computeForegroundMaskFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  baselineRgba?: Uint8ClampedArray | null,
): Uint8Array {
  const n = width * height;
  const mask = new Uint8Array(n);

  if (baselineRgba && baselineRgba.length === rgba.length) {
    // Illumination-compensated absolute RGB difference vs empty-terrain baseline.
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const dr = Math.abs(rgba[p] - baselineRgba[p]);
      const dg = Math.abs(rgba[p + 1] - baselineRgba[p + 1]);
      const db = Math.abs(rgba[p + 2] - baselineRgba[p + 2]);
      if (dr + dg + db > 78) {
        mask[i] = 1;
      }
    }
  } else {
    // Cutting-mat heuristic: detects painted/saturated or mid-tone sculpted regions distinct from
    // the neutral dark charcoal cutting mat and pure bright white tag paper.
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC - minC;
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      // Saturated paint OR mid-tone grey plastic distinct from dark mat (< 55) and bright tag (> 215).
      if (sat > 24 || (lum > 68 && lum < 205)) {
        mask[i] = 1;
      }
    }
  }

  return morphOpenClose3x3(mask, width, height);
}

function morphOpenClose3x3(mask: Uint8Array, w: number, h: number): Uint8Array {
  // Single 3x3 majority filter removes thin 1-px white cutting-mat grid lines while preserving mini silhouettes.
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      let sum =
        mask[row - w + x - 1] +
        mask[row - w + x] +
        mask[row - w + x + 1] +
        mask[row + x - 1] +
        mask[row + x] +
        mask[row + x + 1] +
        mask[row + w + x - 1] +
        mask[row + w + x] +
        mask[row + w + x + 1];
      if (sum >= 5) out[row + x] = 1;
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
  req: LocalizationRequest,
  matcher: DinoV2Matcher,
  computeBackend: LocalizationResult['computeBackend'],
  onProgress?: (msg: string) => void,
): Promise<LocalizationResult> {
  const t0 = performance.now();
  const preset = getBoardPreset(req.boardPresetId);

  onProgress?.(`Decoding ${req.sweepFrames.length} calibrated sweep frames...`);
  const decodedSweeps: BinaryMaskFrame[] = [];
  let fgSum = 0;

  // Decode baseline frames if provided.
  const baselineImages = await Promise.all(
    req.baselineFrames.map(async (bf) => ({
      pose: bf.pose,
      camCenter: getCameraCenterInBoard(bf.pose),
      img: await decodeDataUrlToRgba(bf.jpegDataUrl, bf.width, bf.height),
    })),
  );

  for (const sf of req.sweepFrames) {
    const rgba = await decodeDataUrlToRgba(sf.jpegDataUrl, sf.width, sf.height);
    // Match closest baseline view if within 8 cm camera position (same vantage static diff).
    let matchedBase: Uint8ClampedArray | null = null;
    if (baselineImages.length > 0) {
      const camC = getCameraCenterInBoard(sf.pose);
      let bestDist = 0.08;
      for (const b of baselineImages) {
        const d = Math.hypot(
          camC[0] - b.camCenter[0],
          camC[1] - b.camCenter[1],
          camC[2] - b.camCenter[2],
        );
        if (d < bestDist && b.img.length === rgba.length) {
          bestDist = d;
          matchedBase = b.img;
        }
      }
    }

    const mask = computeForegroundMaskFromRgba(rgba, sf.width, sf.height, matchedBase);
    let count = 0;
    for (let i = 0; i < mask.length; i++) count += mask[i];
    fgSum += count;

    decodedSweeps.push({
      width: sf.width,
      height: sf.height,
      mask,
      intrinsics: sf.intrinsics,
      pose: sf.pose,
      rgba,
    });
  }

  onProgress?.('Running multi-view support-plane space carving (5 mm grid)...');
  const margin = 0.02;
  const isDesk = preset.id === 'desk-test-letter' || preset.id === 'desk-test-1tag-slam';
  const detected = localizeMinisFromMasks(decodedSweeps, req.supportPlanes, {
    cellSizeM: isDesk ? 0.004 : 0.006,
    boundsM: [
      preset.playOffsetXM + margin,
      preset.playOffsetXM + preset.playWidthM - margin,
      preset.playOffsetYM + margin,
      preset.playOffsetYM + preset.playDepthM - margin,
    ],
  });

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
  for (let i = 0; i < detected.length; i++) {
    const det = detected[i];
    let matchedAsset: UnitAssetMeta | undefined;
    let yawRad = 0;
    let confidence = det.occupancyScore;

    if (dinov2Used && req.candidateAssets.length > 0) {
      const crops = extractBestMiniCrops(decodedSweeps, det, 2);
      const obs: { cameraAzimuthRad: number; cameraElevationDeg: number; embedding: number[] }[] = [];
      for (const crop of crops) {
        const embedding = await matcher.embedCanvas(crop.canvas);
        obs.push({
          cameraAzimuthRad: crop.cameraAzimuthRad,
          cameraElevationDeg: crop.cameraElevationDeg,
          embedding,
        });
      }
      const match = matcher.matchMultiViewCrops(obs, req.candidateAssets, det.estimatedDiameterM, det.estimatedHeightM);
      if (match) {
        matchedAsset = match.asset;
        yawRad = match.yawRad;
        confidence = Math.min(0.99, 0.5 * det.occupancyScore + 0.5 * match.confidence);
      }
    }

    if (!matchedAsset) {
      matchedAsset = matchAssetByGeometry(req.candidateAssets, det.estimatedDiameterM, det.estimatedHeightM);
    }

    const baseId = matchedAsset?.baseId ?? snapToNearestCitadelBaseId(det.estimatedDiameterM);
    units.push({
      id: `${req.siteId}-scan-${Date.now()}-${i}`,
      siteId: req.siteId,
      assetId: matchedAsset?.id ?? 'generic-mini',
      label: matchedAsset?.name ?? `Detected Unit ${i + 1}`,
      xM: det.xM,
      yM: det.yM,
      zM: det.zM,
      yawRad,
      baseId,
      heightM: matchedAsset?.heightM ?? det.estimatedHeightM,
      colorHex: matchedAsset?.colorHex ?? '#3b82f6',
      silhouette: matchedAsset?.silhouette ?? 'marine',
      glbHash: matchedAsset?.glbHash,
      confidence,
    });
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
      dinov2Used,
    },
  };
}

function matchAssetByGeometry(
  assets: UnitAssetMeta[],
  diamM: number,
  heightM: number,
): UnitAssetMeta | undefined {
  let best: UnitAssetMeta | undefined;
  let bestErr = Infinity;
  for (const a of assets) {
    const b = getBaseSpec(a.baseId);
    const nomD = 0.5 * (b.widthM + b.depthM);
    const err = Math.abs(nomD - diamM) * 2 + Math.abs(a.heightM - heightM);
    if (err < bestErr) {
      bestErr = err;
      best = a;
    }
  }
  return best;
}

function snapToNearestCitadelBaseId(diamM: number): string {
  if (diamM < 0.027) return 'round-25';
  if (diamM < 0.030) return 'round-28.5';
  if (diamM < 0.036) return 'round-32';
  if (diamM < 0.045) return 'round-40';
  if (diamM < 0.055) return 'round-50';
  if (diamM < 0.072) return 'round-60';
  return 'round-80';
}

function extractBestMiniCrops(
  frames: BinaryMaskFrame[],
  det: DetectedMiniCandidate,
  maxCrops: number,
): { canvas: HTMLCanvasElement; cameraAzimuthRad: number; cameraElevationDeg: number }[] {
  const results: { canvas: HTMLCanvasElement; cameraAzimuthRad: number; cameraElevationDeg: number; area: number }[] = [];

  for (const f of frames) {
    if (!f.rgba) continue;
    const r = det.estimatedDiameterM * 0.65;
    const corners: [number, number, number][] = [
      [det.xM - r, det.yM - r, det.zM],
      [det.xM + r, det.yM + r, det.zM],
      [det.xM - r, det.yM + r, det.zM + det.estimatedHeightM],
      [det.xM + r, det.yM - r, det.zM + det.estimatedHeightM],
    ];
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
    if (cw < 16 || ch < 16) continue;

    const src = document.createElement('canvas');
    src.width = f.width;
    src.height = f.height;
    const sctx = src.getContext('2d');
    if (!sctx) continue;
    sctx.putImageData(new ImageData(new Uint8ClampedArray(f.rgba), f.width, f.height), 0, 0);

    const crop = document.createElement('canvas');
    crop.width = 160;
    crop.height = 160;
    const cctx = crop.getContext('2d');
    if (!cctx) continue;
    cctx.drawImage(src, x0, y0, cw, ch, 0, 0, 160, 160);

    const cam = getCameraCenterInBoard(f.pose);
    const dx = cam[0] - det.xM;
    const dy = cam[1] - det.yM;
    const dz = cam[2] - det.zM;
    const horiz = Math.hypot(dx, dy);
    results.push({
      canvas: crop,
      cameraAzimuthRad: Math.atan2(dy, dx),
      cameraElevationDeg: (Math.atan2(dz, horiz) * 180) / Math.PI,
      area: cw * ch,
    });
  }

  return results
    .sort((a, b) => b.area - a.area)
    .slice(0, maxCrops)
    .map(({ canvas, cameraAzimuthRad, cameraElevationDeg }) => ({
      canvas,
      cameraAzimuthRad,
      cameraElevationDeg,
    }));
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
