import type { LocalizationDebugTrace } from '../debug/debugRecorder';

export const INCH_TO_M = 0.0254;
export const MM_TO_M = 0.001;

export type BoardPresetId =
  | 'banner-24x36'
  | 'banner-24x48'
  | 'letter-8.5x11';

export type BaseShape = 'none' | 'round' | 'oval' | 'hull';

export interface CitadelBaseSpec {
  id: string;
  label: string;
  shape: BaseShape;
  /** Width along X in meters (diameter = 2 * radius for round bases; 0 for 'none'). */
  widthM: number;
  /** Depth along Y in meters (diameter = 2 * radius for round bases; 0 for 'none'). */
  depthM: number;
  /** Optional base rotation around Z relative to the model (degrees, 0..360). */
  rotationDeg?: number;
}

export interface CustomBaseConfig {
  shape: 'none' | 'round' | 'oval';
  /** Circle radius in mm (used when shape === 'round'). */
  radiusMm: number;
  /** Ellipse length along local X in mm (used when shape === 'oval'). */
  ellipseLengthMm: number;
  /** Ellipse width along local Y in mm (used when shape === 'oval'). */
  ellipseWidthMm: number;
  /** Rotation of the base around Z relative to the model in degrees [0, 360). */
  rotationDeg: number;
}

export const NO_BASE_SPEC: CitadelBaseSpec = {
  id: 'none',
  label: 'No Base',
  shape: 'none',
  widthM: 0,
  depthM: 0,
  rotationDeg: 0,
};

export const CITADEL_BASES: readonly CitadelBaseSpec[] = [
  NO_BASE_SPEC,
  { id: 'round-25', label: '25 mm Round (Infantry)', shape: 'round', widthM: 0.025, depthM: 0.025 },
  { id: 'round-28.5', label: '28.5 mm Round (Troops)', shape: 'round', widthM: 0.0285, depthM: 0.0285 },
  { id: 'round-32', label: '32 mm Round (Space Marine)', shape: 'round', widthM: 0.032, depthM: 0.032 },
  { id: 'round-40', label: '40 mm Round (Terminator / HQ)', shape: 'round', widthM: 0.04, depthM: 0.04 },
  { id: 'round-50', label: '50 mm Round (Heavy / Centurion)', shape: 'round', widthM: 0.05, depthM: 0.05 },
  { id: 'round-60', label: '60 mm Round (Dreadnought / Monster)', shape: 'round', widthM: 0.06, depthM: 0.06 },
  { id: 'round-80', label: '80 mm Round (Walker)', shape: 'round', widthM: 0.08, depthM: 0.08 },
  { id: 'round-90', label: '90 mm Round (Redemptor)', shape: 'round', widthM: 0.09, depthM: 0.09 },
  { id: 'round-100', label: '100 mm Round (Centerpiece)', shape: 'round', widthM: 0.1, depthM: 0.1 },
  { id: 'oval-60x35', label: '60x35 mm Oval (Cavalry)', shape: 'oval', widthM: 0.06, depthM: 0.035 },
  { id: 'oval-75x42', label: '75x42 mm Oval (Outrider)', shape: 'oval', widthM: 0.075, depthM: 0.042 },
  { id: 'oval-90x52', label: '90x52 mm Oval (Biker / Chariot)', shape: 'oval', widthM: 0.09, depthM: 0.052 },
  { id: 'oval-105x70', label: '105x70 mm Oval (Armiger)', shape: 'oval', widthM: 0.105, depthM: 0.07 },
  { id: 'hull-rhino', label: 'Rhino Hull (115x75 mm)', shape: 'hull', widthM: 0.115, depthM: 0.075 },
  { id: 'hull-landraider', label: 'Land Raider Hull (170x115 mm)', shape: 'hull', widthM: 0.17, depthM: 0.115 },
];

function fmtMm(mm: number): string {
  const rounded = Math.round(mm * 10) / 10;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
}

export function normalizeBaseRotationDeg(deg: number): number {
  if (!Number.isFinite(deg)) return 0;
  const mod = ((deg % 360) + 360) % 360;
  return Math.round(mod * 10) / 10;
}

/** Encodes a user-configured base (none, circle by radius mm, or ellipse L x W mm) into a portable baseId string. */
export function buildBaseIdFromConfig(cfg: Pick<CustomBaseConfig, 'shape' | 'radiusMm' | 'ellipseLengthMm' | 'ellipseWidthMm'>): string {
  if (cfg.shape === 'none') return 'none';
  if (cfg.shape === 'round') {
    const rawR = Number.isFinite(cfg.radiusMm) && cfg.radiusMm > 0 ? cfg.radiusMm : 16;
    const r = Math.max(1, Math.min(250, rawR));
    return `circle-r${fmtMm(r)}`;
  }
  const rawL = Number.isFinite(cfg.ellipseLengthMm) && cfg.ellipseLengthMm > 0 ? cfg.ellipseLengthMm : 75;
  const rawW = Number.isFinite(cfg.ellipseWidthMm) && cfg.ellipseWidthMm > 0 ? cfg.ellipseWidthMm : 42;
  const len = Math.max(2, Math.min(500, rawL));
  const wid = Math.max(2, Math.min(500, rawW));
  return `ellipse-${fmtMm(len)}x${fmtMm(wid)}`;
}

/**
 * Resolves any baseId — `'none'`, custom `'circle-r<R>'`, custom `'ellipse-<L>x<W>'`,
 * arbitrary `'round-<D>'` / `'oval-<L>x<W>'`, or legacy preset IDs — into metric dimensions.
 */
export function getBaseSpec(baseId: string, rotationDeg = 0): CitadelBaseSpec {
  const rot = normalizeBaseRotationDeg(rotationDeg);
  if (!baseId || baseId === 'none') {
    return { ...NO_BASE_SPEC, rotationDeg: 0 };
  }

  const preset = CITADEL_BASES.find((b) => b.id === baseId);
  if (preset) {
    return { ...preset, rotationDeg: preset.shape === 'none' ? 0 : rot };
  }

  const circleMatch = /^circle-r(\d+(?:\.\d+)?)$/.exec(baseId);
  if (circleMatch) {
    const radiusMm = Math.max(1, Math.min(250, Number(circleMatch[1])));
    const diamM = (radiusMm * 2) * MM_TO_M;
    return {
      id: `circle-r${fmtMm(radiusMm)}`,
      label: `Circle ${fmtMm(radiusMm * 2)} mm Ø`,
      shape: 'round',
      widthM: diamM,
      depthM: diamM,
      rotationDeg: rot,
    };
  }

  const roundMatch = /^round-(\d+(?:\.\d+)?)$/.exec(baseId);
  if (roundMatch) {
    const diamMm = Math.max(2, Math.min(500, Number(roundMatch[1])));
    const diamM = diamMm * MM_TO_M;
    return {
      id: `round-${fmtMm(diamMm)}`,
      label: `Circle ${fmtMm(diamMm)} mm Ø`,
      shape: 'round',
      widthM: diamM,
      depthM: diamM,
      rotationDeg: rot,
    };
  }

  const ellipseMatch = /^(?:ellipse|oval)-(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)$/.exec(baseId);
  if (ellipseMatch) {
    const lenMm = Math.max(2, Math.min(500, Number(ellipseMatch[1])));
    const widMm = Math.max(2, Math.min(500, Number(ellipseMatch[2])));
    return {
      id: `ellipse-${fmtMm(lenMm)}x${fmtMm(widMm)}`,
      label: `Ellipse ${fmtMm(lenMm)}×${fmtMm(widMm)} mm`,
      shape: 'oval',
      widthM: lenMm * MM_TO_M,
      depthM: widMm * MM_TO_M,
      rotationDeg: rot,
    };
  }

  return { ...NO_BASE_SPEC, rotationDeg: 0 };
}

/** Converts any stored baseId + rotation into editable form values (radius in mm for circles, L x W mm for ellipses). */
export function parseBaseConfig(baseId: string, rotationDeg = 0): CustomBaseConfig {
  const spec = getBaseSpec(baseId, rotationDeg);
  if (spec.shape === 'none') {
    return {
      shape: 'none',
      radiusMm: 16,
      ellipseLengthMm: 75,
      ellipseWidthMm: 42,
      rotationDeg: 0,
    };
  }
  if (spec.shape === 'round') {
    const rMm = Math.round(((spec.widthM * 1000) / 2) * 10) / 10;
    return {
      shape: 'round',
      radiusMm: Math.max(1, rMm),
      ellipseLengthMm: 75,
      ellipseWidthMm: 42,
      rotationDeg: normalizeBaseRotationDeg(rotationDeg),
    };
  }
  // Both 'oval' and legacy 'hull' expose exact L x W mm dimensions in the custom editor.
  return {
    shape: 'oval',
    radiusMm: Math.max(1, Math.round(((Math.max(spec.widthM, spec.depthM) * 1000) / 2) * 10) / 10),
    ellipseLengthMm: Math.max(2, Math.round(spec.widthM * 1000 * 10) / 10),
    ellipseWidthMm: Math.max(2, Math.round(spec.depthM * 1000 * 10) / 10),
    rotationDeg: normalizeBaseRotationDeg(rotationDeg),
  };
}

export function formatBaseSummary(baseId: string, rotationDeg = 0): string {
  const spec = getBaseSpec(baseId, rotationDeg);
  if (spec.shape === 'none') return 'No base';
  const rot = normalizeBaseRotationDeg(rotationDeg);
  const rotSuffix = rot > 0.05 ? ` · ${fmtMm(rot)}°` : '';
  if (spec.shape === 'round') {
    const diamMm = spec.widthM * 1000;
    return `Circle ${fmtMm(diamMm)} mm Ø${rotSuffix}`;
  }
  if (spec.shape === 'oval') {
    return `Ellipse ${fmtMm(spec.widthM * 1000)}×${fmtMm(spec.depthM * 1000)} mm${rotSuffix}`;
  }
  return `${fmtMm(spec.widthM * 1000)}×${fmtMm(spec.depthM * 1000)} mm Hull${rotSuffix}`;
}

/**
 * Returns the effective horizontal footprint of a unit (meters) for localization matching,
 * silhouette scaling, and engagement/coherency rings—even when the unit has no base (`shape === 'none'`).
 */
export function getEffectiveFootprintM(item: {
  baseId: string;
  heightM: number;
  footprintWidthM?: number;
  footprintDepthM?: number;
}): { widthM: number; depthM: number; nominalDiamM: number } {
  const base = getBaseSpec(item.baseId);
  if (base.shape !== 'none' && base.widthM > 0 && base.depthM > 0) {
    return {
      widthM: base.widthM,
      depthM: base.depthM,
      nominalDiamM: 0.5 * (base.widthM + base.depthM),
    };
  }
  const fallback = Math.max(0.024, item.heightM * 0.55);
  const w = item.footprintWidthM && item.footprintWidthM > 0.004 ? item.footprintWidthM : fallback;
  const d = item.footprintDepthM && item.footprintDepthM > 0.004 ? item.footprintDepthM : w;
  return { widthM: w, depthM: d, nominalDiamM: 0.5 * (w + d) };
}

export interface BoardTagSpec {
  id: number;
  /** Center X on the board in meters (origin at bottom-left of mat). */
  xM: number;
  /** Center Y on the board in meters (origin at bottom-left of mat). */
  yM: number;
  /** Center Z on the board in meters (0 for flat mat tags). */
  zM: number;
  /** Physical side length of the outer 8x8 black square (excluding white quiet zone) in meters. */
  blackSizeM: number;
  /** Tag yaw rotation on the board in radians (0 = tag +X aligns with board +X, tag top aligns with +Y). */
  yawRad: number;
  label: string;
}

export interface BoardPreset {
  id: BoardPresetId;
  name: string;
  description: string;
  /** Physical cutting mat usable grid width along X in meters. */
  matWidthM: number;
  /** Physical cutting mat usable grid depth along Y in meters. */
  matDepthM: number;
  /** Playable battlefield width along X in meters. */
  playWidthM: number;
  /** Playable battlefield depth along Y in meters. */
  playDepthM: number;
  /** Offset of playable battlefield bottom-left inside the mat in meters. */
  playOffsetXM: number;
  playOffsetYM: number;
  /** Grid spacing in meters (1 inch = 0.0254 m). */
  gridStepM: number;
  tags: BoardTagSpec[];
}

export interface SupportPlane {
  id: string;
  /** Height Z above mat floor in meters. */
  zM: number;
  minXM: number;
  maxXM: number;
  minYM: number;
  maxYM: number;
  label: string;
}

export interface TerrainPiece {
  id: string;
  siteId: string;
  name: string;
  /** Position of terrain origin in board coordinates (meters). */
  xM: number;
  yM: number;
  zM: number;
  yawRad: number;
  /** Axis-aligned extent for procedural ruin proxy or mesh bounds (meters). */
  widthM: number;
  depthM: number;
  heightM: number;
  /** Optional custom imported .glb asset hash (transferred P2P via binary chunks). */
  glbHash?: string;
  /** Retained raw scan archive ID in IndexedDB so the terrain can be upgraded when scanner improves. */
  scanArchiveId?: string;
  /** Reconstruction pipeline used to build the current GLB asset. */
  reconstructionMode?: 'gaussian-splat' | 'tsdf' | 'photometric-vh' | 'visual-hull';
  /** Procedural template when no custom .glb is attached. */
  kind: 'ruin-2story' | 'ruin-1story' | 'crater' | 'crate-stack' | 'custom-glb';
  /** Walkable horizontal support surfaces in board frame. */
  supportPlanes: SupportPlane[];
  /** Optional LWW timestamp for syncing shared-player multi-device edits. */
  updatedAt?: number;
}

export interface TemplateViewEmbedding {
  elevationDeg: number;
  yawRad: number;
  /** L2-normalized embedding vector (e.g., 384-d DINOv2-ViT-S). */
  embedding: number[];
  /** FoundPose spatial patch grid dimension (e.g., 16 for 16x16 patches). */
  patchGridSize?: number;
  /** Flattened L2-normalized spatial patch embeddings, length = patchGridSize^2 * 384. */
  patchTokens?: number[] | Float32Array;
  /** Model-local 3D surface coordinates [mx, my, mz, ...] per patch in meters (Z-up). */
  patchPoints?: number[] | Float32Array;
  /** Per-patch foreground coverage / binary mask, length = patchGridSize^2. */
  patchMask?: number[] | Uint8Array;
}

export interface ColorSignature {
  /** Mean sRGB color [r, g, b] normalized in 0..1 across mesh surfaces/foreground pixels. */
  meanRgb: [number, number, number];
  /** Mean saturated accent sRGB [r, g, b] in 0..1 for painted armor/carapace highlights. */
  accentRgb?: [number, number, number];
  /** Fraction of samples with noticeable chromatic saturation. */
  saturatedFrac: number;
}

export interface UnitAssetMeta {
  id: string;
  name: string;
  faction: string;
  baseId: string;
  /** Optional base rotation around Z relative to the model (degrees, 0..360). */
  baseRotationDeg?: number;
  heightM: number;
  /** Measured X/Y mesh extents in meters (used when baseId === 'none' for matching & rings). */
  footprintWidthM?: number;
  footprintDepthM?: number;
  colorHex: string;
  /** Procedural silhouette style if no custom .glb scan is provided. */
  silhouette: 'marine' | 'terminator' | 'dreadnought' | 'tank' | 'monster' | 'custom-glb';
  glbHash?: string;
  /** Retained raw scan archive ID in IndexedDB so the unit can be re-processed when scanner upgrades. */
  scanArchiveId?: string;
  /** Reconstruction pipeline used to build the current GLB asset. */
  reconstructionMode?: 'gaussian-splat' | 'tsdf' | 'photometric-vh' | 'visual-hull';
  /** Lightweight color palette extracted from GLB/model for fast visual disambiguation. */
  colorSignature?: ColorSignature;
  /** Optional precomputed DINOv2-ViT-S multi-view embeddings for local/desktop pose matching. */
  templates?: TemplateViewEmbedding[];
  /** Optional LWW timestamp for syncing shared-player multi-device edits. */
  updatedAt?: number;
}

export interface PlacedUnit {
  id: string;
  siteId: string;
  assetId: string;
  label: string;
  /** Base center in board coordinates (meters, Z-up). */
  xM: number;
  yM: number;
  zM: number;
  /** Facing direction in radians (0 = +X, pi/2 = +Y). */
  yawRad: number;
  baseId: string;
  /** Optional base rotation around Z relative to the model (degrees, 0..360). */
  baseRotationDeg?: number;
  heightM: number;
  footprintWidthM?: number;
  footprintDepthM?: number;
  colorHex: string;
  silhouette: UnitAssetMeta['silhouette'];
  glbHash?: string;
  colorSignature?: ColorSignature;
  /** Localization confidence in [0, 1]. */
  confidence: number;
  /** Optional LWW timestamp for syncing shared-player multi-device edits. */
  updatedAt?: number;
}

export interface PendingScanInfo {
  jobId: string;
  name: string;
  kind: 'mini' | 'terrain';
  state: 'building' | 'queued';
  viewCount: number;
  baseId: string;
  baseRotationDeg: number;
  queuedAtMs: number;
  startedAtMs?: number;
}

export interface SiteState {
  siteId: string;
  siteName: string;
  /** Optional logical player/side ID allowing >1 physical devices/sites to share one army side. */
  playerId?: string;
  /** Display name for this logical player/side when linked across devices. */
  playerName?: string;
  colorHex: string;
  boardPresetId: BoardPresetId;
  /**
   * Coordinate convention for terrain, units, and supportPlanes:
   * `'center'` places `(0, 0, 0)` at the shared battlefield origin (center of play area), so
   * every player in a room can calibrate with any board preset independently. Legacy states without
   * this field used the bottom-left mat corner and are normalized automatically.
   */
  coordOrigin?: 'center' | 'mat-bottom-left';
  terrain: TerrainPiece[];
  units: PlacedUnit[];
  /** Asset catalog metadata owned by this site (binary .glb blobs transferred on demand). */
  assets: UnitAssetMeta[];
  /** LWW deletion timestamps (`entityId -> deletedAtMs`) for sibling devices on the same player side. */
  tombstones?: Record<string, number>;
  /** Optional summary of background 3D scan builds currently queued/computing on this site. */
  pendingScans?: PendingScanInfo[];
  updatedAt: number;
}

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
  /** Optional Brown-Conrady first radial distortion coefficient. */
  k1?: number;
  /** Optional Brown-Conrady second radial distortion coefficient. */
  k2?: number;
}

/**
 * Right-handed rigid transform from board coordinates (Z-up, meters) to OpenCV camera coordinates
 * (+X right, +Y down, +Z forward): p_cam = R * p_board + t.
 */
export interface BoardCameraPose {
  /** 3x3 rotation matrix in row-major order (length 9). */
  R: number[];
  /** 3-element translation vector in meters. */
  t: [number, number, number];
  /** Mean corner reprojection error in pixels. */
  reprojErrorPx: number;
  /** Number of fiducial tags contributing to this pose. */
  visibleTagIds: number[];
  timestampMs: number;
}

export interface SweepKeyframe {
  frameIndex: number;
  width: number;
  height: number;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  /** JPEG data URL or compressed base64 image for P2P compute peer transport. */
  jpegDataUrl: string;
  /** Optional metric Z-buffer depth map of static terrain (meters, Infinity on open mat). */
  terrainDepthM?: Float32Array | number[];
  /** Optional 3D-rendered static terrain RGBA buffer for terrain-aware baseline diffing. */
  terrainRgb?: Uint8ClampedArray | Uint8Array | number[];
  /** Optional monocular depth map (meters) aligned to board floor. */
  depthMap?: Float32Array | number[];
  /** Optional soft neural foreground alpha matte in [0, 1]. */
  alphaMask?: Float32Array | number[];
}

export interface LocalizedFrameSnapshot {
  frameId: string;
  siteId: string;
  siteName: string;
  colorHex: string;
  pose: BoardCameraPose;
  intrinsics: CameraIntrinsics;
  width: number;
  height: number;
  jpegDataUrl: string;
  reprojErrorPx: number;
  tagCount: number;
  slamInliers: number;
  qualityLabel: string;
  capturedAtMs: number;
}

export interface LocalizationRequest {
  jobId: string;
  siteId: string;
  boardPresetId: BoardPresetId;
  supportPlanes: SupportPlane[];
  /** Optional static terrain pieces on the local board (used for 3D occlusion fallback & remote compute). */
  terrainPieces?: TerrainPiece[];
  /** Optional empty-terrain baseline keyframes for change detection. */
  baselineFrames: SweepKeyframe[];
  /** Sweep keyframes containing current miniatures. */
  sweepFrames: SweepKeyframe[];
  /** Candidate army assets owned by this site. */
  candidateAssets: UnitAssetMeta[];
  /** Existing placed units on the board whose poses should be updated in-place (no add/remove). */
  existingUnits?: PlacedUnit[];
  /** When non-empty, only relocate these unit IDs while treating other existingUnits as stationary anchors. */
  selectedUnitIds?: string[];
  /** Whether to run DINOv2-ViT-S WebGPU feature matching on detected crops. */
  useDinov2: boolean;
  /** Collect full per-frame masks and per-unit solver diagnostics when Debug Mode is active. */
  collectDebugTrace?: boolean;
}

export interface RemoteScanViewPayload {
  azimuthDeg: number;
  elevationDeg: number;
  width: number;
  height: number;
  jpegDataUrl: string;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  detectedTags?: Array<{
    id: number;
    hamming: number;
    decisionMargin: number;
    corners: [
      { x: number; y: number },
      { x: number; y: number },
      { x: number; y: number },
      { x: number; y: number },
    ];
    center: { x: number; y: number };
  }>;
}

export interface RemoteScanRequest {
  jobId: string;
  kind: 'mini' | 'terrain';
  name: string;
  baseId: string;
  baseRotationDeg: number;
  usingCoaster: boolean;
  volume: {
    centerXM: number;
    centerYM: number;
    baseZM: number;
    radiusM: number;
    heightM: number;
  };
  tagSpecs: BoardTagSpec[];
  views: RemoteScanViewPayload[];
  options?: {
    outputFormat?: 'gaussian-splat' | 'mesh';
    adaptiveResolution?: boolean;
    useNeuralMatting?: boolean;
    useDepthEstimation?: boolean;
    usePhotometricCarving?: boolean;
    bakeUvTexture?: boolean;
    textureSize?: number;
  };
}

export interface RemoteScanResult {
  jobId: string;
  kind: 'mini' | 'terrain';
  name: string;
  baseId: string;
  baseRotationDeg: number;
  usingCoaster: boolean;
  volume: RemoteScanRequest['volume'];
  /** Base64-encoded binary .glb buffer for WebRTC RPC transport. */
  glbBase64: string;
  supportPlanes: SupportPlane[];
  sizeM: [number, number, number];
  vertexCount: number;
  triangleCount: number;
  occupiedVoxels: number;
  calibratedFovDeg: number;
  elapsedMs: number;
  reconstructionMode?: 'gaussian-splat' | 'tsdf' | 'photometric-vh' | 'visual-hull';
}

export interface RetainedScanViewRecord {
  azimuthDeg: number;
  elevationDeg: number;
  width: number;
  height: number;
  jpegDataUrl: string;
  intrinsics: CameraIntrinsics;
  pose: BoardCameraPose;
  detectedTags?: RemoteScanViewPayload['detectedTags'];
}

export interface RetainedScanArchive {
  archiveId: string;
  kind: 'mini' | 'terrain';
  name: string;
  baseId: string;
  baseRotationDeg: number;
  usingCoaster: boolean;
  volume: RemoteScanRequest['volume'];
  tagSpecs: BoardTagSpec[];
  views: RetainedScanViewRecord[];
  capturedAtMs: number;
  /** Timestamp of the most recent completed 3D build/upgrade from this archive. */
  lastBuiltAtMs?: number;
  /** Splat count produced by the most recent gaussian-splat build/upgrade. */
  lastBuiltSplatCount?: number;
  byteSize: number;
  calibratedFovDeg?: number;
  reconstructionMode?: 'gaussian-splat' | 'tsdf' | 'photometric-vh' | 'visual-hull';
}

export interface LocalizationResult {
  jobId: string;
  siteId: string;
  units: PlacedUnit[];
  computeBackend: 'local-webgpu' | 'local-cpu' | 'desktop-peer';
  elapsedMs: number;
  diagnostics: {
    framesUsed: number;
    foregroundPixelsAvg: number;
    clustersFound: number;
    matchedUnits?: number;
    dinov2Used: boolean;
    searchBoundsM?: [number, number, number, number];
    baselineMatchedFrames?: number;
    camSpreadM?: number;
    clusters?: Array<{ xM: number; yM: number; zM: number; diameterM: number; heightM: number; occ: number }>;
  };
  /** Populated only when `collectDebugTrace` is enabled for offline replay diagnosis. */
  debugTrace?: LocalizationDebugTrace;
}
