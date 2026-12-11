export const INCH_TO_M = 0.0254;
export const MM_TO_M = 0.001;

export type BoardPresetId =
  | 'strike-force-1tag-slam'
  | 'desk-test-1tag-slam'
  | 'strike-force-44x60'
  | 'classic-46x70'
  | 'desk-test-letter';

export type BaseShape = 'round' | 'oval' | 'hull';

export interface CitadelBaseSpec {
  id: string;
  label: string;
  shape: BaseShape;
  /** Width along X in meters (diameter for round bases). */
  widthM: number;
  /** Depth along Y in meters (diameter for round bases). */
  depthM: number;
}

export const CITADEL_BASES: readonly CitadelBaseSpec[] = [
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

export function getBaseSpec(baseId: string): CitadelBaseSpec {
  return CITADEL_BASES.find((b) => b.id === baseId) ?? CITADEL_BASES[2];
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
  /** Procedural template when no custom .glb is attached. */
  kind: 'ruin-2story' | 'ruin-1story' | 'crater' | 'crate-stack' | 'custom-glb';
  /** Walkable horizontal support surfaces in board frame. */
  supportPlanes: SupportPlane[];
}

export interface TemplateViewEmbedding {
  elevationDeg: number;
  yawRad: number;
  /** L2-normalized embedding vector (e.g., 384-d DINOv2-ViT-S). */
  embedding: number[];
}

export interface UnitAssetMeta {
  id: string;
  name: string;
  faction: string;
  baseId: string;
  heightM: number;
  colorHex: string;
  /** Procedural silhouette style if no custom .glb scan is provided. */
  silhouette: 'marine' | 'terminator' | 'dreadnought' | 'tank' | 'monster' | 'custom-glb';
  glbHash?: string;
  /** Optional precomputed DINOv2-ViT-S multi-view embeddings for local/desktop pose matching. */
  templates?: TemplateViewEmbedding[];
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
  heightM: number;
  colorHex: string;
  silhouette: UnitAssetMeta['silhouette'];
  glbHash?: string;
  /** Localization confidence in [0, 1]. */
  confidence: number;
}

export interface SiteState {
  siteId: string;
  siteName: string;
  colorHex: string;
  boardPresetId: BoardPresetId;
  terrain: TerrainPiece[];
  units: PlacedUnit[];
  /** Asset catalog metadata owned by this site (binary .glb blobs transferred on demand). */
  assets: UnitAssetMeta[];
  updatedAt: number;
}

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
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
}

export interface LocalizationRequest {
  jobId: string;
  siteId: string;
  boardPresetId: BoardPresetId;
  supportPlanes: SupportPlane[];
  /** Optional empty-terrain baseline keyframes for change detection. */
  baselineFrames: SweepKeyframe[];
  /** Sweep keyframes containing current miniatures. */
  sweepFrames: SweepKeyframe[];
  /** Candidate army assets owned by this site. */
  candidateAssets: UnitAssetMeta[];
  /** Whether to run DINOv2-ViT-S WebGPU feature matching on detected crops. */
  useDinov2: boolean;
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
    dinov2Used: boolean;
  };
}
