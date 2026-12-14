import * as THREE from 'three';
import * as THREE_WEBGPU from 'three/webgpu';
import * as TSL from 'three/tsl';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  BoardCameraPose,
  BoardPreset,
  CameraIntrinsics,
  ColorSignature,
  PlacedUnit,
  SiteState,
  TerrainPiece,
} from '../types/game';
import { ScanVolume } from '../scan/orbitScanner';
import type { HoldSweepPrompt, SyncFocusTarget } from '../pose/syncSweep';
import { computeOrbitViewFromArPose } from '../vision/poseQuality';
import {
  createArPlayAreaGuide,
  createCuttingMatGroup,
  createTerrainObject,
  createUnitObject,
  extractObjectColorSignature,
  isGaussianSplatNode,
  OcclusionRenderMode,
  parseGlbToBoardObject,
} from './models';
import {
  extractGaussianSplatBuffersFromObject,
  rasterizeGaussianSplatBuffers,
  RawGaussianSplatBuffers,
} from './splatRasterizer';

export type ViewMode = 'orbit' | 'ar';
export type LocalRenderStyle = 'occlude' | 'ghost' | 'solid';

export interface PickedBoardPiece {
  kind: 'unit' | 'terrain';
  id: string;
  siteId: string;
}

export interface RenderedAssetTemplateView {
  elevationDeg: number;
  yawRad: number;
  canvas: HTMLCanvasElement;
  /** Exact foreground mask (1 = model/base pixel, 0 = background), length = sizePx * sizePx. */
  alphaMask: Float32Array;
  /** Camera-space Z depth in meters (0 for background pixels), length = sizePx * sizePx. */
  depthM: Float32Array;
  /** Unit-local 3D coordinates (X, Y, Z) in meters packed as [x, y, z, ...], length = sizePx * sizePx * 3. */
  xyzLocalM: Float32Array;
  /** Exact pinhole camera intrinsics used for this rendered view. */
  intrinsics: CameraIntrinsics;
  /** Exact OpenCV pose (unit-local Z-up frame -> camera frame) used for this rendered view. */
  pose: BoardCameraPose;
}

export interface TerrainRenderViewInput {
  width: number;
  height: number;
  pose: BoardCameraPose;
  intrinsics: CameraIntrinsics;
}

export interface RenderedTerrainView {
  width: number;
  height: number;
  /** Metric camera-space Z depth in meters (`Infinity` where no static terrain is present). */
  terrainDepthM: Float32Array;
  /** Binary mask (1 = static terrain pixel, 0 = open mat / sky). */
  terrainMask: Uint8Array;
  /** Rendered RGBA pixels of static terrain (alpha = 0 where no static terrain is present). */
  terrainRgb: Uint8ClampedArray;
}

/**
 * Applies an OpenCV rigid pose (p_cam = R * p_world + t) and pinhole intrinsics K
 * onto a Three.js PerspectiveCamera (+X right, +Y up, -Z forward).
 */
export function applyOpenCvPoseToThreeCamera(
  camera: THREE.PerspectiveCamera,
  pose: BoardCameraPose,
  intrinsics: CameraIntrinsics,
  near = 0.02,
  far = 15.0,
): void {
  const { R, t } = pose;
  // Camera center in world/board coordinates: C = -R^T * t
  const cx = -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]);
  const cy = -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]);
  const cz = -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]);

  // R_cam_world = R^T * diag(1, -1, -1)
  const camWorld = new THREE.Matrix4().set(
    R[0], -R[3], -R[6], cx,
    R[1], -R[4], -R[7], cy,
    R[2], -R[5], -R[8], cz,
    0, 0, 0, 1,
  );
  camera.matrix.copy(camWorld);
  camera.matrixWorld.copy(camWorld);
  camera.matrixWorldInverse.copy(camWorld).invert();

  // Exact OpenGL pinhole projection matrix from intrinsics K.
  const { fx, fy, cx: px, cy: py, width, height } = intrinsics;
  const p00 = (2 * fx) / width;
  const p11 = (2 * fy) / height;
  const p02 = 1 - (2 * px) / width;
  const p12 = (2 * py) / height - 1;
  const p22 = -(far + near) / (far - near);
  const p23 = (-2 * far * near) / (far - near);

  camera.projectionMatrix.set(
    p00, 0, p02, 0,
    0, p11, p12, 0,
    0, 0, p22, p23,
    0, 0, -1, 0,
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

/**
 * Extracts OpenCV camera extrinsics `(R, t)` (where `p_cam = R * p_world + t`)
 * from a Three.js camera's `matrixWorld`.
 */
export function computeOpenCvExtrinsicsFromMatrixWorld(
  matrixWorld: THREE.Matrix4,
): { R: number[]; t: [number, number, number] } {
  const m = matrixWorld.elements;
  // Column 0 (+X right), negated Column 1 (+Y down), negated Column 2 (+Z forward).
  const R = [
    m[0], m[1], m[2],
    -m[4], -m[5], -m[6],
    -m[8], -m[9], -m[10],
  ];
  const cx = m[12];
  const cy = m[13];
  const cz = m[14];
  const t: [number, number, number] = [
    -(R[0] * cx + R[1] * cy + R[2] * cz),
    -(R[3] * cx + R[4] * cy + R[5] * cz),
    -(R[6] * cx + R[7] * cy + R[8] * cz),
  ];
  return { R, t };
}

/** Computes exact pinhole CameraIntrinsics matching a Three.js PerspectiveCamera vertical FOV. */
export function computePinholeIntrinsics(fovDeg: number, width: number, height: number): CameraIntrinsics {
  const fovRad = (fovDeg * Math.PI) / 180;
  const fy = (height * 0.5) / Math.tan(fovRad * 0.5);
  return {
    fx: fy,
    fy,
    cx: width * 0.5,
    cy: height * 0.5,
    width,
    height,
  };
}

/**
 * Unpacks bottom-up WebGL RGBA8 pixels produced by `createLinearDepthMaterial(maxDepthM)`
 * into top-down image-order `alphaMask` and metric `depthM`.
 */
export function unpackDepthRenderTargetPixels(
  rgbaPixels: Uint8Array,
  width: number,
  height: number,
  maxDepthM: number,
  backgroundDepthM = 0,
  bottomUp = true,
): { alphaMask: Float32Array; depthM: Float32Array } {
  const total = width * height;
  const alphaMask = new Float32Array(total);
  const depthM = new Float32Array(total);
  for (let y = 0; y < height; y++) {
    const srcRow = (bottomUp ? height - 1 - y : y) * width;
    const dstRow = y * width;
    for (let x = 0; x < width; x++) {
      const sOff = (srcRow + x) * 4;
      const dIdx = dstRow + x;
      const alpha = rgbaPixels[sOff + 3];
      if (alpha > 127) {
        const packed = rgbaPixels[sOff] * 256 + rgbaPixels[sOff + 1];
        alphaMask[dIdx] = 1;
        depthM[dIdx] = (packed / 65535) * maxDepthM;
      } else {
        alphaMask[dIdx] = 0;
        depthM[dIdx] = backgroundDepthM;
      }
    }
  }
  return { alphaMask, depthM };
}

/**
 * Flips bottom-up WebGL RGBA8 pixels into top-down image-order `Uint8ClampedArray`.
 */
export function flipWebGlRgbaRows(rgbaPixels: Uint8Array, width: number, height: number): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  const rowBytes = width * 4;
  for (let y = 0; y < height; y++) {
    const srcStart = (height - 1 - y) * rowBytes;
    const dstStart = y * rowBytes;
    out.set(rgbaPixels.subarray(srcStart, srcStart + rowBytes), dstStart);
  }
  return out;
}

/**
 * Unprojects per-pixel metric depth `depthM` into world/unit-local 3D coordinates `(X, Y, Z)`
 * using camera intrinsics `K` and OpenCV pose `(R, t)` (`p_cam = R * p_world + t`).
 */
export function unpackDepthBufferToXyz(
  depthM: Float32Array,
  alphaMask: Float32Array,
  width: number,
  height: number,
  intrinsics: CameraIntrinsics,
  pose: BoardCameraPose,
): Float32Array {
  const xyz = new Float32Array(width * height * 3);
  const { fx, fy, cx, cy } = intrinsics;
  const { R, t } = pose;
  for (let y = 0; y < height; y++) {
    const py = y + 0.5;
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (alphaMask[idx] <= 0.5) continue;
      const zCam = depthM[idx];
      if (!Number.isFinite(zCam) || zCam <= 0) continue;
      const xCam = ((x + 0.5 - cx) / fx) * zCam;
      const yCam = ((py - cy) / fy) * zCam;
      const dx = xCam - t[0];
      const dy = yCam - t[1];
      const dz = zCam - t[2];
      // p_world = R^T * (p_cam - t)
      const outIdx = idx * 3;
      xyz[outIdx] = R[0] * dx + R[3] * dy + R[6] * dz;
      xyz[outIdx + 1] = R[1] * dx + R[4] * dy + R[7] * dz;
      xyz[outIdx + 2] = R[2] * dx + R[5] * dy + R[8] * dz;
    }
  }
  return xyz;
}

/**
 * Aggregates per-pixel 3D coordinates into a coarse `gridSize x gridSize` patch grid
 * (e.g. `16x16` matching DINOv2-ViT-S/14 spatial tokens) for FoundPose 2D-3D matching.
 */
export function samplePatch3dCentroids(
  xyzLocalM: Float32Array,
  alphaMask: Float32Array,
  width: number,
  height: number,
  gridSize = 16,
): { patchPoints: number[]; patchForegroundFrac: number[] } {
  const patchCount = gridSize * gridSize;
  const patchPoints = new Array<number>(patchCount * 3).fill(0);
  const patchForegroundFrac = new Array<number>(patchCount).fill(0);

  for (let gy = 0; gy < gridSize; gy++) {
    const y0 = Math.floor((gy * height) / gridSize);
    const y1 = Math.max(y0 + 1, Math.floor(((gy + 1) * height) / gridSize));
    for (let gx = 0; gx < gridSize; gx++) {
      const x0 = Math.floor((gx * width) / gridSize);
      const x1 = Math.max(x0 + 1, Math.floor(((gx + 1) * width) / gridSize));
      let sumX = 0;
      let sumY = 0;
      let sumZ = 0;
      let fgCount = 0;
      let totalCount = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = y * width + x;
          totalCount++;
          if (alphaMask[idx] > 0.5) {
            const o = idx * 3;
            sumX += xyzLocalM[o];
            sumY += xyzLocalM[o + 1];
            sumZ += xyzLocalM[o + 2];
            fgCount++;
          }
        }
      }
      const pIdx = gy * gridSize + gx;
      patchForegroundFrac[pIdx] = totalCount > 0 ? fgCount / totalCount : 0;
      if (fgCount > 0) {
        patchPoints[pIdx * 3] = sumX / fgCount;
        patchPoints[pIdx * 3 + 1] = sumY / fgCount;
        patchPoints[pIdx * 3 + 2] = sumZ / fgCount;
      }
    }
  }
  return { patchPoints, patchForegroundFrac };
}

function createLinearDepthNodeMaterial(maxDepthM: number): THREE_WEBGPU.MeshBasicNodeMaterial {
  const mat = new THREE_WEBGPU.MeshBasicNodeMaterial();
  const d = TSL.clamp(TSL.positionView.z.negate().div(maxDepthM), 0, 1);
  const scaled = TSL.floor(d.mul(65535).add(0.5));
  const r = TSL.floor(scaled.div(256));
  const g = scaled.sub(r.mul(256));
  mat.fragmentNode = TSL.vec4(r.div(255), g.div(255), TSL.float(0), TSL.float(1));
  mat.side = THREE.DoubleSide;
  mat.depthTest = true;
  mat.depthWrite = true;
  return mat;
}

export interface ScenePieceEntry {
  visualKey: string;
  object: THREE.Group;
  xM: number;
  yM: number;
  zM: number;
  yawRad: number;
}

export interface SceneReconcileStats {
  created: number;
  updatedInPlace: number;
  unchanged: number;
  removed: number;
}

export interface DesiredScenePiece {
  key: string;
  visualKey: string;
  xM: number;
  yM: number;
  zM: number;
  yawRad: number;
  create: () => THREE.Group;
}

/** Computes a visual-identity key for a terrain piece (excluding transform x/y/z/yaw). */
export function computeTerrainVisualKey(
  piece: TerrainPiece,
  siteColorHex: string,
  mode: OcclusionRenderMode,
  glbVersion: number,
): string {
  return [
    piece.siteId,
    siteColorHex,
    mode,
    piece.glbHash ?? '',
    glbVersion,
    piece.kind,
    piece.widthM,
    piece.depthM,
    piece.heightM,
  ].join('|');
}

/** Computes a visual-identity key for a placed unit (excluding transform x/y/z/yaw). */
export function computeUnitVisualKey(
  unit: PlacedUnit,
  mode: OcclusionRenderMode,
  showEngagementRings: boolean,
  showCoherencyRings: boolean,
  glbVersion: number,
): string {
  return [
    unit.siteId,
    mode,
    showEngagementRings ? 1 : 0,
    showCoherencyRings ? 1 : 0,
    unit.glbHash ?? '',
    glbVersion,
    unit.baseId,
    unit.baseRotationDeg ?? 0,
    unit.colorHex,
    unit.silhouette,
    unit.heightM,
    unit.footprintWidthM ?? '',
    unit.footprintDepthM ?? '',
  ].join('|');
}

/**
 * Incrementally reconciles a scene entity group (`unitsGroup` or `terrainGroup`) against desired items.
 * - Preserves existing `THREE.Group` + `GaussianSplat` GPU buffers when `visualKey` matches,
 *   updating only `position` and `rotation.z` in-place.
 * - Creates/disposes only genuinely added, removed, or visually altered items.
 */
export function reconcileScenePieces(
  group: THREE.Group,
  entries: Map<string, ScenePieceEntry>,
  desired: ReadonlyArray<DesiredScenePiece>,
  onCreated?: (object: THREE.Group) => void,
): SceneReconcileStats {
  const stats: SceneReconcileStats = { created: 0, updatedInPlace: 0, unchanged: 0, removed: 0 };
  const nextKeys = new Set<string>();

  for (const item of desired) {
    nextKeys.add(item.key);
    const existing = entries.get(item.key);
    if (existing && existing.visualKey === item.visualKey) {
      if (
        existing.xM !== item.xM ||
        existing.yM !== item.yM ||
        existing.zM !== item.zM ||
        existing.yawRad !== item.yawRad
      ) {
        existing.object.position.set(item.xM, item.yM, item.zM);
        existing.object.rotation.set(0, 0, item.yawRad);
        existing.xM = item.xM;
        existing.yM = item.yM;
        existing.zM = item.zM;
        existing.yawRad = item.yawRad;
        stats.updatedInPlace++;
      } else {
        stats.unchanged++;
      }
      continue;
    }

    if (existing) {
      group.remove(existing.object);
      disposeSceneChild(existing.object, true);
      stats.removed++;
    }
    const obj = item.create();
    group.add(obj);
    onCreated?.(obj);
    entries.set(item.key, {
      visualKey: item.visualKey,
      object: obj,
      xM: item.xM,
      yM: item.yM,
      zM: item.zM,
      yawRad: item.yawRad,
    });
    stats.created++;
  }

  for (const [key, entry] of entries) {
    if (!nextKeys.has(key)) {
      group.remove(entry.object);
      disposeSceneChild(entry.object, true);
      entries.delete(key);
      stats.removed++;
    }
  }

  return stats;
}

export class ArTabletopRenderer {
  private readonly container: HTMLElement;
  private readonly renderer: THREE_WEBGPU.WebGPURenderer;
  private rendererReady = false;
  private offscreenRenderer: THREE_WEBGPU.WebGPURenderer | null = null;
  private offscreenInitPromise: Promise<void> | null = null;
  private readonly scene = new THREE.Scene();
  private readonly orbitCamera: THREE.PerspectiveCamera;
  private readonly arCamera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;

  private readonly matGroup = new THREE.Group();
  private readonly guideGroup = new THREE.Group();
  private readonly terrainGroup = new THREE.Group();
  private readonly unitsGroup = new THREE.Group();
  private readonly scanGuideGroup = new THREE.Group();
  private readonly syncFocusGroup = new THREE.Group();
  private readonly selectionGroup = new THREE.Group();
  private syncFocusSpinRing: THREE.Object3D | null = null;
  private syncFocusTone: HoldSweepPrompt['tone'] | null = null;
  private syncFocusKey = '';

  private readonly glbCache = new Map<string, THREE.Group>();
  private readonly glbVersionByHash = new Map<string, number>();
  private glbVersionCounter = 0;
  private readonly glbColorCache = new Map<string, ColorSignature>();
  private readonly splatBufferCache = new Map<string, RawGaussianSplatBuffers | null>();
  private readonly terrainEntries = new Map<string, ScenePieceEntry>();
  private readonly unitEntries = new Map<string, ScenePieceEntry>();
  private lastReconcileStats: SceneReconcileStats = {
    created: 0,
    updatedInPlace: 0,
    unchanged: 0,
    removed: 0,
  };
  private readonly raycaster = new THREE.Raycaster();

  private viewMode: ViewMode = 'orbit';
  private localRenderStyle: LocalRenderStyle = 'ghost';
  private showEngagementRings = false;
  private showCoherencyRings = false;
  private localSiteId: string;
  private arPerspectiveOwnerSiteId: string | null = null;
  private latestSites: SiteState[] = [];
  private selectedPieces: { kind: 'unit' | 'terrain'; id: string }[] = [];
  private activePose: BoardCameraPose | null = null;
  private activeIntrinsics: CameraIntrinsics | null = null;
  private webgpuAvailable = false;
  private readonly isMobileGpu: boolean;
  private dirLight: THREE.DirectionalLight | null = null;

  private rafId = 0;
  private paused = false;
  private renderDirty = true;
  private arPoseDirty = false;
  private sortBudget = {
    sortsThisFrame: 0,
    maxSortsPerFrame: 4,
    pendingSort: false,
    activeMoving: false,
  };
  private readonly boundTick = () => this.tick();
  private readonly onVisibilityChange = () => {
    if (typeof document === 'undefined') return;
    if (document.visibilityState === 'hidden') {
      this.setPaused(true);
    } else {
      this.setPaused(false);
    }
  };
  private readonly onPageHide = () => {
    this.setPaused(true);
  };
  private readonly onPageShow = () => {
    if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
      this.setPaused(false);
    }
  };

  constructor(container: HTMLElement, preset: BoardPreset, localSiteId: string) {
    this.container = container;
    this.localSiteId = localSiteId;
    this.webgpuAvailable = typeof navigator !== 'undefined' && 'gpu' in navigator;
    this.isMobileGpu =
      typeof window !== 'undefined' &&
      (Boolean(window.matchMedia?.('(pointer: coarse)')?.matches) ||
        Math.min(window.screen?.width || 9999, window.screen?.height || 9999) <= 768);

    this.renderer = new THREE_WEBGPU.WebGPURenderer({
      antialias: !this.isMobileGpu,
      alpha: true,
      powerPreference: 'high-performance',
    });
    const maxDpr = this.isMobileGpu ? 1.5 : 2;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, maxDpr));
    this.renderer.setSize(container.clientWidth || 640, container.clientHeight || 480);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    container.appendChild(this.renderer.domElement);

    // Z-up board coordinate frame for OrbitControls.
    this.orbitCamera = new THREE.PerspectiveCamera(
      48,
      (container.clientWidth || 640) / Math.max(1, container.clientHeight || 480),
      0.01,
      20,
    );
    this.orbitCamera.up.set(0, 0, 1);

    this.arCamera = new THREE.PerspectiveCamera(60, 16 / 9, 0.02, 15);
    this.arCamera.matrixAutoUpdate = false;

    this.controls = new OrbitControls(this.orbitCamera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.addEventListener('change', () => this.requestRender());
    this.controls.addEventListener('start', () => {
      this.sortBudget.activeMoving = true;
      this.requestRender();
    });
    this.controls.addEventListener('end', () => {
      this.sortBudget.activeMoving = false;
      this.requestRender();
    });

    this.setupLights();
    this.scene.add(
      this.matGroup,
      this.guideGroup,
      this.terrainGroup,
      this.unitsGroup,
      this.scanGuideGroup,
      this.syncFocusGroup,
      this.selectionGroup,
    );

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.onVisibilityChange);
      this.paused = document.visibilityState === 'hidden';
    }
    if (typeof window !== 'undefined') {
      window.addEventListener('pagehide', this.onPageHide);
      window.addEventListener('pageshow', this.onPageShow);
    }

    this.setBoardPreset(preset);
    this.requestRender();

    void this.renderer
      .init()
      .then(() => {
        this.rendererReady = true;
        this.updateVisibilityForMode();
        this.resize();
        if (this.dirLight) this.dirLight.shadow.needsUpdate = true;
        this.requestRender();
      })
      .catch(() => {
        this.rendererReady = false;
      });
  }

  get isWebGpuSupported(): boolean {
    return this.webgpuAvailable;
  }

  get domElement(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  /** Pauses/resumes all rendering immediately (e.g. when app enters background). */
  setPaused(paused: boolean): void {
    this.paused = paused;
    if (paused) {
      if (this.rafId !== 0) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
      return;
    }
    this.requestRender();
  }

  /** Schedules a single frame on demand (no continuous idle loop when scene/camera are static). */
  requestRender(): void {
    this.renderDirty = true;
    if (this.paused || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) {
      return;
    }
    if (this.rafId === 0) {
      this.rafId = requestAnimationFrame(this.boundTick);
    }
  }

  private setupLights(): void {
    const hemi = new THREE.HemisphereLight(0xeef5ff, 0x262c38, 0.95);
    hemi.position.set(0, 0, 3);
    this.scene.add(hemi);

    const dir = new THREE.DirectionalLight(0xfff6e5, 1.35);
    dir.position.set(1.2, -0.8, 2.4);
    dir.castShadow = true;
    const shadowSize = this.isMobileGpu ? 512 : 1024;
    dir.shadow.mapSize.set(shadowSize, shadowSize);
    dir.shadow.autoUpdate = false;
    dir.shadow.needsUpdate = true;
    dir.shadow.camera.near = 0.2;
    dir.shadow.camera.far = 6;
    const d = 1.3;
    dir.shadow.camera.left = -d;
    dir.shadow.camera.right = d;
    dir.shadow.camera.top = d;
    dir.shadow.camera.bottom = -d;
    this.dirLight = dir;
    this.scene.add(dir);
  }

  setBoardPreset(preset: BoardPreset): void {
    clearGroup(this.matGroup);
    clearGroup(this.guideGroup);

    this.matGroup.add(createCuttingMatGroup(preset));
    this.guideGroup.add(createArPlayAreaGuide(preset));

    const span = Math.max(preset.matWidthM, preset.matDepthM);
    this.orbitCamera.position.set(0, -span * 0.82, span * 0.68);
    this.controls.target.set(0, 0, 0);
    this.controls.update();

    this.updateVisibilityForMode();
    if (this.dirLight) this.dirLight.shadow.needsUpdate = true;
    this.requestRender();
  }

  /** Smoothly frames a freshly scanned mini or terrain piece up close in 3D Table view. */
  focusOnPoint(xM: number, yM: number, zM: number, distanceM: number): void {
    this.orbitCamera.position.set(xM, yM - distanceM * 0.85, zM + distanceM * 0.6);
    this.controls.target.set(xM, yM, zM);
    this.controls.update();
    this.requestRender();
  }

  setViewMode(mode: ViewMode): void {
    this.viewMode = mode;
    this.controls.enabled = mode === 'orbit';
    this.updateVisibilityForMode();
    this.syncSceneObjects();
    this.requestRender();
  }

  setLocalRenderStyle(style: LocalRenderStyle): void {
    this.localRenderStyle = style;
    this.syncSceneObjects();
  }

  /** Sets which player's physical camera perspective is currently displayed in AR (renders their physical site as ghost/occlude and opponents as solid). */
  setArPerspectiveOwner(siteId: string | null): void {
    const next = siteId && siteId !== this.localSiteId ? siteId : null;
    if (this.arPerspectiveOwnerSiteId === next) return;
    this.arPerspectiveOwnerSiteId = next;
    this.syncSceneObjects();
  }

  setRings(engagement: boolean, coherency: boolean): void {
    this.showEngagementRings = engagement;
    this.showCoherencyRings = coherency;
    this.syncSceneObjects();
  }

  private updateVisibilityForMode(): void {
    if (this.viewMode === 'ar') {
      this.scene.background = null;
      this.renderer.setClearColor(0x000000, 0);
      this.matGroup.visible = false;
      this.guideGroup.visible = !this.scanningIsolateActive;
    } else {
      this.scene.background = new THREE.Color(0x0d1117);
      this.renderer.setClearColor(0x0d1117, 1);
      this.matGroup.visible = true;
      this.guideGroup.visible = !this.scanningIsolateActive;
    }
    this.applyScanningIsolationVisibility();
  }

  private applyScanningIsolationVisibility(): void {
    const showTable = !this.scanningIsolateActive;
    this.unitsGroup.visible = showTable;
    this.terrainGroup.visible = showTable;
    this.selectionGroup.visible = showTable;
    this.syncFocusGroup.visible = showTable;
    this.guideGroup.visible = showTable;
  }

  async registerGlbBlob(
    hash: string,
    buffer: ArrayBuffer,
    targetHeightM?: number,
    options?: { deferSync?: boolean },
  ): Promise<void> {
    if (this.glbCache.has(hash)) return;
    const parsed = await parseGlbToBoardObject(buffer, targetHeightM);
    this.glbCache.set(hash, parsed.object);
    this.glbVersionCounter++;
    this.glbVersionByHash.set(hash, this.glbVersionCounter);
    this.splatBufferCache.set(hash, extractGaussianSplatBuffersFromObject(parsed.object));
    const sig = extractObjectColorSignature(parsed.object);
    if (sig) this.glbColorCache.set(hash, sig);
    if (!options?.deferSync) {
      this.syncSceneObjects();
    }
  }

  getRegisteredGlb(hash: string): THREE.Group | null {
    return this.glbCache.get(hash) ?? null;
  }

  getRegisteredSplatBuffers(hash: string): RawGaussianSplatBuffers | null {
    const cached = this.splatBufferCache.get(hash);
    if (cached !== undefined) return cached;
    const grp = this.glbCache.get(hash);
    if (!grp) return null;
    const extracted = extractGaussianSplatBuffersFromObject(grp);
    this.splatBufferCache.set(hash, extracted);
    return extracted;
  }

  getGlbColorSignature(hash: string): ColorSignature | undefined {
    const cached = this.glbColorCache.get(hash);
    if (cached) return cached;
    const grp = this.glbCache.get(hash);
    if (!grp) return undefined;
    const sig = extractObjectColorSignature(grp);
    if (sig) this.glbColorCache.set(hash, sig);
    return sig;
  }

  unregisterGlbBlob(hash: string): void {
    const grp = this.glbCache.get(hash);
    if (!grp) return;
    this.glbCache.delete(hash);
    this.glbVersionByHash.delete(hash);
    this.glbColorCache.delete(hash);
    this.splatBufferCache.delete(hash);
    // Remove scene instances referencing this GLB first so GPU wrappers detach before disposing shared geometry.
    this.syncSceneObjects();
    grp.traverse((obj) => {
      const gObj = obj as unknown as { isGaussianSplat?: boolean; splatGeometry?: THREE.BufferGeometry };
      if (gObj.isGaussianSplat) {
        gObj.splatGeometry?.dispose();
      }
      const m = obj as THREE.Mesh;
      if (m.isMesh) m.geometry?.dispose();
    });
  }

  getLastReconcileStats(): SceneReconcileStats {
    return { ...this.lastReconcileStats };
  }

  updateSites(sites: SiteState[]): void {
    this.latestSites = sites;
    this.syncSceneObjects();
  }

  private syncSceneObjects(): void {
    const activeOwnerId = this.arPerspectiveOwnerSiteId ?? this.localSiteId;
    const desiredTerrain: DesiredScenePiece[] = [];
    const desiredUnits: DesiredScenePiece[] = [];

    for (const site of this.latestSites) {
      const isActiveOwner = site.siteId === activeOwnerId;
      const mode: OcclusionRenderMode =
        this.viewMode === 'ar' && isActiveOwner ? this.localRenderStyle : 'solid';

      for (const piece of site.terrain) {
        const glbVersion = piece.glbHash ? (this.glbVersionByHash.get(piece.glbHash) ?? 0) : 0;
        const glb = piece.glbHash ? this.glbCache.get(piece.glbHash) : null;
        desiredTerrain.push({
          key: `${site.siteId}:${piece.id}`,
          visualKey: computeTerrainVisualKey(piece, site.colorHex, mode, glbVersion),
          xM: piece.xM,
          yM: piece.yM,
          zM: piece.zM,
          yawRad: piece.yawRad,
          create: () => createTerrainObject(piece, site.colorHex, mode, glb),
        });
      }

      for (const unit of site.units) {
        const glbVersion = unit.glbHash ? (this.glbVersionByHash.get(unit.glbHash) ?? 0) : 0;
        const glb = unit.glbHash ? this.glbCache.get(unit.glbHash) : null;
        desiredUnits.push({
          key: `${site.siteId}:${unit.id}`,
          visualKey: computeUnitVisualKey(
            unit,
            mode,
            this.showEngagementRings,
            this.showCoherencyRings,
            glbVersion,
          ),
          xM: unit.xM,
          yM: unit.yM,
          zM: unit.zM,
          yawRad: unit.yawRad,
          create: () =>
            createUnitObject(unit, mode, this.showEngagementRings, this.showCoherencyRings, glb),
        });
      }
    }

    const installBudget = (obj: THREE.Group) => this.installSceneSplatBudget(obj);
    const terrainStats = reconcileScenePieces(
      this.terrainGroup,
      this.terrainEntries,
      desiredTerrain,
      installBudget,
    );
    const unitStats = reconcileScenePieces(
      this.unitsGroup,
      this.unitEntries,
      desiredUnits,
      installBudget,
    );
    this.lastReconcileStats = {
      created: terrainStats.created + unitStats.created,
      updatedInPlace: terrainStats.updatedInPlace + unitStats.updatedInPlace,
      unchanged: terrainStats.unchanged + unitStats.unchanged,
      removed: terrainStats.removed + unitStats.removed,
    };

    const sceneMutated =
      this.lastReconcileStats.created > 0 ||
      this.lastReconcileStats.updatedInPlace > 0 ||
      this.lastReconcileStats.removed > 0;
    if (sceneMutated) {
      this.updateSelectionHighlight();
      if (this.dirLight) this.dirLight.shadow.needsUpdate = true;
      this.requestRender();
    }
  }

  private installSceneSplatBudget(root: THREE.Object3D): void {
    const budget = this.sortBudget;
    const mv = new THREE.Matrix4();
    const curDir = new THREE.Vector3();

    root.traverse((obj) => {
      if (!isGaussianSplatNode(obj)) return;
      const splat = obj as unknown as THREE.Object3D & {
        autoSort: boolean;
        onBeforeRender: (renderer: unknown, scene: unknown, camera: THREE.Camera, ...rest: unknown[]) => void;
        updateSort?: (renderer: unknown, camera: THREE.Camera) => boolean;
      };
      const origOnBeforeRender = splat.onBeforeRender;
      let sortedOnce = false;
      const lastDir = new THREE.Vector3(0, 0, 1);

      // Disable Three.js's unconditional 1.8° sort trigger on every instance so large armies stay smooth on mobile WebGPU.
      splat.autoSort = false;
      splat.onBeforeRender = (renderer, scene, camera, ...rest) => {
        if (typeof origOnBeforeRender === 'function') {
          origOnBeforeRender.call(splat, renderer, scene, camera, ...rest);
        }
        if (typeof splat.updateSort !== 'function') return;

        splat.updateWorldMatrix(true, false);
        mv.multiplyMatrices(camera.matrixWorldInverse, splat.matrixWorld);
        const e = mv.elements;
        curDir.set(e[2], e[6], e[10]).normalize();

        const threshold = budget.activeMoving ? 0.985 : 0.9985;
        if (!sortedOnce || curDir.dot(lastDir) < threshold) {
          if (budget.sortsThisFrame < budget.maxSortsPerFrame) {
            splat.updateSort(renderer, camera);
            lastDir.copy(curDir);
            sortedOnce = true;
            budget.sortsThisFrame++;
          } else {
            budget.pendingSort = true;
          }
        }
      };
    });
  }

  /**
   * Updates the AR camera extrinsics & exact pinhole projection matrix from a tracked BoardCameraPose.
   * Converts OpenCV camera coordinates (+X right, +Y down, +Z forward) to Three.js (+X right, +Y up, -Z forward).
   */
  setArCameraPose(pose: BoardCameraPose | null, intrinsics: CameraIntrinsics | null): void {
    const hadPose = Boolean(this.activePose);
    this.activePose = pose;
    this.activeIntrinsics = intrinsics;
    if (!pose || !intrinsics) {
      if (hadPose) {
        this.arPoseDirty = true;
        this.requestRender();
      }
      return;
    }
    applyOpenCvPoseToThreeCamera(this.arCamera, pose, intrinsics, 0.02, 15.0);
    this.arPoseDirty = true;
    this.requestRender();
  }

  /**
   * Aligns the 3D Table OrbitControls camera to match a tracked AR camera pose so switching
   * from AR to Table view preserves the user's current perspective over the battlefield.
   */
  syncOrbitCameraToPose(pose: BoardCameraPose | null | undefined, intrinsics?: CameraIntrinsics | null): boolean {
    const view = computeOrbitViewFromArPose(pose, intrinsics, this.orbitCamera.fov);
    if (!view) return false;

    const wasDamping = this.controls.enableDamping;
    this.controls.enableDamping = false;
    this.orbitCamera.position.set(view.position[0], view.position[1], view.position[2]);
    this.controls.target.set(view.target[0], view.target[1], view.target[2]);
    this.controls.update();
    this.controls.enableDamping = wasDamping;
    this.requestRender();
    return true;
  }

  /**
   * Raycasts a screen click (normalized device coordinates) onto the board floor or terrain surfaces.
   */
  pickBoardPoint(clientX: number, clientY: number): [number, number, number] | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -(((clientY - rect.top) / rect.height) * 2 - 1),
    );
    const cam = this.viewMode === 'ar' && this.activePose ? this.arCamera : this.orbitCamera;
    this.raycaster.far = Infinity;
    this.raycaster.setFromCamera(ndc, cam);

    // Check terrain surfaces first (allows clicking a 2nd-story ruin floor!).
    const terrainHits = this.raycaster.intersectObjects(this.terrainGroup.children, true);
    for (const hit of terrainHits) {
      if (hit.face && hit.face.normal) {
        const worldNormal = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
        if (worldNormal.z > 0.75) {
          return [hit.point.x, hit.point.y, hit.point.z];
        }
      }
    }

    // Fallback to flat board plane Z = 0.
    const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    const pt = new THREE.Vector3();
    const hit = this.raycaster.ray.intersectPlane(plane, pt);
    if (!hit) return null;
    return [pt.x, pt.y, 0];
  }

  /**
   * Raycasts placed units and terrain pieces at screen coordinates so players can select & remove pieces.
   */
  pickBoardPiece(clientX: number, clientY: number): PickedBoardPiece | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -(((clientY - rect.top) / rect.height) * 2 - 1),
    );
    const cam = this.viewMode === 'ar' && this.activePose ? this.arCamera : this.orbitCamera;
    this.raycaster.far = Infinity;
    this.raycaster.setFromCamera(ndc, cam);

    const targets = [...this.unitsGroup.children, ...this.terrainGroup.children];
    const hits = this.raycaster.intersectObjects(targets, true);
    for (const hit of hits) {
      let cur: THREE.Object3D | null = hit.object;
      let ignored = false;
      while (cur) {
        if (cur.userData?.ignorePick) {
          ignored = true;
          break;
        }
        const kind = cur.userData?.kind as 'unit' | 'terrain' | undefined;
        const siteId = cur.userData?.siteId as string | undefined;
        const id = kind === 'unit' ? (cur.userData?.unitId as string | undefined) : (cur.userData?.terrainId as string | undefined);
        if (kind && id && siteId) {
          return { kind, id, siteId };
        }
        cur = cur.parent;
      }
      if (ignored) continue;
    }
    return null;
  }

  /** Highlights one or more currently selected local unit or terrain pieces in amber on the tabletop. */
  setSelectedPieces(selected: { kind: 'unit' | 'terrain'; id: string }[]): void {
    this.selectedPieces = selected.slice();
    this.updateSelectionHighlight();
    this.requestRender();
  }

  private updateSelectionHighlight(): void {
    clearGroup(this.selectionGroup);
    if (this.selectedPieces.length === 0) return;

    for (const item of this.selectedPieces) {
      const searchGroup = item.kind === 'unit' ? this.unitsGroup : this.terrainGroup;
      const idKey = item.kind === 'unit' ? 'unitId' : 'terrainId';
      const target = searchGroup.children.find(
        (c) => c.userData?.siteId === this.localSiteId && c.userData?.[idKey] === item.id,
      );
      if (!target) continue;

      const box = new THREE.Box3().setFromObject(target);
      if (box.isEmpty()) continue;
      box.expandByScalar(0.004);
      this.selectionGroup.add(new THREE.Box3Helper(box, 0xf5b441));

      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      const rInner = Math.max(0.012, Math.max(size.x, size.y) * 0.52);
      const halo = new THREE.Mesh(
        new THREE.RingGeometry(rInner, rInner + 0.004, 40),
        new THREE.MeshBasicMaterial({
          color: 0xf5b441,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.9,
        }),
      );
      halo.position.set(center.x, center.y, Math.max(0.0015, box.min.z + 0.0015));
      this.selectionGroup.add(halo);
    }
  }

  private scanGuideKey = '';
  private scanningIsolateActive = false;

  /**
   * Renders a live 3D translucent cylinder cage plus 2 elevation capture rings (lower green ring
   * & upper blue ring) showing incomplete camera angles brightly in AR space.
   * Isolates the scanning zone so placed units, terrain, and board guides stay hidden while scanning.
   */
  setScanVolumeGuide(
    volume: ScanVolume | null,
    sectors?: ReadonlyMap<number, unknown>,
    currentRing: 0 | 1 = 0,
    currentSector = -1,
    phase: 'ready' | 'capturing' | 'awaiting-swap' = 'ready',
  ): void {
    const nextIsolate = volume !== null;
    if (this.scanningIsolateActive !== nextIsolate) {
      this.scanningIsolateActive = nextIsolate;
      this.applyScanningIsolationVisibility();
      this.requestRender();
    }
    if (!volume) {
      if (this.scanGuideGroup.children.length > 0) {
        clearGroup(this.scanGuideGroup);
        this.requestRender();
      }
      this.scanGuideKey = '';
      return;
    }

    let maskBits = 0;
    if (sectors) {
      for (let i = 0; i < 24; i++) {
        if (sectors.has(i)) maskBits |= 1 << i;
      }
    }
    const key = `${volume.centerXM.toFixed(3)},${volume.centerYM.toFixed(3)},${volume.baseZM.toFixed(3)},${volume.radiusM.toFixed(3)},${volume.heightM.toFixed(3)},${maskBits},${currentRing},${currentSector},${phase}`;
    if (key === this.scanGuideKey) return;
    this.scanGuideKey = key;

    clearGroup(this.scanGuideGroup);

    const r = volume.radiusM;
    const h = volume.heightM;
    const grp = new THREE.Group();
    grp.position.set(volume.centerXM, volume.centerYM, volume.baseZM);

    // Base glowing ring.
    const baseRing = new THREE.Mesh(
      new THREE.RingGeometry(Math.max(0.002, r - 0.003), r, 48),
      new THREE.MeshBasicMaterial({ color: 0xf5b441, side: THREE.DoubleSide, transparent: true, opacity: 0.9 }),
    );
    baseRing.position.z = 0.0012;
    grp.add(baseRing);

    // Top ring + 4 vertical posts forming a clean 3D scan cage.
    const topPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 48; i++) {
      const a = (2 * Math.PI * i) / 48;
      topPts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, h));
    }
    const lineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.48 });
    grp.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(topPts), lineMat));

    const postPts: THREE.Vector3[] = [];
    for (let k = 0; k < 4; k++) {
      const a = (Math.PI * 0.5) * k;
      const x = Math.cos(a) * r;
      const y = Math.sin(a) * r;
      postPts.push(new THREE.Vector3(x, y, 0), new THREE.Vector3(x, y, h));
    }
    grp.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(postPts), lineMat));

    // Two 3D orbital capture-progress rings around the scan volume so incomplete camera angles glow in AR:
    //  - Ring 0 (outer/lower, green): 10-38 deg elevation
    //  - Ring 1 (inner/upper, blue):  38-72 deg elevation
    if (phase !== 'awaiting-swap') {
      const ringSpecs: Array<{
        ring: 0 | 1;
        radius: number;
        zM: number;
        incompleteColor: number;
        capturedColor: number;
      }> = [
        {
          ring: 0,
          radius: Math.max(r * 1.48, r + 0.022),
          zM: Math.max(0.014, h * 0.32),
          incompleteColor: 0x4ade80,
          capturedColor: 0x166534,
        },
        {
          ring: 1,
          radius: Math.max(r * 1.18, r + 0.009),
          zM: Math.max(0.032, h * 0.88),
          incompleteColor: 0x38bdf8,
          capturedColor: 0x1e3a8a,
        },
      ];

      for (const spec of ringSpecs) {
        const bandW = 0.0048;
        for (let s = 0; s < 12; s++) {
          const captured = Boolean(sectors?.has(spec.ring * 12 + s));
          const isCurr = s === currentSector && spec.ring === currentRing;
          // In `ready` mode, highlight all 24 target angles; during capture, glow incomplete angles
          // brightly and fade completed angles into subtle dark traces so gaps stand out immediately!
          const aStart = (s * 30 + 3) * (Math.PI / 180);
          const aLen = 24 * (Math.PI / 180);
          const color = isCurr ? 0xfbbf24 : captured ? spec.capturedColor : spec.incompleteColor;
          const opacity = isCurr ? 0.96 : captured ? 0.2 : 0.88;
          const arcGeo = new THREE.RingGeometry(
            spec.radius - (isCurr || !captured ? bandW : bandW * 0.45),
            spec.radius,
            6,
            1,
            aStart,
            aLen,
          );
          const arcMesh = new THREE.Mesh(
            arcGeo,
            new THREE.MeshBasicMaterial({
              color,
              side: THREE.DoubleSide,
              transparent: true,
              opacity,
              depthWrite: false,
            }),
          );
          arcMesh.position.z = spec.zM;
          grp.add(arcMesh);

          if (!captured) {
            const aMid = aStart + aLen * 0.5;
            const dot = new THREE.Mesh(
              new THREE.CircleGeometry(isCurr ? 0.0048 : 0.0034, 12),
              new THREE.MeshBasicMaterial({
                color: isCurr ? 0xfef08a : spec.incompleteColor,
                side: THREE.DoubleSide,
                transparent: true,
                opacity: 0.95,
                depthWrite: false,
              }),
            );
            dot.position.set(
              Math.cos(aMid) * (spec.radius - bandW * 0.5),
              Math.sin(aMid) * (spec.radius - bandW * 0.5),
              spec.zM + 0.0005,
            );
            grp.add(dot);
          }
        }
      }
    }

    this.scanGuideGroup.add(grp);
    this.requestRender();
  }

  /** Highlights the pivot center & circular orbit zone to pan around while holding Sync. */
  setSyncFocusGuide(
    focus: SyncFocusTarget | null,
    tone: HoldSweepPrompt['tone'] = 'need-pan',
  ): void {
    if (!focus) {
      if (this.syncFocusGroup.children.length > 0) {
        clearGroup(this.syncFocusGroup);
        this.requestRender();
      }
      this.syncFocusSpinRing = null;
      this.syncFocusTone = null;
      this.syncFocusKey = '';
      return;
    }
    const key = `${focus.centerXM.toFixed(3)},${focus.centerYM.toFixed(3)},${focus.centerZM.toFixed(3)},${focus.radiusM.toFixed(3)},${tone}`;
    if (key === this.syncFocusKey && this.syncFocusTone === tone) return;
    this.syncFocusKey = key;
    this.syncFocusTone = tone;
    clearGroup(this.syncFocusGroup);

    const ringHex = tone === 'ready' ? 0x4ade80 : tone === 'good-arc' ? 0x38bdf8 : 0xf5b441;
    const grp = new THREE.Group();
    grp.position.set(focus.centerXM, focus.centerYM, focus.centerZM);

    // Center focus bullseye disc + crosshairs on support surface.
    const centerDot = new THREE.Mesh(
      new THREE.CircleGeometry(0.011, 24),
      new THREE.MeshBasicMaterial({ color: ringHex, side: THREE.DoubleSide, transparent: true, opacity: 0.92 }),
    );
    centerDot.position.z = 0.0022;
    grp.add(centerDot);

    const innerRing = new THREE.Mesh(
      new THREE.RingGeometry(0.017, 0.022, 32),
      new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, transparent: true, opacity: 0.95 }),
    );
    innerRing.position.z = 0.0024;
    grp.add(innerRing);

    // Vertical beacon pin at exact focus center so occluded floor targets stay visible above terrain.
    const beaconGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0.002),
      new THREE.Vector3(0, 0, 0.095),
    ]);
    grp.add(new THREE.Line(beaconGeo, new THREE.LineBasicMaterial({ color: ringHex, transparent: true, opacity: 0.85 })));

    // Rotating dashed orbit ring enclosing the target unit(s).
    const orbitPts: THREE.Vector3[] = [];
    const r = focus.radiusM;
    for (let i = 0; i <= 64; i++) {
      const a = (Math.PI * 2 * i) / 64;
      orbitPts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0.002));
    }
    const spinLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(orbitPts),
      new THREE.LineDashedMaterial({ color: ringHex, dashSize: 0.025, gapSize: 0.015, transparent: true, opacity: 0.92 }),
    );
    spinLine.computeLineDistances();
    grp.add(spinLine);
    this.syncFocusSpinRing = spinLine;

    this.syncFocusGroup.add(grp);
    this.requestRender();
  }

  private async ensureOffscreenRenderer(): Promise<THREE_WEBGPU.WebGPURenderer> {
    if (!this.offscreenRenderer) {
      this.offscreenRenderer = new THREE_WEBGPU.WebGPURenderer({
        antialias: false,
        alpha: true,
        powerPreference: 'high-performance',
      });
      this.offscreenInitPromise = this.offscreenRenderer.init().then(() => undefined);
    }
    if (this.offscreenInitPromise) {
      await this.offscreenInitPromise;
    }
    return this.offscreenRenderer;
  }

  /**
   * Renders offscreen canonical RGBA snapshots of a unit on `#111418` background alongside
   * exact foreground alpha mask, metric Z-buffer depth, and unit-local 3D XYZ coordinates
   * (for FoundPose patch-level 2D-3D pose estimation & DINOv2 template indexing).
   * Supports regular triangle meshes, native `GaussianSplat` assets, and hybrid mesh+splat models.
   */
  async renderAssetTemplateViews(
    unitPreview: PlacedUnit,
    elevationsDeg: number[],
    yawSteps: number,
    sizePx = 160,
  ): Promise<RenderedAssetTemplateView[]> {
    const tmpScene = new THREE.Scene();
    const bgColor = new THREE.Color(0x111418);
    tmpScene.background = bgColor;
    tmpScene.add(new THREE.HemisphereLight(0xffffff, 0x22262e, 1.1));
    const dl = new THREE.DirectionalLight(0xffffff, 1.1);
    dl.position.set(0.3, -0.3, 0.5);
    tmpScene.add(dl);

    const glb = unitPreview.glbHash ? this.glbCache.get(unitPreview.glbHash) : null;
    const unitObj = createUnitObject(
      { ...unitPreview, xM: 0, yM: 0, zM: 0, yawRad: 0 },
      'solid',
      false,
      false,
      glb,
    );
    tmpScene.add(unitObj);
    unitObj.updateMatrixWorld(true);

    const splatBuffers = extractGaussianSplatBuffersFromObject(unitObj);
    const splatNodes: THREE.Object3D[] = [];
    const helperLines: THREE.Object3D[] = [];
    let hasMesh = false;
    unitObj.traverse((obj) => {
      if ((obj as unknown as { isGaussianSplat?: boolean }).isGaussianSplat) {
        splatNodes.push(obj);
      } else if ((obj as THREE.Line).isLine) {
        helperLines.push(obj);
      } else if ((obj as THREE.Mesh).isMesh) {
        hasMesh = true;
      }
    });

    const fovDeg = 35;
    const cam = new THREE.PerspectiveCamera(fovDeg, 1, 0.005, 5);
    cam.up.set(0, 0, 1);
    const intrinsics = computePinholeIntrinsics(fovDeg, sizePx, sizePx);

    const maxDepthM = 2.5;
    const offRenderer = hasMesh ? await this.ensureOffscreenRenderer() : null;
    const isWebGL = Boolean(
      (offRenderer?.backend as unknown as { isWebGLBackend?: boolean } | undefined)?.isWebGLBackend,
    );
    const depthMat = hasMesh ? createLinearDepthNodeMaterial(maxDepthM) : null;
    const rgbTarget = hasMesh
      ? new THREE.RenderTarget(sizePx, sizePx, {
          minFilter: THREE.LinearFilter,
          magFilter: THREE.LinearFilter,
          format: THREE.RGBAFormat,
          type: THREE.UnsignedByteType,
          depthBuffer: true,
        })
      : null;
    const depthTarget = hasMesh
      ? new THREE.RenderTarget(sizePx, sizePx, {
          minFilter: THREE.NearestFilter,
          magFilter: THREE.NearestFilter,
          format: THREE.RGBAFormat,
          type: THREE.UnsignedByteType,
          depthBuffer: true,
        })
      : null;

    const maxSpanM = Math.max(
      unitPreview.heightM,
      unitPreview.footprintWidthM ?? 0,
      unitPreview.footprintDepthM ?? 0,
      0.04,
    );
    const radius = maxSpanM * 2.4;
    const targetZ = unitPreview.heightM * 0.45;
    const views: RenderedAssetTemplateView[] = [];

    try {
      for (const elevDeg of elevationsDeg) {
        const elev = (elevDeg * Math.PI) / 180;
        for (let k = 0; k < yawSteps; k++) {
          const yawRad = (2 * Math.PI * k) / yawSteps;
          cam.position.set(
            Math.cos(yawRad) * Math.cos(elev) * radius,
            Math.sin(yawRad) * Math.cos(elev) * radius,
            targetZ + Math.sin(elev) * radius,
          );
          cam.lookAt(0, 0, targetZ);
          cam.updateMatrixWorld(true);

          const { R, t } = computeOpenCvExtrinsicsFromMatrixWorld(cam.matrixWorld);
          const pose: BoardCameraPose = {
            R,
            t,
            reprojErrorPx: 0,
            visibleTagIds: [],
            timestampMs: 0,
          };

          let outRgba: Uint8ClampedArray;
          let alphaMask: Float32Array;
          let depthM: Float32Array;

          if (hasMesh && offRenderer && depthMat && rgbTarget && depthTarget) {
            offRenderer.setSize(sizePx, sizePx);
            for (const sn of splatNodes) sn.visible = false;

            // 1. Canonical RGB render of triangle meshes on #111418 background.
            tmpScene.background = bgColor;
            tmpScene.overrideMaterial = null;
            for (const line of helperLines) line.visible = true;
            offRenderer.setRenderTarget(rgbTarget);
            offRenderer.setClearColor(0x111418, 1);
            offRenderer.clear(true, true, false);
            offRenderer.render(tmpScene, cam);
            const rawRgbView = await offRenderer.readRenderTargetPixelsAsync(rgbTarget, 0, 0, sizePx, sizePx);
            const rawRgb = new Uint8Array(rawRgbView.buffer, rawRgbView.byteOffset, rawRgbView.byteLength);

            // 2. Exact foreground mask + metric linear Z-buffer pass.
            tmpScene.background = null;
            tmpScene.overrideMaterial = depthMat as unknown as THREE.Material;
            for (const line of helperLines) line.visible = false;
            offRenderer.setRenderTarget(depthTarget);
            offRenderer.setClearColor(0x000000, 0);
            offRenderer.clear(true, true, false);
            offRenderer.render(tmpScene, cam);
            const rawDepthView = await offRenderer.readRenderTargetPixelsAsync(depthTarget, 0, 0, sizePx, sizePx);
            const rawDepth = new Uint8Array(rawDepthView.buffer, rawDepthView.byteOffset, rawDepthView.byteLength);
            offRenderer.setRenderTarget(null);

            outRgba = isWebGL ? flipWebGlRgbaRows(rawRgb, sizePx, sizePx) : new Uint8ClampedArray(rawRgb);
            const unpacked = unpackDepthRenderTargetPixels(
              rawDepth,
              sizePx,
              sizePx,
              maxDepthM,
              0,
              isWebGL,
            );
            alphaMask = unpacked.alphaMask;
            depthM = unpacked.depthM;
          } else {
            outRgba = new Uint8ClampedArray(sizePx * sizePx * 4);
            for (let p = 0; p < outRgba.length; p += 4) {
              outRgba[p] = 17;
              outRgba[p + 1] = 20;
              outRgba[p + 2] = 24;
              outRgba[p + 3] = 255;
            }
            alphaMask = new Float32Array(sizePx * sizePx);
            depthM = new Float32Array(sizePx * sizePx);
          }

          // 3. Composite GaussianSplat layers on top with metric depth occlusion.
          if (splatBuffers && splatBuffers.count > 0) {
            const splatOut = rasterizeGaussianSplatBuffers(splatBuffers, {
              width: sizePx,
              height: sizePx,
              pose,
              intrinsics,
              initialRgba: outRgba,
              initialDepthM: depthM,
              backgroundDepthM: 0,
              outputSrgb: true,
            });
            outRgba = splatOut.rgba;
            alphaMask = splatOut.alphaMask;
            depthM = splatOut.depthM;
          }

          const copy = document.createElement('canvas');
          copy.width = sizePx;
          copy.height = sizePx;
          const ctx = copy.getContext('2d');
          ctx?.putImageData(new ImageData(new Uint8ClampedArray(outRgba), sizePx, sizePx), 0, 0);

          const xyzLocalM = unpackDepthBufferToXyz(
            depthM,
            alphaMask,
            sizePx,
            sizePx,
            intrinsics,
            pose,
          );

          views.push({
            elevationDeg: elevDeg,
            yawRad,
            canvas: copy,
            alphaMask,
            depthM,
            xyzLocalM,
            intrinsics: { ...intrinsics },
            pose,
          });
        }
      }
    } finally {
      tmpScene.overrideMaterial = null;
      for (const sn of splatNodes) sn.visible = true;
      for (const line of helperLines) line.visible = true;
      rgbTarget?.dispose();
      depthTarget?.dispose();
      depthMat?.dispose();
    }

    return views;
  }

  /**
   * Renders the local site's static `TerrainPiece`s into a sequence of calibrated sweep
   * camera views `(pose, intrinsics)` producing metric `Float32Array` Z-buffer depth maps
   * (`Infinity` on open mat/sky) and expected RGBA renders (alpha = 0 where no static terrain exists).
   * Supports triangle meshes, procedural terrain, and native `GaussianSplat` terrain scans.
   */
  async renderTerrainDepthAndRgbViews(
    views: TerrainRenderViewInput[],
    siteIdOrOptions?: string | { siteId?: string; terrainPieces?: TerrainPiece[]; siteColorHex?: string },
  ): Promise<RenderedTerrainView[]> {
    if (views.length === 0) return [];
    const opts = typeof siteIdOrOptions === 'string' ? { siteId: siteIdOrOptions } : (siteIdOrOptions ?? {});
    const targetSiteId = opts.siteId ?? this.localSiteId;
    const site = this.latestSites.find((s) => s.siteId === targetSiteId);
    const pieces = opts.terrainPieces ?? site?.terrain ?? [];
    const siteColorHex = opts.siteColorHex ?? site?.colorHex ?? '#64748b';

    if (pieces.length === 0) {
      return views.map((v) => {
        const total = v.width * v.height;
        const terrainDepthM = new Float32Array(total);
        terrainDepthM.fill(Number.POSITIVE_INFINITY);
        return {
          width: v.width,
          height: v.height,
          terrainDepthM,
          terrainMask: new Uint8Array(total),
          terrainRgb: new Uint8ClampedArray(total * 4),
        };
      });
    }

    const tmpScene = new THREE.Scene();
    const hemi = new THREE.HemisphereLight(0xeef5ff, 0x262c38, 0.95);
    hemi.position.set(0, 0, 3);
    tmpScene.add(hemi);
    const dl = new THREE.DirectionalLight(0xfff6e5, 1.35);
    dl.position.set(1.2, -0.8, 2.4);
    tmpScene.add(dl);

    const splatPieces: Array<{ piece: TerrainPiece; buffers: RawGaussianSplatBuffers }> = [];
    let hasMesh = false;
    for (const piece of pieces) {
      const glb = piece.glbHash ? this.glbCache.get(piece.glbHash) : null;
      const obj = createTerrainObject(piece, siteColorHex, 'solid', glb);
      tmpScene.add(obj);
      const splatBuf = piece.glbHash ? this.getRegisteredSplatBuffers(piece.glbHash) : null;
      if (splatBuf && splatBuf.count > 0) {
        splatPieces.push({ piece, buffers: splatBuf });
      }
      obj.traverse((child) => {
        if (!(child as unknown as { isGaussianSplat?: boolean }).isGaussianSplat && (child as THREE.Mesh).isMesh) {
          hasMesh = true;
        }
      });
    }

    const cam = new THREE.PerspectiveCamera(60, 1, 0.02, 15.0);
    cam.matrixAutoUpdate = false;

    const maxDepthM = 8.0;
    const offRenderer = hasMesh ? await this.ensureOffscreenRenderer() : null;
    const isWebGL = Boolean(
      (offRenderer?.backend as unknown as { isWebGLBackend?: boolean } | undefined)?.isWebGLBackend,
    );
    const depthMat = hasMesh ? createLinearDepthNodeMaterial(maxDepthM) : null;

    let curW = 0;
    let curH = 0;
    let rgbTarget: THREE.RenderTarget | null = null;
    let depthTarget: THREE.RenderTarget | null = null;
    const results: RenderedTerrainView[] = [];

    try {
      for (const v of views) {
        const w = Math.max(1, Math.round(v.width));
        const h = Math.max(1, Math.round(v.height));
        const total = w * h;

        let terrainRgb: Uint8ClampedArray;
        let depthM: Float32Array;
        let alphaMask: Float32Array;

        if (hasMesh && offRenderer && depthMat) {
          if (w !== curW || h !== curH || !rgbTarget || !depthTarget) {
            rgbTarget?.dispose();
            depthTarget?.dispose();
            offRenderer.setSize(w, h);
            rgbTarget = new THREE.RenderTarget(w, h, {
              minFilter: THREE.LinearFilter,
              magFilter: THREE.LinearFilter,
              format: THREE.RGBAFormat,
              type: THREE.UnsignedByteType,
              depthBuffer: true,
            });
            depthTarget = new THREE.RenderTarget(w, h, {
              minFilter: THREE.NearestFilter,
              magFilter: THREE.NearestFilter,
              format: THREE.RGBAFormat,
              type: THREE.UnsignedByteType,
              depthBuffer: true,
            });
            curW = w;
            curH = h;
          }

          applyOpenCvPoseToThreeCamera(cam, v.pose, v.intrinsics, 0.02, 15.0);

          // Hide any GaussianSplat nodes during mesh pass.
          const hiddenSplats: THREE.Object3D[] = [];
          tmpScene.traverse((obj) => {
            if ((obj as unknown as { isGaussianSplat?: boolean }).isGaussianSplat && obj.visible) {
              obj.visible = false;
              hiddenSplats.push(obj);
            }
          });

          tmpScene.overrideMaterial = null;
          offRenderer.setRenderTarget(rgbTarget);
          offRenderer.setClearColor(0x000000, 0);
          offRenderer.clear(true, true, false);
          offRenderer.render(tmpScene, cam);
          const rawRgbView = await offRenderer.readRenderTargetPixelsAsync(rgbTarget, 0, 0, w, h);
          const rawRgb = new Uint8Array(rawRgbView.buffer, rawRgbView.byteOffset, rawRgbView.byteLength);

          tmpScene.overrideMaterial = depthMat as unknown as THREE.Material;
          offRenderer.setRenderTarget(depthTarget);
          offRenderer.setClearColor(0x000000, 0);
          offRenderer.clear(true, true, false);
          offRenderer.render(tmpScene, cam);
          const rawDepthView = await offRenderer.readRenderTargetPixelsAsync(depthTarget, 0, 0, w, h);
          const rawDepth = new Uint8Array(rawDepthView.buffer, rawDepthView.byteOffset, rawDepthView.byteLength);
          offRenderer.setRenderTarget(null);

          for (const hs of hiddenSplats) hs.visible = true;

          terrainRgb = isWebGL ? flipWebGlRgbaRows(rawRgb, w, h) : new Uint8ClampedArray(rawRgb);
          const unpacked = unpackDepthRenderTargetPixels(
            rawDepth,
            w,
            h,
            maxDepthM,
            Number.POSITIVE_INFINITY,
            isWebGL,
          );
          alphaMask = unpacked.alphaMask;
          depthM = unpacked.depthM;
        } else {
          terrainRgb = new Uint8ClampedArray(total * 4);
          alphaMask = new Float32Array(total);
          depthM = new Float32Array(total).fill(Number.POSITIVE_INFINITY);
        }

        // Composite splat terrain pieces with depth occlusion.
        for (const sp of splatPieces) {
          const out = rasterizeGaussianSplatBuffers(sp.buffers, {
            width: w,
            height: h,
            pose: v.pose,
            intrinsics: v.intrinsics,
            objectPose: {
              xM: sp.piece.xM,
              yM: sp.piece.yM,
              zM: sp.piece.zM,
              yawRad: sp.piece.yawRad,
            },
            initialRgba: terrainRgb,
            initialDepthM: depthM,
            backgroundDepthM: Number.POSITIVE_INFINITY,
            outputSrgb: true,
          });
          terrainRgb = out.rgba;
          depthM = out.depthM;
          for (let i = 0; i < total; i++) {
            if (out.alphaMask[i] > alphaMask[i]) alphaMask[i] = out.alphaMask[i];
          }
        }

        const terrainMask = new Uint8Array(total);
        for (let i = 0; i < total; i++) {
          terrainMask[i] = alphaMask[i] > 0.35 ? 1 : 0;
        }

        results.push({
          width: w,
          height: h,
          terrainDepthM: depthM,
          terrainMask,
          terrainRgb,
        });
      }
    } finally {
      tmpScene.overrideMaterial = null;
      rgbTarget?.dispose();
      depthTarget?.dispose();
      depthMat?.dispose();
    }

    return results;
  }

  resize(width?: number, height?: number): void {
    const w = Math.max(1, width ?? this.container.clientWidth);
    const h = Math.max(1, height ?? this.container.clientHeight);
    this.renderer.setSize(w, h);
    this.orbitCamera.aspect = w / h;
    this.orbitCamera.updateProjectionMatrix();
    this.requestRender();
  }

  private tick(): void {
    this.rafId = 0;
    if (this.paused || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) {
      return;
    }

    let keepRunning = false;
    if (this.syncFocusSpinRing) {
      this.syncFocusSpinRing.rotation.z += 0.02;
      this.renderDirty = true;
      keepRunning = true;
    }

    if (!this.rendererReady) {
      this.rafId = requestAnimationFrame(this.boundTick);
      return;
    }

    this.sortBudget.sortsThisFrame = 0;
    this.sortBudget.pendingSort = false;

    if (this.viewMode === 'orbit') {
      const controlsMoved = this.controls.update();
      if (controlsMoved || this.renderDirty) {
        this.renderDirty = false;
        this.renderer.render(this.scene, this.orbitCamera);
      }
      if (controlsMoved || this.renderDirty || this.sortBudget.pendingSort) {
        keepRunning = true;
      }
    } else if (this.activePose && this.activeIntrinsics) {
      if (this.arPoseDirty || this.renderDirty || this.sortBudget.pendingSort) {
        this.arPoseDirty = false;
        this.renderDirty = false;
        this.renderer.render(this.scene, this.arCamera);
      }
      if (this.sortBudget.pendingSort || this.renderDirty) {
        keepRunning = true;
      }
    } else if (this.arPoseDirty || this.renderDirty) {
      this.arPoseDirty = false;
      this.renderDirty = false;
      this.renderer.clear();
    }

    if (keepRunning && !this.paused && this.rafId === 0) {
      this.rafId = requestAnimationFrame(this.boundTick);
    }
  }

  dispose(): void {
    this.paused = true;
    if (this.rafId !== 0) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.onVisibilityChange);
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('pagehide', this.onPageHide);
      window.removeEventListener('pageshow', this.onPageShow);
    }
    this.terrainEntries.clear();
    this.unitEntries.clear();
    clearGroup(this.terrainGroup, true);
    clearGroup(this.unitsGroup, true);
    clearGroup(this.matGroup);
    clearGroup(this.guideGroup);
    clearGroup(this.scanGuideGroup);
    clearGroup(this.syncFocusGroup);
    clearGroup(this.selectionGroup);
    this.controls.dispose();
    this.offscreenRenderer?.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

function disposeObjectMaterials(mat: THREE.Material | THREE.Material[] | undefined): void {
  if (!mat) return;
  if (Array.isArray(mat)) {
    for (const m of mat) m?.dispose();
  } else {
    mat.dispose();
  }
}

function disposeSceneChild(child: THREE.Object3D, preserveSharedCache = false): void {
  child.traverse((obj) => {
    if (isGaussianSplatNode(obj)) {
      obj.geometry?.dispose();
      disposeObjectMaterials(obj.material);
      if (obj.userData?.__ownsSplatGeometry) {
        obj.splatGeometry?.dispose();
      }
      return;
    }
    if (preserveSharedCache) return;
    const renderable = obj as unknown as {
      geometry?: THREE.BufferGeometry;
      material?: THREE.Material | THREE.Material[];
    };
    renderable.geometry?.dispose();
    disposeObjectMaterials(renderable.material);
  });
}

function clearGroup(group: THREE.Group, preserveSharedCache = false): void {
  const isEntityGroup =
    preserveSharedCache || group.name === 'units' || group.name === 'terrain';
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    disposeSceneChild(child, isEntityGroup);
  }
}
