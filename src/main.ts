import './styles.css';
import {
  BOARD_PRESETS,
  getBoardPreset,
  getBoardTrackingTags,
  normalizeSiteStateToBattlefieldOrigin,
} from './board/boardConfig';
import { buildBoardTrueScalePdf, buildScanCoasterTrueScalePdf } from './board/bannerPdf';
import { openPrintableCalibrationSheet, openPrintableScanCoaster } from './board/printableSheet';
import { buildSampleSkirmish, createDefaultArmyCatalog } from './data/defaultCatalog';
import {
  deleteTerrainPiece,
  deleteUnitAsset,
  removeBoardPiece,
  removePlacedUnit,
  renameTerrainPiece,
  updateUnitAsset,
} from './data/modelLibrary';
import { DebugRuntimeMeta, DebugSessionRecorder, ScanReconstructionDiagnostics } from './debug/debugRecorder';
import { AppPowerLifecycle } from './device/powerManager';
import {
  getEffectivePlayerId,
  mergeSiteStates,
  P2pBattleRoom,
  parseTurnConfigJson,
  PeerPresence,
  PeerRole,
  syncPlayerSideInventory,
} from './net/p2pRoom';
import { DinoV2Matcher } from './pose/dinov2Matcher';
import {
  executeLocalizationJob,
  TerrainAwareLocalizationRequest,
  TerrainAwareSweepKeyframe,
} from './pose/miniLocalizer';
import {
  computeCameraCenterFloorFocusTarget,
  computeFrameSharpnessScore as computeCuratedSharpnessScore,
  computeSweepParallaxStats,
  CuratedShotMode,
  CuratedViewpointEvaluation,
  evaluateCuratedViewpointCandidate,
  formatCuratedCapturePrompt,
  formatHoldSweepPrompt,
  shouldAcceptHoldSweepFrame,
  SyncFocusTarget,
  triangulateReticleTargetOnPlane,
} from './pose/syncSweep';
import {
  ArTabletopRenderer,
  LocalRenderStyle,
  samplePatch3dCentroids,
  ViewMode,
} from './render/arScene';
import { ModelPreviewViewer } from './render/modelViewer';
import { computeProceduralSupportPlanes, parseGlbToBoardObject } from './render/models';
import { RawGaussianSplatBuffers } from './render/splatRasterizer';
import { getSharedDepthEstimator, precomputeDepthMapsForViews } from './scan/depthEstimator';
import { precomputeNeuralMattesForViews } from './scan/neuralMatting';
import {
  getNominalCoasterScanVolume,
  getScanCoasterTags,
  OrbitScanView,
  runOrbitScanReconstruction,
  ScanCoasterVariant,
  ScanTargetKind,
  ScanVolume,
} from './scan/orbitScanner';
import { BackgroundScanQueue, ScanQueueJobSummary } from './scan/scanQueue';
import type { ScanWorkerSuccess } from './scan/scanWorker';
import {
  clearAllScanArchives,
  deleteGlbBlob,
  deleteKvEntry,
  deleteLocalPrefKey,
  deleteScanArchive,
  estimateJsonBytes,
  formatStorageBytes,
  inspectGlbKind,
  listGlbBlobSummaries,
  listGlbHashes,
  listLocalPrefEntries,
  listScanArchiveSummaries,
  listSiteStateEntries,
  loadGlbBlob,
  loadLocalSiteState,
  loadSavedTurnJson,
  loadScanArchive,
  RetainedScanArchiveSummary,
  saveGlbBlob,
  saveLocalSiteState,
  saveScanArchive,
  saveTurnJson,
  sha256Hex,
  StoredGlbKind,
  summarizeScanArchive,
} from './storage/localStore';
import {
  BoardCameraPose,
  BoardPresetId,
  buildBaseIdFromConfig,
  CameraIntrinsics,
  CustomBaseConfig,
  formatBaseSummary,
  INCH_TO_M,
  LocalizationRequest,
  LocalizationResult,
  LocalizedFrameSnapshot,
  normalizeBaseRotationDeg,
  parseBaseConfig,
  PendingScanInfo,
  PlacedUnit,
  RemoteScanRequest,
  RemoteScanResult,
  RemoteScanViewPayload,
  RetainedScanArchive,
  SiteState,
  SupportPlane,
  SweepKeyframe,
  TerrainPiece,
  UnitAssetMeta,
} from './types/game';
import { DetectedAprilTag } from './vision/apriltagDetector';
import {
  applyOptimalCameraConstraints,
  computeScaledSweepTarget,
  inspectCameraOptics,
  triggerSingleShotAutofocus,
} from './vision/cameraTuning';
import {
  getCameraCenterInBoard,
  projectBoardPoint,
} from './vision/pnpSolver';
import { PoseTrackerFilter } from './vision/poseFilter';
import {
  assessPoseLocalizationQuality,
  computeDetectedTagConfidencePct,
  isValidLocalizedSnapshot,
  LocalizationQualityResult,
  LOCKED_FRAME_CONFIDENCE_THRESHOLD,
} from './vision/poseQuality';
import { VisionWorkerClient } from './vision/visionClient';
import { SlamFeatureViz } from './vision/visualSlam';

type ActiveTool = 'none' | 'place-unit' | 'place-terrain';
type OrbitScanPhase = 'ready' | 'capturing' | 'awaiting-swap';

const APP_BUILD_ID = typeof __APP_BUILD_ID__ !== 'undefined' ? __APP_BUILD_ID__ : 'dev';

interface OrbitScanSession {
  kind: ScanTargetKind;
  usingCoaster: boolean;
  coasterVariant: ScanCoasterVariant;
  volume: ScanVolume;
  sectors: Map<number, OrbitScanView & { sharpnessScore?: number }>;
  currentSector: number;
  currentRing: 0 | 1;
  lastCaptureMs: number;
  phase: OrbitScanPhase;
  captureStartedAtMs: number;
  prevFrameLuma: Uint8Array | null;
}

interface HoldSyncSession {
  pointerId: number;
  startedAtMs: number;
  lastCapturedMs: number;
  focus: SyncFocusTarget | null;
  focusRadiusM: number;
  focusLabel: string;
  focusUnitCount: number;
  frames: SweepKeyframe[];
  centers: [number, number, number][];
  prevFrameLuma: Uint8Array | null;
  recording: boolean;
  quickTapExtending: boolean;
  /** When non-null, runs guided AprilTag-locked curated still-shot capture (3-shot locate / 4-shot board / 1-3 shot fine-tune). */
  curatedMode: CuratedShotMode | null;
  targetShots: number;
  targetUnitId?: string;
  manualSnapRequested: boolean;
  lastEval?: CuratedViewpointEvaluation;
}

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing required element #${id}`);
  return node as T;
}

function generateSiteId(): string {
  const saved = localStorage.getItem('ar-of-war:site-id');
  if (saved) return saved;
  const fresh = `site-${Math.random().toString(36).slice(2, 8)}`;
  localStorage.setItem('ar-of-war:site-id', fresh);
  return fresh;
}

function loadOrCreatePlayerProfile(fallbackSiteId: string): { playerId: string; playerName: string } {
  let playerId = localStorage.getItem('ar-of-war:player-id')?.trim();
  if (!playerId) {
    playerId = `side-${fallbackSiteId.slice(-4).toLowerCase()}`;
    localStorage.setItem('ar-of-war:player-id', playerId);
  }
  const playerName = localStorage.getItem('ar-of-war:player-name')?.trim() || 'Player 1';
  return { playerId, playerName };
}

function savePlayerProfile(playerId: string, playerName: string): void {
  localStorage.setItem('ar-of-war:player-id', playerId);
  localStorage.setItem('ar-of-war:player-name', playerName);
}

function getRoomFromHash(): string {
  const match = window.location.hash.match(/room=([a-zA-Z0-9-_]+)/);
  return match ? match[1] : 'sector-40k';
}

function randomFactionColor(): string {
  const palette = ['#3b82f6', '#ef4444', '#22c55e', '#a855f7', '#f59e0b', '#06b6d4'];
  return palette[Math.floor(Math.random() * palette.length)];
}

function downloadPdfBytes(pdfBytes: Uint8Array, filename: string): void {
  const blob = new Blob([pdfBytes.slice().buffer], { type: 'application/pdf' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

function escapeHtml(s: string): string {
  return s
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

/**
 * Computes exact viewport intrinsics corresponding to a `<video>` displayed with CSS `object-fit: cover`.
 */
function mapVideoIntrinsicsToCoverViewport(
  vidIntrinsics: CameraIntrinsics,
  viewW: number,
  viewH: number,
  fit: 'cover' | 'contain' = 'cover',
): { intrinsics: CameraIntrinsics; scale: number; offsetX: number; offsetY: number } {
  const scale =
    fit === 'contain'
      ? Math.min(viewW / vidIntrinsics.width, viewH / vidIntrinsics.height)
      : Math.max(viewW / vidIntrinsics.width, viewH / vidIntrinsics.height);
  const offsetX = (vidIntrinsics.width * scale - viewW) * 0.5;
  const offsetY = (vidIntrinsics.height * scale - viewH) * 0.5;
  return {
    intrinsics: {
      fx: vidIntrinsics.fx * scale,
      fy: vidIntrinsics.fy * scale,
      cx: vidIntrinsics.cx * scale - offsetX,
      cy: vidIntrinsics.cy * scale - offsetY,
      width: viewW,
      height: viewH,
      ...(vidIntrinsics.k1 !== undefined ? { k1: vidIntrinsics.k1 } : {}),
      ...(vidIntrinsics.k2 !== undefined ? { k2: vidIntrinsics.k2 } : {}),
    },
    scale,
    offsetX,
    offsetY,
  };
}

function computeFrameSharpnessScore(rgba: Uint8ClampedArray, width: number, height: number): number {
  if (width < 12 || height < 12) return 0;
  let energy = 0;
  let samples = 0;
  const step = 4;
  const luma = (px: number, py: number) => {
    const o = (py * width + px) * 4;
    return 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
  };
  for (let y = 4; y < height - 4; y += step) {
    for (let x = 4; x < width - 4; x += step) {
      const c = luma(x, y);
      const lap = Math.abs(4 * c - luma(x - 2, y) - luma(x + 2, y) - luma(x, y - 2) - luma(x, y + 2));
      energy += lap;
      samples++;
    }
  }
  return samples > 0 ? energy / samples : 0;
}

function roundFloatArray(arr: ArrayLike<number>, decimals = 4): number[] {
  const scale = Math.pow(10, decimals);
  const out = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    out[i] = Number.isFinite(v) ? Math.round(v * scale) / scale : 0;
  }
  return out;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out.buffer;
}

async function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T | null> {
  let timer: number | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<null>((resolve) => {
        timer = window.setTimeout(() => resolve(null), timeoutMs);
      }),
    ]);
  } catch {
    return null;
  } finally {
    if (timer !== undefined) window.clearTimeout(timer);
  }
}

async function withAbortableTimeout<T>(
  run: (signal: AbortSignal) => Promise<T>,
  timeoutMs: number,
): Promise<T | null> {
  const controller = new AbortController();
  let timer: number | undefined;
  try {
    return await Promise.race([
      run(controller.signal),
      new Promise<null>((resolve) => {
        timer = window.setTimeout(() => {
          controller.abort();
          resolve(null);
        }, timeoutMs);
      }),
    ]);
  } catch {
    return null;
  } finally {
    if (timer !== undefined) window.clearTimeout(timer);
  }
}

function formatShortTimestamp(ms: number): string {
  return new Date(ms).toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

async function decodeJpegDataUrlToRgba(dataUrl: string, width: number, height: number): Promise<Uint8ClampedArray> {
  const img = new Image();
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error('Failed to decode remote scan JPEG frame'));
    img.src = dataUrl;
  });
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('2D canvas context unavailable for remote scan decode');
  ctx.drawImage(img, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height).data;
}

function encodeRgbaToJpegDataUrl(rgba: Uint8ClampedArray, width: number, height: number): string {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d');
  if (!ctx) return '';
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  ctx.putImageData(imgData, 0, 0);
  return c.toDataURL('image/jpeg', 0.88);
}

class ArOfWarApp {
  private readonly siteId = generateSiteId();
  private readonly videoEl = el<HTMLVideoElement>('camera-video');
  private readonly locFrameImgEl = el<HTMLImageElement>('localized-frame-img');
  private readonly threeRoot = el<HTMLDivElement>('three-root');
  private readonly tagCanvas = el<HTMLCanvasElement>('tag-overlay');
  private readonly tagCtx = this.tagCanvas.getContext('2d');
  private readonly statusBanner = el<HTMLDivElement>('status-banner');
  private readonly activityLog = el<HTMLPreElement>('activity-log');

  private readonly trackerFilter = new PoseTrackerFilter();
  private readonly visionClient = new VisionWorkerClient();
  private readonly dinoMatcher = new DinoV2Matcher();
  private readonly remoteStates = new Map<string, SiteState>();
  private readonly knownGlbHashes = new Set<string>();
  private readonly baselineFrames: SweepKeyframe[] = [];

  private localState: SiteState;
  private renderer: ArTabletopRenderer;
  private readonly modelViewer = new ModelPreviewViewer(el<HTMLDivElement>('viewer-canvas-wrap'));
  private readonly debugRecorder = new DebugSessionRecorder();
  private readonly scanQueue: BackgroundScanQueue;
  private readonly powerLifecycle: AppPowerLifecycle;
  private p2p: P2pBattleRoom;

  private viewerTarget: { kind: 'unit'; id: string } | { kind: 'terrain'; id: string } | null = null;
  private selectedPieces: Array<{ kind: 'unit' | 'terrain'; id: string; siteId: string; label: string; assetId?: string }> = [];
  private activePlaceAssetId: string | null = null;
  private pointerDownPt: { x: number; y: number } | null = null;
  private readonly failedScanNotices: Array<{
    jobId: string;
    name: string;
    kind: ScanTargetKind;
    message: string;
    timestampMs: number;
    archiveId?: string;
  }> = [];
  private readonly scanJobKindById = new Map<string, ScanTargetKind>();
  private readonly preparingScanJobs = new Map<string, ScanQueueJobSummary & { stage?: string }>();
  private readonly knownGlbKinds = new Map<string, StoredGlbKind>();
  private readonly knownScanArchiveIds = new Set<string>();
  private readonly retainedArchiveFallback = new Map<string, RetainedScanArchive>();
  private readonly scanJobArchiveIdById = new Map<string, string>();
  private readonly scanJobUpgradeTargetById = new Map<string, { kind: 'unit' | 'terrain'; id: string }>();
  private newBaseShape: CustomBaseConfig['shape'] = 'none';
  private viewerBaseShape: CustomBaseConfig['shape'] = 'none';
  private indexingAsset = false;
  private readonly autoIndexQueue: string[] = [];
  private autoIndexPumping = false;
  private cameraWasActiveBeforeHide = false;
  private resumeArAfterViewer = false;
  private resumeArAfterDrawer = false;
  private scanSequenceNum = 1;
  private updateBannerShown = false;

  private viewMode: ViewMode = 'orbit';
  private peerRole: PeerRole = 'player';
  private activeTool: ActiveTool = 'none';
  private verticalFovDeg = 60;
  private lensK1 = 0;
  private lensK2 = 0;
  private gyroActive = false;
  private lastSlamBundleAdjusted = false;
  private lastSlamKeyframes = 0;
  private cameraExposureBiasPct = -15;
  private showTagOverlay = true;
  private cameraStream: MediaStream | null = null;
  private cameraStartedAtMs = 0;
  private detectTimer = 0;
  private toastTimer = 0;
  private latestRawPose: BoardCameraPose | null = null;
  private latestInstantPose: BoardCameraPose | null = null;
  private latestDetIntrinsics: CameraIntrinsics | null = null;
  private processingFrame = false;
  private sweeping = false;
  private baselineCapturing = false;
  private scanSession: OrbitScanSession | null = null;
  private holdSyncSession: HoldSyncSession | null = null;

  private arDisplayMode: 'locked' | 'live' = 'locked';
  private activeArViewSource = 'local';
  private awaitingFreshLocalFrame = true;
  private localWellLocalizedFrame: LocalizedFrameSnapshot | null = null;
  private readonly remoteLocalizedFrames = new Map<string, LocalizedFrameSnapshot>();
  private seekStartedAtMs = 0;
  private seekValidStreak = 0;
  private latestLocQuality: LocalizationQualityResult | null = null;
  private hasLocalBoardEdits = false;
  private lastLocFrameBroadcastMs = 0;
  private lastValidLivePose: { pose: BoardCameraPose; intrinsics: CameraIntrinsics; atMs: number } | null = null;

  // Offscreen canvas for AprilTag detection + sweep keyframe capture.
  private readonly detCanvas = document.createElement('canvas');
  private readonly detCtx = this.detCanvas.getContext('2d', { willReadFrequently: true });
  private readonly sweepCanvas = document.createElement('canvas');
  private readonly sweepCtx = this.sweepCanvas.getContext('2d');

  constructor() {
    const initialColor = randomFactionColor();
    const initialPreset: BoardPresetId = 'banner-24x48';
    const defaultAssets = createDefaultArmyCatalog(initialColor);
    const profile = loadOrCreatePlayerProfile(this.siteId);

    this.localState = {
      siteId: this.siteId,
      siteName: `Table-${this.siteId.slice(-4).toUpperCase()}`,
      playerId: profile.playerId,
      playerName: profile.playerName,
      colorHex: initialColor,
      boardPresetId: initialPreset,
      coordOrigin: 'center',
      terrain: [],
      units: [],
      assets: defaultAssets,
      updatedAt: Date.now(),
    };

    this.renderer = new ArTabletopRenderer(
      this.threeRoot,
      getBoardPreset(initialPreset),
      this.siteId,
    );
    this.visionClient.setBoardPreset(getBoardPreset(initialPreset));

    this.p2p = new P2pBattleRoom({
      onPeersChanged: (peers) => {
        this.renderPeerList(peers);
        this.renderModelLibrary();
        this.renderUnitList();
      },
      onRemoteSiteState: (state, peerId) => void this.handleRemoteSiteState(state, peerId),
      onRemoteLocalizedFrame: (frame) => this.handleRemoteLocalizedFrame(frame),
      onGlbReceived: (hash, buf, peerId) => void this.handleGlbReceived(hash, buf, peerId),
      onGlbRequested: (hash) => loadGlbBlob(hash),
      onComputeRequest: (req, peerId) => this.handleIncomingComputeJob(req, peerId),
      onScanComputeRequest: (req, peerId) => this.handleIncomingScanComputeJob(req, peerId),
      onStatusLog: (msg) => this.log(msg),
    });

    // Dedicated background Web Worker scan queue: keeps camera & UI instant while building 3D models.
    this.scanQueue = new BackgroundScanQueue({
      onQueueChanged: (pending, activeName) => this.handleScanQueueChanged(pending, activeName),
      onJobDone: (result) => this.handleBackgroundScanDone(result),
      onFallback: (_jobId, name, reason) => {
        this.log(`[Worker Fallback] "${name}": ${reason} — finishing directly on main thread.`);
        this.toast(`Finishing "${name}" on main thread...`, 4000);
        this.renderModelLibrary();
      },
      onJobError: (jobId, name, message, diagnostics) => {
        this.handleScanFailureNotice(jobId, name, 'mini', message, diagnostics);
      },
    });

    // Keep screen awake while foregrounded, and immediately disable camera hardware when backgrounded.
    this.powerLifecycle = new AppPowerLifecycle({
      onWakeLockChanged: (active) => {
        const badge = el<HTMLSpanElement>('badge-wake');
        badge.classList.toggle('hidden', !active);
        badge.className = active ? 'pill pill-ok' : 'pill pill-muted hidden';
        badge.textContent = 'Awake';
      },
      onHidden: () => {
        this.renderer.setPaused(true);
        this.modelViewer.setPaused(true);
        if (this.cameraStream) {
          this.cameraWasActiveBeforeHide = true;
          this.stopCamera();
          this.videoEl.classList.remove('active');
          this.clearTagOverlay();
          this.setTagBadge('Camera Off', 'pill-muted');
          this.log('App backgrounded — rendering & camera paused.');
        }
      },
      onVisible: () => {
        this.renderer.setPaused(false);
        this.modelViewer.setPaused(false);
        if (this.cameraWasActiveBeforeHide && this.viewMode === 'ar' && !this.viewerTarget && !this.resumeArAfterDrawer) {
          this.cameraWasActiveBeforeHide = false;
          void this.resumeCameraAfterForeground();
        }
        void this.checkForNewerDeploy();
      },
    });
    this.powerLifecycle.start();

    el<HTMLElement>('app-build-info').textContent = `Loaded build: ${APP_BUILD_ID}`;
    this.populateControls();
    this.bindEvents();
    void this.hydrateFromIndexedDb();
    void this.checkForNewerDeploy();
  }

  private async hydrateFromIndexedDb(): Promise<void> {
    const roomCode = getRoomFromHash();
    el<HTMLInputElement>('input-room-code').value = roomCode;
    el<HTMLInputElement>('input-turn-json').value = loadSavedTurnJson();

    const hashes = await listGlbHashes();
    for (const h of hashes) {
      const buf = await loadGlbBlob(h);
      if (buf) {
        try {
          this.knownGlbKinds.set(h, inspectGlbKind(buf));
          await this.renderer.registerGlbBlob(h, buf, undefined, { deferSync: true });
          this.knownGlbHashes.add(h);
        } catch (err) {
          this.log(`Ignoring unreadable local GLB ${h}: ${err instanceof Error ? err.message : String(err)}`);
        }
      }
    }

    const archiveSummaries = await listScanArchiveSummaries();
    this.knownScanArchiveIds.clear();
    for (const summary of archiveSummaries) {
      this.knownScanArchiveIds.add(summary.archiveId);
    }

    const saved = await loadLocalSiteState(roomCode);
    if (saved) {
      const profile = loadOrCreatePlayerProfile(this.siteId);
      this.localState = normalizeSiteStateToBattlefieldOrigin({
        ...saved,
        siteId: this.siteId,
        playerId: saved.playerId || profile.playerId,
        playerName: saved.playerName || profile.playerName,
      });
      savePlayerProfile(this.localState.playerId || profile.playerId, this.localState.playerName || profile.playerName);
      this.hasLocalBoardEdits = true;
      const restoredPreset = getBoardPreset(this.localState.boardPresetId);
      this.renderer.setBoardPreset(restoredPreset);
      this.visionClient.setBoardPreset(restoredPreset);
      this.log(`Restored local site "${this.localState.siteName}" (${this.localState.units.length} units, ${this.localState.terrain.length} terrain).`);
    } else {
      // Seed an immediate sample skirmish on first visit so the 3D board is rich right away.
      this.loadSampleSkirmish(false);
      this.hasLocalBoardEdits = false;
    }

    this.syncUiFromState();
    this.refreshMergedScene();

    // Update WebGPU capability badge.
    const gpuBadge = el<HTMLSpanElement>('badge-gpu');
    if (this.renderer.isWebGpuSupported) {
      gpuBadge.textContent = 'WebGPU';
      gpuBadge.className = 'pill pill-ok';
    } else {
      gpuBadge.textContent = 'WebGL2';
      gpuBadge.className = 'pill pill-warn';
    }

    // Auto-join if user opened an invite link with #room=...
    if (window.location.hash.includes('room=')) {
      void this.joinCurrentRoom();
    }

    // Automatically index any unindexed custom or placed units for DINOv2 orientation matching.
    this.scheduleAutoIndexMissingUnits();
    void this.renderStorageBrowser();
  }

  private populateControls(): void {
    const presetSel = el<HTMLSelectElement>('select-board-preset');
    presetSel.innerHTML = '';
    for (const preset of Object.values(BOARD_PRESETS)) {
      const opt = document.createElement('option');
      opt.value = preset.id;
      opt.textContent = preset.name;
      presetSel.appendChild(opt);
    }

    this.setNewBaseShape('none');

    try {
      const savedBias = window.localStorage.getItem('arw-camera-exposure-bias');
      if (savedBias !== null && Number.isFinite(Number(savedBias))) {
        this.cameraExposureBiasPct = Math.max(-50, Math.min(50, Number(savedBias)));
      }
    } catch {
      // Ignore storage access errors in private contexts.
    }
    el<HTMLInputElement>('input-exposure-bias').value = String(this.cameraExposureBiasPct);
    el<HTMLElement>('exposure-bias-value').textContent =
      `${this.cameraExposureBiasPct > 0 ? '+' : ''}${this.cameraExposureBiasPct}%`;
    this.syncCameraOpticsUi();
  }

  private getFovStorageKey(vw: number, vh: number): string {
    return vh > vw ? 'arw-fov-portrait' : 'arw-fov-landscape';
  }

  private getDistortionStorageKey(vw: number, vh: number): string {
    return vh > vw ? 'arw-dist-portrait' : 'arw-dist-landscape';
  }

  private syncLensStatusUi(): void {
    const statusEl = document.getElementById('lens-distortion-status');
    if (!statusEl) return;
    const gyroLabel = this.gyroActive ? 'Continuous Prior' : 'Off';
    const baLabel = this.lastSlamBundleAdjusted ? ` · BA ${this.lastSlamKeyframes}KF` : '';
    statusEl.textContent = `Radial distortion: k1=${this.lensK1.toFixed(3)}, k2=${this.lensK2.toFixed(3)} · Gyro: ${gyroLabel}${baLabel}`;
  }

  private restoreOrientationFov(vw: number, vh: number): void {
    if (vw <= 0 || vh <= 0) return;
    const isPortrait = vh > vw;
    let fov = isPortrait ? 68 : 60;
    let k1 = 0;
    let k2 = 0;
    try {
      const saved = window.localStorage.getItem(this.getFovStorageKey(vw, vh));
      if (saved !== null) {
        const n = Number(saved);
        if (Number.isFinite(n) && n >= 35 && n <= 95) fov = Math.round(n);
      }
      const savedDist = window.localStorage.getItem(this.getDistortionStorageKey(vw, vh));
      if (savedDist) {
        const parsed = JSON.parse(savedDist) as { k1?: number; k2?: number };
        if (typeof parsed.k1 === 'number' && Number.isFinite(parsed.k1)) k1 = parsed.k1;
        if (typeof parsed.k2 === 'number' && Number.isFinite(parsed.k2)) k2 = parsed.k2;
      }
    } catch {
      // Ignore private browsing storage errors.
    }
    this.verticalFovDeg = fov;
    this.lensK1 = k1;
    this.lensK2 = k2;
    el<HTMLInputElement>('input-fov').value = String(fov);
    el<HTMLElement>('fov-value').textContent = String(fov);
    this.syncLensStatusUi();
  }

  private applyCalibratedFov(fovDeg: number, vw: number, vh: number, k1?: number, k2?: number): void {
    if (!Number.isFinite(fovDeg)) return;
    const clamped = Math.max(35, Math.min(95, Math.round(fovDeg)));
    this.verticalFovDeg = clamped;
    if (typeof k1 === 'number' && Number.isFinite(k1)) {
      this.lensK1 = Math.max(-0.5, Math.min(0.5, k1));
    }
    if (typeof k2 === 'number' && Number.isFinite(k2)) {
      this.lensK2 = Math.max(-0.5, Math.min(0.5, k2));
    }
    el<HTMLInputElement>('input-fov').value = String(clamped);
    el<HTMLElement>('fov-value').textContent = String(clamped);
    if (vw > 0 && vh > 0) {
      try {
        window.localStorage.setItem(this.getFovStorageKey(vw, vh), String(clamped));
        window.localStorage.setItem(
          this.getDistortionStorageKey(vw, vh),
          JSON.stringify({ k1: this.lensK1, k2: this.lensK2 }),
        );
      } catch {
        // Ignore storage write errors.
      }
    }
    this.syncLensStatusUi();
  }

  private setNewBaseShape(shape: CustomBaseConfig['shape']): void {
    this.newBaseShape = shape;
    document.querySelectorAll<HTMLButtonElement>('#new-base-shape-group .seg-btn').forEach((btn) => {
      btn.classList.toggle('seg-active', btn.dataset.shape === shape);
    });
    el<HTMLElement>('new-base-none-hint').classList.toggle('hidden', shape !== 'none');
    el<HTMLElement>('new-base-circle-fields').classList.toggle('hidden', shape !== 'round');
    el<HTMLElement>('new-base-ellipse-fields').classList.toggle('hidden', shape !== 'oval');
  }

  private readNewBaseConfig(): { baseId: string; baseRotationDeg: number } {
    const diamMm = Number(el<HTMLInputElement>('input-new-base-diam').value);
    const baseId = buildBaseIdFromConfig({
      shape: this.newBaseShape,
      radiusMm: diamMm / 2,
      ellipseLengthMm: Number(el<HTMLInputElement>('input-new-base-length').value),
      ellipseWidthMm: Number(el<HTMLInputElement>('input-new-base-width').value),
    });
    return { baseId, baseRotationDeg: 0 };
  }

  private setViewerBaseShape(shape: CustomBaseConfig['shape']): void {
    this.viewerBaseShape = shape;
    document.querySelectorAll<HTMLButtonElement>('#viewer-base-shape-group .seg-btn').forEach((btn) => {
      btn.classList.toggle('seg-active', btn.dataset.shape === shape);
    });
    el<HTMLElement>('viewer-base-circle-fields').classList.toggle('hidden', shape !== 'round');
    el<HTMLElement>('viewer-base-ellipse-fields').classList.toggle('hidden', shape !== 'oval');
    el<HTMLElement>('viewer-base-rot-fields').classList.toggle('hidden', shape === 'none');
  }

  private readViewerBaseConfig(): { baseId: string; baseRotationDeg: number } {
    const diamMm = Number(el<HTMLInputElement>('input-viewer-base-diam').value);
    const baseId = buildBaseIdFromConfig({
      shape: this.viewerBaseShape,
      radiusMm: diamMm / 2,
      ellipseLengthMm: Number(el<HTMLInputElement>('input-viewer-base-length').value),
      ellipseWidthMm: Number(el<HTMLInputElement>('input-viewer-base-width').value),
    });
    const rotDeg =
      this.viewerBaseShape === 'none'
        ? 0
        : normalizeBaseRotationDeg(Number(el<HTMLInputElement>('input-viewer-base-rot-num').value));
    return { baseId, baseRotationDeg: rotDeg };
  }

  private syncDrawerCameraPause(drawerOpen: boolean): void {
    // On narrow mobile screens the drawer covers the viewport, so turn off the camera while browsing menus!
    if (window.innerWidth > 768) return;
    if (drawerOpen) {
      if (this.cameraStream && this.viewMode === 'ar' && !this.scanSession) {
        this.resumeArAfterDrawer = true;
        this.stopCamera();
        this.videoEl.classList.remove('active');
        this.clearTagOverlay();
        this.setTagBadge('Camera Paused', 'pill-muted');
      }
    } else if (this.resumeArAfterDrawer && this.viewMode === 'ar' && !this.viewerTarget && !this.scanSession) {
      this.resumeArAfterDrawer = false;
      void this.resumeCameraAfterForeground();
    }
  }

  private bindEvents(): void {
    // Drawer tabs & toggle.
    const drawer = el<HTMLElement>('drawer');
    el<HTMLButtonElement>('btn-toggle-drawer').addEventListener('click', () => {
      const isOpen = drawer.classList.toggle('drawer-open');
      this.syncDrawerCameraPause(isOpen);
    });
    el<HTMLButtonElement>('btn-close-drawer').addEventListener('click', () => {
      drawer.classList.remove('drawer-open');
      this.syncDrawerCameraPause(false);
    });

    document.querySelectorAll<HTMLButtonElement>('.tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        document.querySelectorAll('.tab').forEach((b) => b.classList.remove('tab-active'));
        document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
        btn.classList.add('tab-active');
        document.getElementById(`tab-${target}`)?.classList.add('active');
        if (target === 'compute') {
          void this.renderStorageBrowser();
        }
      });
    });

    // View mode switching (3D Virtual Table vs Live Phone AR) & Debug recording/export.
    el<HTMLButtonElement>('btn-toggle-debug').addEventListener('click', () => this.toggleDebugMode());
    el<HTMLButtonElement>('btn-export-debug').addEventListener('click', () => this.downloadDebugBundle());
    el<HTMLButtonElement>('btn-drawer-debug').addEventListener('click', () => this.toggleDebugMode());
    el<HTMLButtonElement>('btn-drawer-export-debug').addEventListener('click', () => this.downloadDebugBundle());
    el<HTMLButtonElement>('btn-drawer-clear-debug').addEventListener('click', () => {
      this.debugRecorder.clear();
      this.syncDebugUi();
      this.toast('Cleared recorded debug scans and logs.');
    });
    el<HTMLButtonElement>('btn-toggle-view-mode').addEventListener('click', () => {
      if (this.viewMode === 'ar') {
        void this.setViewMode('orbit');
      } else {
        this.activeArViewSource = 'local';
        this.awaitingFreshLocalFrame = true;
        void this.setViewMode('ar');
      }
    });
    el<HTMLButtonElement>('btn-ar-locked').addEventListener('click', () => {
      if (
        this.arDisplayMode === 'locked' &&
        this.activeArViewSource === 'local' &&
        !this.awaitingFreshLocalFrame &&
        this.localWellLocalizedFrame
      ) {
        this.beginSeekLockedFrame();
        return;
      }
      if (this.arDisplayMode === 'live' && this.activeArViewSource === 'local') {
        if (this.latestLocQuality?.valid && this.latestInstantPose) {
          this.snapCurrentValidLockedFrame();
        } else {
          this.beginSeekLockedFrame();
        }
        return;
      }
      this.arDisplayMode = 'locked';
      this.activeArViewSource = 'local';
      if (!this.localWellLocalizedFrame) {
        this.beginSeekLockedFrame();
        return;
      }
      this.updateArViewportDisplay();
    });
    el<HTMLButtonElement>('btn-ar-live').addEventListener('click', () => {
      this.arDisplayMode = 'live';
      this.activeArViewSource = 'local';
      void this.ensureLocalCameraForAr();
      this.updateArViewportDisplay();
    });
    el<HTMLButtonElement>('btn-ar-recapture').addEventListener('click', () => {
      this.beginSeekLockedFrame();
    });
    el<HTMLButtonElement>('btn-ar-lock-action').addEventListener('click', () => {
      if (this.activeArViewSource !== 'local') {
        this.activeArViewSource = 'local';
        void this.ensureLocalCameraForAr();
        this.updateArViewportDisplay();
        return;
      }
      if (this.arDisplayMode === 'locked' && !this.awaitingFreshLocalFrame && this.localWellLocalizedFrame) {
        this.beginSeekLockedFrame();
      } else {
        this.snapCurrentValidLockedFrame();
      }
    });
    el<HTMLElement>('badge-build-queue').addEventListener('click', () => this.openModelsTab());
    el<HTMLButtonElement>('badge-update-app').addEventListener('click', () => this.reloadLatestBuild());

    // P2P room controls.
    el<HTMLButtonElement>('btn-join-room').addEventListener('click', () => void this.joinCurrentRoom());
    el<HTMLButtonElement>('btn-leave-room').addEventListener('click', () => void this.leaveRoom());
    el<HTMLButtonElement>('btn-copy-link').addEventListener('click', () => void this.copyInviteLink());

    el<HTMLInputElement>('input-player-name').addEventListener('change', (ev) => {
      const nextName = (ev.target as HTMLInputElement).value.trim() || this.localState.playerName || 'Player 1';
      this.localState.playerName = nextName;
      const pid = getEffectivePlayerId(this.localState);
      savePlayerProfile(pid, nextName);
      this.hasLocalBoardEdits = true;
      void this.p2p.updateLocalPresence({ playerId: pid, playerName: nextName });
      void this.commitLocalState();
      this.renderPeerList(this.p2p.getPeers());
    });

    el<HTMLInputElement>('input-player-id').addEventListener('change', (ev) => {
      const cleanId = (ev.target as HTMLInputElement).value
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9-_]/g, '-')
        .slice(0, 32);
      if (!cleanId) {
        el<HTMLInputElement>('input-player-id').value = getEffectivePlayerId(this.localState);
        return;
      }
      this.localState.playerId = cleanId;
      savePlayerProfile(cleanId, this.localState.playerName || 'Player 1');
      this.hasLocalBoardEdits = true;
      this.adoptMatchingRemoteSiblingStates(cleanId);
      void this.p2p.updateLocalPresence({ playerId: cleanId, playerName: this.localState.playerName });
      void this.commitLocalState();
      this.syncUiFromState();
      this.renderPeerList(this.p2p.getPeers());
    });

    el<HTMLButtonElement>('btn-split-player-side').addEventListener('click', () => {
      const freshSide = `side-${Math.random().toString(36).slice(2, 7)}`;
      const freshName = `Player ${freshSide.slice(-3).toUpperCase()}`;
      this.localState.playerId = freshSide;
      this.localState.playerName = freshName;
      savePlayerProfile(freshSide, freshName);
      this.hasLocalBoardEdits = true;
      void this.p2p.updateLocalPresence({ playerId: freshSide, playerName: freshName });
      void this.commitLocalState();
      this.syncUiFromState();
      this.renderPeerList(this.p2p.getPeers());
      this.toast(`Created independent player side "${freshName}" (${freshSide}).`);
    });

    el<HTMLInputElement>('input-site-name').addEventListener('change', (ev) => {
      this.localState.siteName = (ev.target as HTMLInputElement).value.trim() || this.localState.siteName;
      void this.p2p.updateLocalPresence({ siteName: this.localState.siteName });
      void this.commitLocalState();
    });

    el<HTMLInputElement>('input-site-color').addEventListener('change', (ev) => {
      const color = (ev.target as HTMLInputElement).value;
      const now = Date.now();
      this.localState.colorHex = color;
      this.localState.units = this.localState.units.map((u) => ({ ...u, colorHex: color, updatedAt: now }));
      this.localState.assets = this.localState.assets.map((a) =>
        a.faction === 'Astartes' ? { ...a, colorHex: color, updatedAt: now } : a,
      );
      this.hasLocalBoardEdits = true;
      void this.p2p.updateLocalPresence({ colorHex: color });
      void this.commitLocalState();
    });

    el<HTMLSelectElement>('select-peer-role').addEventListener('change', (ev) => {
      this.peerRole = (ev.target as HTMLSelectElement).value as PeerRole;
      void this.p2p.updateLocalPresence({ role: this.peerRole });
      if (this.peerRole === 'compute-peer') {
        if (this.viewMode === 'ar') {
          void this.setViewMode('orbit');
        }
        this.toast('Desktop Compute Peer active — ready to process sweeps from phones in this room!');
        this.log('Switched to Desktop Compute Peer role.');
      }
    });

    el<HTMLButtonElement>('btn-save-turn').addEventListener('click', () => {
      const raw = el<HTMLTextAreaElement>('input-turn-json').value;
      try {
        parseTurnConfigJson(raw);
        saveTurnJson(raw);
        this.toast('Saved TURN config. Rejoin room to apply.');
      } catch (err) {
        this.toast(`Invalid TURN JSON: ${err instanceof Error ? err.message : String(err)}`);
      }
    });

    // Board preset & printable calibration sheet.
    el<HTMLSelectElement>('select-board-preset').addEventListener('change', (ev) => {
      const presetId = (ev.target as HTMLSelectElement).value as BoardPresetId;
      this.localState.boardPresetId = presetId;
      const preset = getBoardPreset(presetId);
      this.renderer.setBoardPreset(preset);
      this.visionClient.setBoardPreset(preset);
      this.trackerFilter.reset();
      el<HTMLParagraphElement>('board-preset-desc').textContent = preset.description;
      void this.commitLocalState();
      this.toast(`Switched board layout to ${preset.name}`);
    });

    el<HTMLButtonElement>('btn-print-sheet').addEventListener('click', () => {
      openPrintableCalibrationSheet(getBoardPreset(this.localState.boardPresetId));
    });
    el<HTMLButtonElement>('btn-download-banner-pdf').addEventListener('click', () => {
      const preset = getBoardPreset(this.localState.boardPresetId);
      downloadPdfBytes(buildBoardTrueScalePdf(preset), `ar-of-war-${preset.id}-true-scale.pdf`);
      const wIn = Number((preset.matWidthM / INCH_TO_M).toFixed(2));
      const dIn = Number((preset.matDepthM / INCH_TO_M).toFixed(2));
      this.toast(`Downloaded 100% scale PDF (${wIn}" × ${dIn}").`);
    });

    // AR camera & occlusion settings.
    el<HTMLSelectElement>('select-local-style').addEventListener('change', (ev) => {
      this.renderer.setLocalRenderStyle((ev.target as HTMLSelectElement).value as LocalRenderStyle);
    });
    el<HTMLInputElement>('input-fov').addEventListener('input', (ev) => {
      this.verticalFovDeg = Number((ev.target as HTMLInputElement).value);
      el<HTMLElement>('fov-value').textContent = String(this.verticalFovDeg);
    });
    el<HTMLInputElement>('chk-tag-overlay').addEventListener('change', (ev) => {
      this.showTagOverlay = (ev.target as HTMLInputElement).checked;
      if (!this.showTagOverlay) this.clearTagOverlay();
    });
    el<HTMLInputElement>('input-exposure-bias').addEventListener('input', (ev) => {
      this.cameraExposureBiasPct = Number((ev.target as HTMLInputElement).value);
      el<HTMLElement>('exposure-bias-value').textContent =
        `${this.cameraExposureBiasPct > 0 ? '+' : ''}${this.cameraExposureBiasPct}%`;
      try {
        window.localStorage.setItem('arw-camera-exposure-bias', String(this.cameraExposureBiasPct));
      } catch {
        // Ignore storage errors.
      }
      const track = this.cameraStream?.getVideoTracks()[0];
      void applyOptimalCameraConstraints(track, this.cameraExposureBiasPct).then(() => {
        this.syncCameraOpticsUi();
      });
    });
    el<HTMLButtonElement>('btn-camera-refocus').addEventListener('click', async () => {
      const track = this.cameraStream?.getVideoTracks()[0];
      const res = await triggerSingleShotAutofocus(track);
      this.syncCameraOpticsUi();
      this.toast(res.message);
    });
    el<HTMLButtonElement>('btn-enable-gyro').addEventListener('click', async () => {
      const ok = await this.trackerFilter.enableGyro();
      this.gyroActive = ok;
      this.syncLensStatusUi();
      if (ok) {
        el<HTMLButtonElement>('btn-enable-gyro').textContent = 'Gyro Active';
      }
      this.toast(ok ? 'Continuous gyroscope attitude prior enabled.' : 'Gyroscope permission unavailable on this device.');
    });
    el<HTMLButtonElement>('btn-reset-slam').addEventListener('click', () => {
      this.visionClient.reset();
      this.trackerFilter.reset();
      this.clearTagOverlay();
      this.toast('SLAM map cleared — point briefly at anchor Tag to re-lock.');
    });

    const updateRings = () => {
      this.renderer.setRings(
        el<HTMLInputElement>('chk-engagement-rings').checked,
        el<HTMLInputElement>('chk-coherency-rings').checked,
      );
    };
    el<HTMLInputElement>('chk-engagement-rings').addEventListener('change', updateRings);
    el<HTMLInputElement>('chk-coherency-rings').addEventListener('change', updateRings);

    // Army & Terrain tools.
    el<HTMLButtonElement>('btn-load-sample').addEventListener('click', () => this.loadSampleSkirmish(true));
    el<HTMLButtonElement>('btn-clear-local').addEventListener('click', () => {
      const now = Date.now();
      if (!this.localState.tombstones) this.localState.tombstones = {};
      for (const u of this.localState.units) this.localState.tombstones[u.id] = now;
      for (const t of this.localState.terrain) this.localState.tombstones[t.id] = now;
      this.localState.units = [];
      this.localState.terrain = [];
      this.hasLocalBoardEdits = true;
      this.clearSelectedPieces();
      void this.commitLocalState();
      this.syncUiFromState();
      this.toast('Cleared board units and terrain.');
    });

    el<HTMLInputElement>('input-import-mini-glb').addEventListener('change', (ev) => {
      const file = (ev.target as HTMLInputElement).files?.[0];
      if (file) void this.importMiniGlb(file);
      (ev.target as HTMLInputElement).value = '';
    });

    el<HTMLInputElement>('input-import-terrain-glb').addEventListener('change', (ev) => {
      const file = (ev.target as HTMLInputElement).files?.[0];
      if (file) void this.importTerrainGlb(file);
      (ev.target as HTMLInputElement).value = '';
    });

    el<HTMLButtonElement>('btn-scan-mini').addEventListener('click', () => void this.openOrbitScanner('mini'));
    el<HTMLButtonElement>('btn-scan-terrain').addEventListener('click', () => void this.openOrbitScanner('terrain'));
    el<HTMLButtonElement>('btn-print-mini-coaster').addEventListener('click', () => openPrintableScanCoaster('mini'));
    el<HTMLButtonElement>('btn-print-terrain-coaster').addEventListener('click', () => openPrintableScanCoaster('terrain'));
    el<HTMLButtonElement>('btn-print-full-coaster').addEventListener('click', () => openPrintableScanCoaster('full-sheet'));
    el<HTMLButtonElement>('btn-download-full-coaster-pdf').addEventListener('click', () => {
      downloadPdfBytes(buildScanCoasterTrueScalePdf('full-sheet'), 'ar-of-war-scan-coaster-full-sheet.pdf');
      this.toast('Downloaded 100% scale Full-Sheet Scan Coaster PDF (11" × 8.5").');
    });

    // Live AR 360-degree Orbit Scanner HUD controls (aim first -> tap Start Scan -> auto-build on 12/12).
    el<HTMLButtonElement>('btn-scan-start').addEventListener('click', () => this.startOrbitScanCapture());
    el<HTMLButtonElement>('btn-scan-next').addEventListener('click', () => this.startNextQueuedScan());
    el<HTMLButtonElement>('btn-scan-reconstruct').addEventListener('click', () => this.enqueueCurrentOrbitScan());
    el<HTMLButtonElement>('btn-scan-print-coaster').addEventListener('click', () => {
      openPrintableScanCoaster(this.scanSession?.coasterVariant ?? this.scanSession?.kind ?? 'mini');
    });
    el<HTMLButtonElement>('btn-scan-print-full-coaster').addEventListener('click', () => {
      openPrintableScanCoaster('full-sheet');
    });
    el<HTMLButtonElement>('btn-scan-cancel').addEventListener('click', () => void this.closeOrbitScanner());

    // New-model optional base configuration (None / Circle diameter mm / Ellipse L x W mm).
    document.querySelectorAll<HTMLButtonElement>('#new-base-shape-group .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const shape = (btn.dataset.shape ?? 'none') as CustomBaseConfig['shape'];
        this.setNewBaseShape(shape);
      });
    });

    // Interactive 3D Model Viewer / Editor modal controls.
    el<HTMLButtonElement>('btn-viewer-close').addEventListener('click', () => this.closeModelViewer());
    el<HTMLButtonElement>('btn-viewer-upgrade-scan').addEventListener('click', () => {
      const target = this.viewerTarget;
      if (!target) return;
      this.closeModelViewer();
      void this.upgradeModelFromRetainedScan(target.kind, target.id);
    });
    el<HTMLDivElement>('model-viewer-modal').addEventListener('click', (ev) => {
      if (ev.target === el<HTMLDivElement>('model-viewer-modal')) this.closeModelViewer();
    });
    document.querySelectorAll<HTMLButtonElement>('#viewer-base-shape-group .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const shape = (btn.dataset.shape ?? 'none') as CustomBaseConfig['shape'];
        this.setViewerBaseShape(shape);
        this.previewViewerBaseEdits();
      });
    });
    el<HTMLInputElement>('input-viewer-base-diam').addEventListener('input', () => {
      this.previewViewerBaseEdits();
    });
    el<HTMLInputElement>('input-viewer-base-length').addEventListener('input', () => this.previewViewerBaseEdits());
    el<HTMLInputElement>('input-viewer-base-width').addEventListener('input', () => this.previewViewerBaseEdits());
    el<HTMLInputElement>('input-viewer-base-rot-range').addEventListener('input', (ev) => {
      const deg = normalizeBaseRotationDeg(Number((ev.target as HTMLInputElement).value));
      el<HTMLInputElement>('input-viewer-base-rot-num').value = String(Math.round(deg));
      this.modelViewer.pauseAutoRotate();
      this.previewViewerBaseEdits();
    });
    el<HTMLInputElement>('input-viewer-base-rot-num').addEventListener('input', (ev) => {
      const deg = normalizeBaseRotationDeg(Number((ev.target as HTMLInputElement).value));
      el<HTMLInputElement>('input-viewer-base-rot-range').value = String(Math.round(deg));
      this.modelViewer.pauseAutoRotate();
      this.previewViewerBaseEdits();
    });
    el<HTMLButtonElement>('btn-viewer-rot-90').addEventListener('click', () => {
      const cur = Number(el<HTMLInputElement>('input-viewer-base-rot-num').value) || 0;
      const next = normalizeBaseRotationDeg(cur + 90);
      el<HTMLInputElement>('input-viewer-base-rot-num').value = String(Math.round(next));
      el<HTMLInputElement>('input-viewer-base-rot-range').value = String(Math.round(next));
      this.modelViewer.pauseAutoRotate();
      this.previewViewerBaseEdits();
    });
    el<HTMLButtonElement>('btn-viewer-save').addEventListener('click', () => void this.handleViewerSave());
    el<HTMLButtonElement>('btn-viewer-download').addEventListener('click', () => void this.handleViewerDownload());
    el<HTMLButtonElement>('btn-viewer-delete').addEventListener('click', () => void this.handleViewerDelete());

    // Placement banner & Terrain placement control.
    el<HTMLButtonElement>('btn-tool-terrain').addEventListener('click', () => {
      this.setTool('place-terrain');
      drawer.classList.remove('drawer-open');
      this.syncDrawerCameraPause(false);
    });
    el<HTMLButtonElement>('btn-tool-done').addEventListener('click', () => this.setTool('none'));

    // Selected board piece(s) action bar + desktop Delete/Escape shortcuts.
    el<HTMLButtonElement>('btn-selected-locate').addEventListener('click', () => this.startCuratedCaptureMode('single-locate'));
    el<HTMLButtonElement>('btn-selected-finetune').addEventListener('click', () => this.startCuratedCaptureMode('single-finetune'));
    el<HTMLButtonElement>('btn-selected-flip180').addEventListener('click', () => void this.flipSelectedUnit180());
    el<HTMLButtonElement>('btn-selected-edit').addEventListener('click', () => this.editSelectedPiece());
    el<HTMLButtonElement>('btn-sync-snap').addEventListener('click', () => this.requestManualCuratedSnap());
    el<HTMLButtonElement>('btn-sync-finish').addEventListener('click', () => void this.finishHoldSyncSweep());
    el<HTMLButtonElement>('btn-sync-cancel').addEventListener('click', () => this.cancelActiveSyncSession());
    el<HTMLButtonElement>('btn-selected-remove').addEventListener('click', () => void this.removeSelectedPieces());
    el<HTMLButtonElement>('btn-selected-clear').addEventListener('click', () => this.clearSelectedPieces());
    window.addEventListener('keydown', (ev) => {
      const tag = (document.activeElement?.tagName ?? '').toUpperCase();
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if ((ev.key === 'Delete' || ev.key === 'Backspace') && this.selectedPieces.length > 0) {
        ev.preventDefault();
        void this.removeSelectedPieces();
      } else if (ev.key === 'Escape' && (this.selectedPieces.length > 0 || this.activeTool !== 'none')) {
        this.clearSelectedPieces();
        if (this.activeTool !== 'none') this.setTool('none');
      }
    });

    // Baseline capture & Hold-to-Pan Sync Sweep.
    el<HTMLButtonElement>('btn-capture-baseline').addEventListener('click', () => void this.captureBaselineFrames());
    const syncFab = el<HTMLButtonElement>('btn-sync-sweep');
    syncFab.addEventListener('pointerdown', (ev) => {
      if (ev.pointerType === 'mouse' && ev.button !== 0) return;
      ev.preventDefault();
      this.beginHoldSyncSweep(ev.pointerId);
    });
    const finishPointerHold = (ev: PointerEvent) => {
      if (this.holdSyncSession && ev.pointerId === this.holdSyncSession.pointerId) {
        this.releaseHoldSyncSweep(ev.pointerId);
      }
    };
    syncFab.addEventListener('pointerup', finishPointerHold);
    syncFab.addEventListener('pointercancel', finishPointerHold);
    window.addEventListener('pointerup', finishPointerHold);
    // Keep keyboard activation (Enter/Space) functional via detail === 0 without double-firing on tap.
    syncFab.addEventListener('click', (ev) => {
      if (ev.detail === 0 && !this.holdSyncSession && !this.sweeping) {
        void this.runSyncSweep();
      }
    });
    syncFab.addEventListener('contextmenu', (ev) => ev.preventDefault());
    el<HTMLButtonElement>('btn-clear-baseline').addEventListener('click', () => {
      this.baselineFrames.length = 0;
      el<HTMLElement>('baseline-count').textContent = '0';
      this.toast('Cleared empty-terrain baseline frames.');
    });
    el<HTMLButtonElement>('btn-preload-dinov2').addEventListener('click', () => void this.preloadDinov2());
    el<HTMLButtonElement>('btn-open-storage-browser').addEventListener('click', () => {
      document.querySelectorAll<HTMLButtonElement>('.tab').forEach((t) => {
        t.classList.toggle('tab-active', t.dataset.tab === 'compute');
      });
      document.querySelectorAll<HTMLElement>('.tab-panel').forEach((p) => {
        p.classList.toggle('active', p.id === 'tab-compute');
      });
      void this.renderStorageBrowser();
      el<HTMLElement>('storage-browser-card').scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
    el<HTMLSelectElement>('select-storage-filter').addEventListener('change', () => void this.renderStorageBrowser());
    el<HTMLButtonElement>('btn-storage-refresh').addEventListener('click', () => void this.renderStorageBrowser());
    el<HTMLButtonElement>('btn-storage-upgrade-all').addEventListener('click', () => void this.upgradeAllRetainedScans());
    el<HTMLButtonElement>('btn-storage-prune-blobs').addEventListener('click', () => void this.pruneOrphanedStoredBlobs());
    el<HTMLButtonElement>('btn-storage-clear-templates').addEventListener('click', () => void this.clearAllDinov2Caches());
    el<HTMLButtonElement>('btn-storage-clear-archives').addEventListener('click', () => void this.deleteAllRetainedScanArchives());
    el<HTMLInputElement>('chk-use-dinov2').addEventListener('change', (ev) => {
      if ((ev.target as HTMLInputElement).checked) {
        this.scheduleAutoIndexMissingUnits();
      }
    });

    // Canvas pointer/click interaction for Select/Remove, Measure/LoS, Place Unit, Place Terrain.
    this.renderer.domElement.addEventListener('pointerdown', (ev) => {
      this.pointerDownPt = { x: ev.clientX, y: ev.clientY };
    });
    this.renderer.domElement.addEventListener('click', (ev) => this.handleViewportTap(ev));

    window.addEventListener('resize', () => this.handleResize());
    this.handleResize();
  }

  private handleResize(): void {
    const vp = el<HTMLDivElement>('viewport');
    const w = vp.clientWidth || window.innerWidth;
    const h = vp.clientHeight || window.innerHeight;
    this.renderer.resize(w, h);
    this.tagCanvas.width = w;
    this.tagCanvas.height = h;
    if (this.viewerTarget) {
      this.modelViewer.resize();
    }
    if (this.viewMode === 'ar') {
      this.updateArViewportDisplay();
    }
  }

  private async ensureLocalCameraForAr(): Promise<boolean> {
    if (this.cameraStream) return true;
    const ok = await this.startCamera();
    if (!ok) return false;
    this.updateArViewportDisplay();
    return true;
  }

  private syncViewModeToggleButton(mode: ViewMode): void {
    const btn = el<HTMLButtonElement>('btn-toggle-view-mode');
    const label = el<HTMLElement>('mode-fab-label');
    const inAr = mode === 'ar';
    btn.classList.toggle('is-ar', inAr);
    label.textContent = inAr ? 'Table' : 'AR';
    const nextLabel = inAr ? 'Switch to 3D Table view' : 'Switch to Live AR view';
    btn.setAttribute('aria-label', nextLabel);
    btn.title = nextLabel;
  }

  private beginSeekLockedFrame(): void {
    this.arDisplayMode = 'locked';
    this.activeArViewSource = 'local';
    this.awaitingFreshLocalFrame = true;
    this.seekValidStreak = 0;
    this.seekStartedAtMs = performance.now();
    this.lastValidLivePose = null;
    this.latestInstantPose = null;
    this.latestRawPose = null;
    this.latestLocQuality = null;
    this.visionClient.reset();
    this.trackerFilter.reset();
    void this.ensureLocalCameraForAr();
    this.updateArViewportDisplay();
  }

  private snapCurrentValidLockedFrame(): void {
    if (!this.latestInstantPose || !this.latestDetIntrinsics || !this.latestLocQuality) {
      this.toast('Point at an AprilTag or board features to lock this angle.');
      return;
    }
    if (!this.latestLocQuality.valid && this.latestLocQuality.confidencePct < 30) {
      this.toast(`Confidence too low (${this.latestLocQuality.confidencePct}%) — steady on AprilTag.`);
      return;
    }
    const snap = this.captureWellLocalizedSnapshot(
      this.latestInstantPose,
      this.latestDetIntrinsics,
      this.latestLocQuality,
    );
    this.localWellLocalizedFrame = snap;
    this.awaitingFreshLocalFrame = false;
    this.arDisplayMode = 'locked';
    this.activeArViewSource = 'local';
    this.seekValidStreak = 0;
    this.publishLocalizedFrame(snap, true);
    this.updateArViewportDisplay();
  }

  private getSnapshotViewportFit(
    snap: LocalizedFrameSnapshot,
    vpW: number,
    vpH: number,
    isLocal: boolean,
  ): 'cover' | 'contain' {
    if (isLocal) return 'cover';
    const snapPortrait = snap.height > snap.width;
    const vpPortrait = vpH > vpW;
    return snapPortrait === vpPortrait ? 'cover' : 'contain';
  }

  private getRecentLocalizedCameraView(nowMs = performance.now()): {
    pose: BoardCameraPose;
    intrinsics: CameraIntrinsics;
  } | null {
    const vp = el<HTMLDivElement>('viewport');
    const vpW = Math.max(1, vp.clientWidth);
    const vpH = Math.max(1, vp.clientHeight);
    const RECENT_MS = 30_000;

    if (this.activeArViewSource !== 'local') {
      const remoteSnap = this.remoteLocalizedFrames.get(this.activeArViewSource);
      if (remoteSnap) {
        const fit = this.getSnapshotViewportFit(remoteSnap, vpW, vpH, false);
        const mapped = mapVideoIntrinsicsToCoverViewport(remoteSnap.intrinsics, vpW, vpH, fit);
        return { pose: remoteSnap.pose, intrinsics: mapped.intrinsics };
      }
    }

    if (this.arDisplayMode === 'locked' && !this.awaitingFreshLocalFrame && this.localWellLocalizedFrame) {
      const fit = this.getSnapshotViewportFit(this.localWellLocalizedFrame, vpW, vpH, true);
      const mapped = mapVideoIntrinsicsToCoverViewport(this.localWellLocalizedFrame.intrinsics, vpW, vpH, fit);
      return { pose: this.localWellLocalizedFrame.pose, intrinsics: mapped.intrinsics };
    }

    if (this.lastValidLivePose && nowMs - this.lastValidLivePose.atMs <= RECENT_MS) {
      return { pose: this.lastValidLivePose.pose, intrinsics: this.lastValidLivePose.intrinsics };
    }

    if (this.localWellLocalizedFrame && Date.now() - this.localWellLocalizedFrame.capturedAtMs <= RECENT_MS) {
      const fit = this.getSnapshotViewportFit(this.localWellLocalizedFrame, vpW, vpH, true);
      const mapped = mapVideoIntrinsicsToCoverViewport(this.localWellLocalizedFrame.intrinsics, vpW, vpH, fit);
      return { pose: this.localWellLocalizedFrame.pose, intrinsics: mapped.intrinsics };
    }

    return null;
  }

  private async setViewMode(mode: ViewMode, opts: { skipLocalCamera?: boolean } = {}): Promise<boolean> {
    if (this.viewMode === mode) {
      if (mode === 'ar') this.updateArViewportDisplay();
      return true;
    }
    const wasArMode = this.viewMode === 'ar';
    this.viewMode = mode;

    this.syncViewModeToggleButton(mode);

    if (mode === 'ar') {
      const viewingRemote = this.activeArViewSource !== 'local' && this.remoteLocalizedFrames.has(this.activeArViewSource);
      if (!viewingRemote && !opts.skipLocalCamera) {
        const ok = await this.startCamera();
        if (!ok) {
          this.viewMode = 'orbit';
          this.syncViewModeToggleButton('orbit');
          return false;
        }
      }
      this.renderer.setViewMode('ar');
      el<HTMLElement>('drawer').classList.remove('drawer-open');
      this.updateArViewportDisplay();
      return true;
    } else {
      const recentView = wasArMode ? this.getRecentLocalizedCameraView() : null;
      this.stopCamera();
      this.cameraWasActiveBeforeHide = false;
      this.resumeArAfterDrawer = false;
      this.resumeArAfterViewer = false;
      this.videoEl.classList.remove('active');
      this.locFrameImgEl.classList.remove('active');
      el<HTMLElement>('ar-source-bar').classList.add('hidden');
      el<HTMLElement>('ar-lock-hud').classList.add('hidden');
      this.syncArScanCrosshair();
      this.clearTagOverlay();
      this.renderer.setArPerspectiveOwner(null);
      this.renderer.setArCameraPose(null, null);
      if (recentView) {
        this.renderer.syncOrbitCameraToPose(recentView.pose, recentView.intrinsics);
      }
      this.renderer.setViewMode('orbit');
      this.setTagBadge('Orbit View', 'pill-muted');
      return true;
    }
  }

  private async resumeCameraAfterForeground(): Promise<void> {
    const ok = await this.startCamera();
    if (ok) {
      this.videoEl.classList.add('active');
      this.log('App returned to foreground — camera resumed.');
    } else {
      // Mobile Safari may require a tap after waking from lock screen; switch cleanly to Table view.
      await this.setViewMode('orbit');
      this.toast('Camera paused while backgrounded — tap Live AR to resume.');
    }
  }

  private async startCamera(): Promise<boolean> {
    if (!navigator.mediaDevices?.getUserMedia) {
      this.toast('Camera API requires HTTPS (GitHub Pages) or localhost.');
      return false;
    }
    const isPageHidden = (): boolean => document.visibilityState === 'hidden';
    if (isPageHidden()) return false;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      });
      // Guard against the app being backgrounded or switched out of AR while getUserMedia was pending.
      if (isPageHidden() || this.viewMode !== 'ar' || this.viewerTarget !== null) {
        for (const track of stream.getTracks()) track.stop();
        return false;
      }
      this.cameraStream = stream;
      for (const track of stream.getVideoTracks()) {
        track.addEventListener('ended', () => {
          if (this.cameraStream === stream) {
            this.stopCamera();
            this.videoEl.classList.remove('active');
            this.setTagBadge('Camera Off', 'pill-muted');
          }
        });
      }
      this.videoEl.srcObject = this.cameraStream;
      await this.videoEl.play();
      const videoTrack = stream.getVideoTracks()[0];
      await applyOptimalCameraConstraints(videoTrack, this.cameraExposureBiasPct);
      this.restoreOrientationFov(this.videoEl.videoWidth, this.videoEl.videoHeight);
      this.syncCameraOpticsUi();
      this.cameraStartedAtMs = performance.now();
      this.seekValidStreak = 0;
      this.latestLocQuality = null;
      this.trackerFilter.reset();
      this.visionClient.reset();
      this.startDetectionLoop();
      const optics = inspectCameraOptics(videoTrack);
      this.log(
        `Camera started (${this.videoEl.videoWidth}x${this.videoEl.videoHeight}${optics?.frameRate ? ` @ ${optics.frameRate}fps` : ''}, AF=${optics?.supportsContinuousFocus ? 'continuous' : 'fixed'}).`,
      );
      return true;
    } catch (err) {
      this.toast(`Camera access failed: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  private stopCamera(): void {
    if (this.detectTimer) {
      window.clearInterval(this.detectTimer);
      this.detectTimer = 0;
    }
    if (this.cameraStream) {
      for (const track of this.cameraStream.getTracks()) track.stop();
      this.cameraStream = null;
    }
    this.videoEl.srcObject = null;
    this.latestRawPose = null;
    this.latestInstantPose = null;
    this.visionClient.reset();
    if (this.holdSyncSession) {
      this.holdSyncSession = null;
      el<HTMLButtonElement>('btn-sync-sweep').classList.remove('is-recording');
      el<HTMLElement>('sync-guide-hud').classList.add('hidden');
      this.renderer.setSyncFocusGuide(null);
    }
    this.syncCameraOpticsUi();
  }

  private syncCameraOpticsUi(): void {
    const statusEl = el<HTMLParagraphElement>('camera-optics-status');
    const refocusBtn = el<HTMLButtonElement>('btn-camera-refocus');
    const track = this.cameraStream?.getVideoTracks()[0];
    const optics = inspectCameraOptics(track);
    if (!optics) {
      statusEl.textContent = 'Start Live AR to inspect camera resolution, exposure, and focus hardware.';
      refocusBtn.disabled = true;
      refocusBtn.textContent = 'Refocus Lens';
      return;
    }
    const focusText = optics.supportsContinuousFocus
      ? `AF: ${optics.focusMode ?? 'continuous'}`
      : 'Focus: Fixed lens (no AF motor)';
    const expText = optics.supportsExposureComp
      ? 'EV comp'
      : optics.supportsBrightness
        ? 'Brightness ctrl'
        : 'Auto exp';
    const wbText = optics.supportsContinuousWb ? 'Auto WB' : 'Fixed WB';
    const w = optics.width || this.videoEl.videoWidth;
    const h = optics.height || this.videoEl.videoHeight;
    statusEl.textContent = `Active: ${w}×${h}${optics.frameRate ? ` @ ${optics.frameRate}fps` : ''} · ${focusText} · ${expText} · ${wbText}`;
    refocusBtn.disabled = !optics.supportsSingleShotFocus && !optics.supportsContinuousFocus;
    refocusBtn.textContent = optics.supportsSingleShotFocus || optics.supportsContinuousFocus ? 'Refocus Lens' : 'Fixed-Focus Lens';
  }

  private startDetectionLoop(): void {
    if (this.detectTimer) window.clearInterval(this.detectTimer);
    // Dispatch AprilTag + KLT Visual SLAM to the dedicated Vision Web Worker (~20 Hz)
    // while Three.js / WebGPU renders uninterrupted on the main thread.
    this.detectTimer = window.setInterval(() => void this.processCameraFrame(), 50);
  }

  private async processCameraFrame(): Promise<void> {
    if (this.processingFrame || this.visionClient.isBusy || this.viewMode !== 'ar' || this.videoEl.readyState < 2) {
      return;
    }
    const needsLiveVision =
      this.scanSession !== null ||
      this.holdSyncSession !== null ||
      this.baselineCapturing ||
      (this.activeArViewSource === 'local' &&
        (this.arDisplayMode === 'live' || this.awaitingFreshLocalFrame || !this.localWellLocalizedFrame));
    if (!needsLiveVision) return;

    this.processingFrame = true;
    try {
      const vw = this.videoEl.videoWidth;
      const vh = this.videoEl.videoHeight;
      if (vw === 0 || vh === 0) return;

      // Cap the long image edge so portrait phones keep high frame rate without slowing AprilTag + KLT.
      const maxLongEdge = this.scanSession ? 960 : 880;
      const detScale = Math.min(1, maxLongEdge / Math.max(vw, vh));
      const targetW = Math.max(240, Math.round(vw * detScale));
      const targetH = Math.max(180, Math.round(vh * detScale));
      const nowMs = performance.now();

      const activelyRecordingBefore =
        this.scanSession !== null || this.holdSyncSession !== null || this.baselineCapturing;
      const seekingLockBefore =
        !activelyRecordingBefore &&
        this.activeArViewSource === 'local' &&
        this.arDisplayMode === 'locked' &&
        (this.awaitingFreshLocalFrame || !this.localWellLocalizedFrame);
      const returnRgba =
        this.scanSession !== null || Boolean(this.holdSyncSession?.recording) || seekingLockBefore;

      const scanAtDispatch = this.scanSession;
      const workerResult = await this.visionClient.processVideoFrame(
        this.videoEl,
        this.detCanvas,
        this.detCtx,
        {
          width: targetW,
          height: targetH,
          nowMs,
          boardPresetId: this.localState.boardPresetId,
          verticalFovDeg: this.verticalFovDeg,
          lensK1: this.lensK1,
          lensK2: this.lensK2,
          filterPriorPose: this.trackerFilter.getLatest(),
          scanning: scanAtDispatch !== null,
          scanKind: scanAtDispatch?.kind ?? 'mini',
          usingCoaster: scanAtDispatch?.usingCoaster ?? false,
          coasterVariant: scanAtDispatch?.coasterVariant ?? 'mini',
          coasterTagSets: scanAtDispatch
            ? {
                standard: getScanCoasterTags(scanAtDispatch.kind),
                fullSheet: getScanCoasterTags('full-sheet'),
              }
            : undefined,
          returnRgba,
        },
      );
      if (!workerResult || this.viewMode !== 'ar' || !this.cameraStream) return;

      const out = workerResult.output;
      const frameRgba = workerResult.rgba;

      if (out.didAutoReset) {
        this.trackerFilter.reset();
        this.lastValidLivePose = null;
        this.seekValidStreak = 0;
      }

      if (out.coasterSwitched && this.scanSession) {
        this.scanSession.usingCoaster = out.usingCoaster;
        this.scanSession.coasterVariant = out.coasterVariant;
        this.scanSession.volume = getNominalCoasterScanVolume(out.coasterVariant, this.scanSession.kind);
        this.renderer.setScanVolumeGuide(
          this.scanSession.volume,
          this.scanSession.sectors,
          this.scanSession.currentRing,
          this.scanSession.currentSector,
          this.scanSession.phase,
        );
        this.trackerFilter.reset();
        this.log(
          out.coasterVariant === 'full-sheet'
            ? 'Detected Full-Sheet 360° Scan Coaster (#36-#39) — auto-scaled scan volume to 190 mm Ø.'
            : 'Detected 360° Scan Coaster (#30-#33) — auto-scaled scan volume to coaster.',
        );
      }

      if (out.calibratedLens) {
        this.applyCalibratedFov(
          out.calibratedLens.fovDeg,
          vw,
          vh,
          out.calibratedLens.k1,
          out.calibratedLens.k2,
        );
      }

      const { tags, detK, tagPose, instantPose, locQuality, motionDelta } = out;
      this.latestDetIntrinsics = detK;

      const smoothed = this.trackerFilter.update(out.slamPose, out.nowMs);
      this.latestRawPose = smoothed;
      this.latestInstantPose = instantPose;
      this.latestLocQuality = locQuality;

      const vp = el<HTMLDivElement>('viewport');
      const mapped = mapVideoIntrinsicsToCoverViewport(detK, vp.clientWidth, vp.clientHeight, 'cover');
      const activelyRecordingOp =
        this.scanSession !== null || this.holdSyncSession !== null || this.baselineCapturing;

      if (activelyRecordingOp) {
        this.renderer.setArCameraPose(locQuality.valid ? (smoothed ?? instantPose) : smoothed, mapped.intrinsics);
        if (this.showTagOverlay) {
          this.drawTagOverlay(tags, out.trackedFeatures, mapped.scale, mapped.offsetX, mapped.offsetY, locQuality);
        }
      } else if (this.activeArViewSource === 'local') {
        const seekingLock =
          this.arDisplayMode === 'locked' && (this.awaitingFreshLocalFrame || !this.localWellLocalizedFrame);
        if (locQuality.valid && instantPose) {
          const validPose = smoothed ?? instantPose;
          this.lastValidLivePose = { pose: validPose, intrinsics: mapped.intrinsics, atMs: out.nowMs };
          this.renderer.setArCameraPose(validPose, mapped.intrinsics);
          if (this.showTagOverlay) {
            this.drawTagOverlay(tags, out.trackedFeatures, mapped.scale, mapped.offsetX, mapped.offsetY, locQuality);
          }

          if (seekingLock) {
            this.seekValidStreak++;
            const warmReady =
              out.nowMs - this.cameraStartedAtMs >= 320 &&
              out.nowMs - this.seekStartedAtMs >= 260;
            const steadyEnough = motionDelta <= 6.5 || locQuality.confidencePct >= 68;
            const autoLockReady =
              steadyEnough &&
              (locQuality.confidencePct >= LOCKED_FRAME_CONFIDENCE_THRESHOLD ||
                (locQuality.confidencePct >= 42 && this.seekValidStreak >= 3));
            if (warmReady && autoLockReady) {
              const snap = this.captureWellLocalizedSnapshot(instantPose, detK, locQuality, frameRgba);
              this.localWellLocalizedFrame = snap;
              this.awaitingFreshLocalFrame = false;
              this.seekValidStreak = 0;
              this.publishLocalizedFrame(snap, true);
              this.updateArViewportDisplay();
            }
          } else if (this.arDisplayMode === 'live') {
            if (
              locQuality.confidencePct >= LOCKED_FRAME_CONFIDENCE_THRESHOLD &&
              out.nowMs - this.lastLocFrameBroadcastMs >= 2200
            ) {
              const snap = this.captureWellLocalizedSnapshot(instantPose, detK, locQuality);
              this.localWellLocalizedFrame = snap;
              this.publishLocalizedFrame(snap, false);
            }
          }
        } else {
          this.seekValidStreak = 0;
          if (this.lastValidLivePose && out.nowMs - this.lastValidLivePose.atMs < 650) {
            this.renderer.setArCameraPose(this.lastValidLivePose.pose, this.lastValidLivePose.intrinsics);
          } else {
            this.renderer.setArCameraPose(null, null);
          }
          // Always show detected AprilTags & SLAM features while hunting/live so player sees live confidence feedback.
          if (this.showTagOverlay) {
            this.drawTagOverlay(tags, out.trackedFeatures, mapped.scale, mapped.offsetX, mapped.offsetY, locQuality);
          } else {
            this.clearTagOverlay();
          }
        }
        this.updateArLockHud(tags, locQuality, instantPose);
      }

      if (this.holdSyncSession?.recording && frameRgba) {
        this.updateHoldSyncSweepFrame(instantPose, detK, frameRgba, out.nowMs);
      }

      // CRITICAL: Pass exact instantaneous unsmoothed pose (preferring tagPose, never lagged smoothed!) to the scanner!
      if (this.scanSession) {
        if (instantPose && frameRgba) {
          this.updateOrbitScanFromPose(instantPose, detK, frameRgba, tags, tagPose !== null, out.nowMs);
        } else if (!instantPose && this.debugRecorder.enabled) {
          this.debugRecorder.recordFrameTelemetry({
            targetW: out.width,
            targetH: out.height,
            tagCount: tags.length,
            tagIds: tags.map((t) => t.id),
            slamMode: out.slamMode,
            scanning: true,
            usingCoaster: this.scanSession.usingCoaster,
            capturedSectors: this.scanSession.sectors.size,
            reason: 'no_instant_pose',
          });
        }
      } else if (this.debugRecorder.enabled) {
        this.debugRecorder.recordFrameTelemetry({
          targetW: out.width,
          targetH: out.height,
          tagCount: tags.length,
          tagIds: tags.map((t) => t.id),
          tagReprojPx: tagPose ? Math.round(tagPose.reprojErrorPx * 100) / 100 : null,
          slamMode: out.slamMode,
          slamInliers: out.slamInlierCount,
          slamReprojPx: out.slamPose ? Math.round(out.slamPose.reprojErrorPx * 100) / 100 : null,
          locValid: locQuality.valid,
          locReason: locQuality.reason,
          locPct: locQuality.confidencePct,
          seekingLock:
            this.arDisplayMode === 'locked' &&
            (this.awaitingFreshLocalFrame || !this.localWellLocalizedFrame),
          scanning: false,
        });
      }

      this.lastSlamBundleAdjusted = Boolean(out.bundleAdjusted);
      this.lastSlamKeyframes = out.keyframeCount ?? 0;
      const anchorId = out.anchorTagId;
      const baSuffix = out.bundleAdjusted ? ' · BA' : '';
      const gyroSuffix = this.gyroActive && this.trackerFilter.getAttitudePrior() ? ' · Gyro' : '';
      if (out.slamMode === 'tag+slam') {
        this.setTagBadge(`Tag+SLAM · ${out.slamInlierCount} pts${baSuffix}`, 'pill-ok');
      } else if (out.slamMode === 'tag-lock') {
        this.setTagBadge(`Tag #${tagPose?.visibleTagIds[0] ?? anchorId} Lock`, 'pill-ok');
      } else if (out.slamMode === 'slam' && out.slamPose) {
        this.setTagBadge(
          `SLAM · ${out.slamInlierCount} pts${baSuffix} · ${out.slamPose.reprojErrorPx.toFixed(1)}px`,
          'pill-ok',
        );
      } else if (smoothed) {
        this.setTagBadge(`Gyro Hold${gyroSuffix}`, 'pill-warn');
      } else {
        this.setTagBadge(`Point at Tag #${anchorId}...`, 'pill-muted');
      }
      this.syncLensStatusUi();
    } finally {
      this.processingFrame = false;
    }
  }

  private captureWellLocalizedSnapshot(
    pose: BoardCameraPose,
    detK: CameraIntrinsics,
    qual: ReturnType<typeof assessPoseLocalizationQuality>,
    exactRgba?: Uint8ClampedArray,
  ): LocalizedFrameSnapshot {
    let width = detK.width;
    let height = detK.height;
    let snapIntrinsics: CameraIntrinsics = { ...detK };
    let dataUrl: string;

    if (exactRgba && this.detCtx && exactRgba.length === detK.width * detK.height * 4) {
      // Pixel-exact pixels from the Vision Worker frame that produced `pose` (zero temporal skew).
      if (this.detCanvas.width !== detK.width || this.detCanvas.height !== detK.height) {
        this.detCanvas.width = detK.width;
        this.detCanvas.height = detK.height;
      }
      const imgData = this.detCtx.createImageData(detK.width, detK.height);
      imgData.data.set(exactRgba);
      this.detCtx.putImageData(imgData, 0, 0);
      dataUrl = this.detCanvas.toDataURL('image/jpeg', 0.78);
    } else {
      const scaled = computeScaledSweepTarget(
        this.videoEl.videoWidth,
        this.videoEl.videoHeight,
        detK.width,
        detK.height,
        detK,
        960,
      );
      width = scaled.width;
      height = scaled.height;
      snapIntrinsics = {
        ...scaled.intrinsics,
        ...(detK.k1 !== undefined ? { k1: detK.k1 } : {}),
        ...(detK.k2 !== undefined ? { k2: detK.k2 } : {}),
      };
      if (this.sweepCtx && this.videoEl.readyState >= 2) {
        if (this.sweepCanvas.width !== width || this.sweepCanvas.height !== height) {
          this.sweepCanvas.width = width;
          this.sweepCanvas.height = height;
        }
        this.sweepCtx.drawImage(this.videoEl, 0, 0, width, height);
        dataUrl = this.sweepCanvas.toDataURL('image/jpeg', 0.78);
      } else if (this.detCtx && this.videoEl.readyState >= 2) {
        if (this.detCanvas.width !== width || this.detCanvas.height !== height) {
          this.detCanvas.width = width;
          this.detCanvas.height = height;
        }
        this.detCtx.drawImage(this.videoEl, 0, 0, width, height);
        dataUrl = this.detCanvas.toDataURL('image/jpeg', 0.78);
      } else {
        dataUrl = this.detCanvas.toDataURL('image/jpeg', 0.78);
      }
    }

    const label =
      qual.tagCount > 0
        ? `${qual.tagCount} tag${qual.tagCount === 1 ? '' : 's'} · ${qual.reprojErrorPx.toFixed(1)}px`
        : `SLAM ${qual.slamInliers} pts · ${qual.reprojErrorPx.toFixed(1)}px`;
    return {
      frameId: `${this.siteId}-f-${Date.now()}`,
      siteId: this.siteId,
      siteName: this.localState.siteName,
      colorHex: this.localState.colorHex,
      pose: {
        R: pose.R.slice(),
        t: [...pose.t] as [number, number, number],
        reprojErrorPx: pose.reprojErrorPx,
        visibleTagIds: pose.visibleTagIds.slice(),
        timestampMs: pose.timestampMs,
      },
      intrinsics: snapIntrinsics,
      width,
      height,
      jpegDataUrl: dataUrl,
      reprojErrorPx: qual.reprojErrorPx,
      tagCount: qual.tagCount,
      slamInliers: qual.slamInliers,
      qualityLabel: label,
      capturedAtMs: Date.now(),
    };
  }

  private promoteBestSweepFrameToSnapshot(sweepFrames: SweepKeyframe[]): void {
    let best: { frame: SweepKeyframe; score: number } | null = null;
    for (const sf of sweepFrames) {
      const qual = assessPoseLocalizationQuality(
        sf.pose,
        sf.pose.visibleTagIds.length > 0 ? 'tag+slam' : 'slam',
        25,
        0,
      );
      if (!qual.valid) continue;
      if (!best || qual.score > best.score) {
        best = { frame: sf, score: qual.score };
      }
    }
    if (!best) return;
    const sf = best.frame;
    const snap: LocalizedFrameSnapshot = {
      frameId: `${this.siteId}-f-${Date.now()}`,
      siteId: this.siteId,
      siteName: this.localState.siteName,
      colorHex: this.localState.colorHex,
      pose: {
        R: sf.pose.R.slice(),
        t: [...sf.pose.t] as [number, number, number],
        reprojErrorPx: sf.pose.reprojErrorPx,
        visibleTagIds: sf.pose.visibleTagIds.slice(),
        timestampMs: sf.pose.timestampMs,
      },
      intrinsics: { ...sf.intrinsics },
      width: sf.width,
      height: sf.height,
      jpegDataUrl: sf.jpegDataUrl,
      reprojErrorPx: sf.pose.reprojErrorPx,
      tagCount: sf.pose.visibleTagIds.length,
      slamInliers: 25,
      qualityLabel: `${sf.pose.visibleTagIds.length} tag${sf.pose.visibleTagIds.length === 1 ? '' : 's'} · ${sf.pose.reprojErrorPx.toFixed(1)}px`,
      capturedAtMs: Date.now(),
    };
    if (!isValidLocalizedSnapshot(snap)) return;
    this.localWellLocalizedFrame = snap;
    this.awaitingFreshLocalFrame = false;
    this.activeArViewSource = 'local';
    this.publishLocalizedFrame(snap, true);
  }

  private publishLocalizedFrame(snap: LocalizedFrameSnapshot, force: boolean): void {
    const now = performance.now();
    if (!force && now - this.lastLocFrameBroadcastMs < 2200) return;
    this.lastLocFrameBroadcastMs = now;
    this.renderArViewSources();
    if (this.p2p.isConnected) {
      void this.p2p.broadcastLocalizedFrame(snap);
    }
  }

  private handleRemoteLocalizedFrame(frame: LocalizedFrameSnapshot): void {
    if (frame.siteId === this.siteId || !isValidLocalizedSnapshot(frame)) return;
    const prev = this.remoteLocalizedFrames.get(frame.siteId);
    if (!prev || frame.capturedAtMs >= prev.capturedAtMs) {
      this.remoteLocalizedFrames.set(frame.siteId, frame);
      this.renderPeerList(this.p2p.getPeers());
      this.renderArViewSources();
      if (this.viewMode === 'ar' && this.activeArViewSource === frame.siteId) {
        this.updateArViewportDisplay();
      }
    }
  }

  private async viewRemoteLocalizedFrame(siteId: string): Promise<void> {
    if (!this.remoteLocalizedFrames.has(siteId)) return;
    this.activeArViewSource = siteId;
    if (this.viewMode !== 'ar') {
      await this.setViewMode('ar', { skipLocalCamera: true });
    } else {
      this.updateArViewportDisplay();
    }
    el<HTMLElement>('drawer').classList.remove('drawer-open');
  }

  private syncArScanCrosshair(): void {
    const crosshair = el<HTMLElement>('ar-scan-crosshair');
    const show =
      this.viewMode === 'ar' &&
      this.activeArViewSource === 'local' &&
      this.holdSyncSession === null &&
      !this.baselineCapturing &&
      this.scanSession?.phase !== 'capturing';
    crosshair.classList.toggle('hidden', !show);
    crosshair.classList.toggle(
      'is-still-frame',
      show && this.locFrameImgEl.classList.contains('active'),
    );
  }

  private updateArLockHud(
    tags: DetectedAprilTag[],
    locQuality: LocalizationQualityResult | null,
    instantPose: BoardCameraPose | null,
  ): void {
    const hud = el<HTMLElement>('ar-lock-hud');
    const activelyRecordingOp =
      this.scanSession !== null || this.holdSyncSession !== null || this.baselineCapturing;
    if (this.viewMode !== 'ar' || activelyRecordingOp) {
      hud.classList.add('hidden');
      return;
    }

    hud.classList.remove('hidden');
    const labelEl = el<HTMLElement>('ar-lock-label');
    const fillEl = el<HTMLElement>('ar-lock-fill');
    const threshEl = el<HTMLElement>('ar-lock-threshold');
    const pctEl = el<HTMLElement>('ar-lock-pct');
    const actionBtn = el<HTMLButtonElement>('btn-ar-lock-action');
    threshEl.style.left = `${LOCKED_FRAME_CONFIDENCE_THRESHOLD}%`;

    if (this.activeArViewSource !== 'local') {
      const remoteSnap = this.remoteLocalizedFrames.get(this.activeArViewSource);
      if (remoteSnap) {
        const remoteMode =
          remoteSnap.tagCount > 0 && remoteSnap.slamInliers > 0
            ? 'tag+slam'
            : remoteSnap.tagCount > 0
              ? 'tag-lock'
              : 'slam';
        const rq = assessPoseLocalizationQuality(remoteSnap.pose, remoteMode, remoteSnap.slamInliers, 0);
        hud.dataset.state = 'locked';
        labelEl.textContent = `${remoteSnap.siteName} · ${remoteSnap.tagCount > 0 ? `${remoteSnap.tagCount} tag${remoteSnap.tagCount === 1 ? '' : 's'}` : 'SLAM'}`;
        fillEl.style.width = `${rq.confidencePct}%`;
        pctEl.textContent = `${rq.confidencePct}%`;
        actionBtn.textContent = 'My View';
        actionBtn.disabled = false;
        return;
      }
    }

    if (this.arDisplayMode === 'locked' && !this.awaitingFreshLocalFrame && this.localWellLocalizedFrame) {
      const snap = this.localWellLocalizedFrame;
      const snapMode =
        snap.tagCount > 0 && snap.slamInliers > 0
          ? 'tag+slam'
          : snap.tagCount > 0
            ? 'tag-lock'
            : 'slam';
      const sq = assessPoseLocalizationQuality(snap.pose, snapMode, snap.slamInliers, 0);
      hud.dataset.state = 'locked';
      labelEl.textContent = `Locked · ${snap.tagCount > 0 ? `${snap.tagCount} tag${snap.tagCount === 1 ? '' : 's'}` : 'SLAM'}`;
      fillEl.style.width = `${sq.confidencePct}%`;
      pctEl.textContent = `${sq.confidencePct}%`;
      actionBtn.textContent = 'Relocalize';
      actionBtn.disabled = false;
      return;
    }

    const bestTagMargin = tags.reduce((mx, t) => Math.max(mx, t.decisionMargin), 0);
    const pct =
      locQuality && locQuality.confidencePct > 0
        ? locQuality.confidencePct
        : tags.length > 0
          ? Math.min(45, computeDetectedTagConfidencePct(bestTagMargin, 0, false))
          : 0;
    const ready = Boolean(locQuality?.valid && pct >= LOCKED_FRAME_CONFIDENCE_THRESHOLD);
    const building = Boolean(locQuality?.valid || (tags.length > 0 && pct >= 30));

    hud.dataset.state = ready ? 'ready' : building ? 'building' : 'seeking';
    if (tags.length > 1) {
      labelEl.textContent = `${tags.length} Tags`;
    } else if (tags.length === 1) {
      labelEl.textContent = `Tag #${tags[0].id}`;
    } else if (locQuality && locQuality.slamInliers > 0) {
      labelEl.textContent = `SLAM · ${locQuality.slamInliers} pts`;
    } else {
      labelEl.textContent = 'Searching Tags';
    }

    fillEl.style.width = `${pct}%`;
    pctEl.textContent =
      pct >= LOCKED_FRAME_CONFIDENCE_THRESHOLD ? `${pct}%` : `${pct}% / ${LOCKED_FRAME_CONFIDENCE_THRESHOLD}%`;
    actionBtn.textContent = this.arDisplayMode === 'locked' ? 'Lock Now' : 'Lock Frame';
    actionBtn.disabled = !instantPose || (!locQuality?.valid && pct < 30);
  }

  private updateArViewportDisplay(): void {
    try {
      const sourceBar = el<HTMLElement>('ar-source-bar');
      const lockHud = el<HTMLElement>('ar-lock-hud');

      if (this.viewMode !== 'ar') {
        sourceBar.classList.add('hidden');
        lockHud.classList.add('hidden');
        this.locFrameImgEl.classList.remove('active', 'localized-frame-img-contain');
        this.videoEl.classList.remove('active');
        return;
      }

      const activelyRecordingOp =
        this.scanSession !== null || this.holdSyncSession !== null || this.baselineCapturing;
      sourceBar.classList.toggle('hidden', activelyRecordingOp);
      el<HTMLButtonElement>('btn-ar-locked').classList.toggle('chip-active', this.arDisplayMode === 'locked');
      el<HTMLButtonElement>('btn-ar-live').classList.toggle('chip-active', this.arDisplayMode === 'live');
      this.renderArViewSources();

      const vp = el<HTMLDivElement>('viewport');
      const vpW = Math.max(1, vp.clientWidth);
      const vpH = Math.max(1, vp.clientHeight);

      if (activelyRecordingOp) {
        lockHud.classList.add('hidden');
        this.locFrameImgEl.classList.remove('active', 'localized-frame-img-contain');
        if (this.cameraStream) this.videoEl.classList.add('active');
        this.renderer.setArPerspectiveOwner(null);
        return;
      }

      if (this.activeArViewSource !== 'local') {
        const remoteSnap = this.remoteLocalizedFrames.get(this.activeArViewSource);
        if (remoteSnap) {
          const fit = this.getSnapshotViewportFit(remoteSnap, vpW, vpH, false);
          this.videoEl.classList.remove('active');
          if (this.locFrameImgEl.src !== remoteSnap.jpegDataUrl) {
            this.locFrameImgEl.src = remoteSnap.jpegDataUrl;
          }
          this.locFrameImgEl.classList.toggle('localized-frame-img-contain', fit === 'contain');
          this.locFrameImgEl.classList.add('active');
          this.clearTagOverlay();
          this.renderer.setArPerspectiveOwner(remoteSnap.siteId);
          const mapped = mapVideoIntrinsicsToCoverViewport(remoteSnap.intrinsics, vpW, vpH, fit);
          this.renderer.setArCameraPose(remoteSnap.pose, mapped.intrinsics);
          this.setTagBadge(`${remoteSnap.siteName} · ${remoteSnap.qualityLabel}`, 'pill-ok');
          this.updateArLockHud([], this.latestLocQuality, this.latestInstantPose);
          return;
        }
        this.activeArViewSource = 'local';
      }

      this.renderer.setArPerspectiveOwner(null);
      if (this.arDisplayMode === 'locked' && !this.awaitingFreshLocalFrame && this.localWellLocalizedFrame) {
        const snap = this.localWellLocalizedFrame;
        const fit = this.getSnapshotViewportFit(snap, vpW, vpH, true);
        this.videoEl.classList.remove('active');
        if (this.locFrameImgEl.src !== snap.jpegDataUrl) {
          this.locFrameImgEl.src = snap.jpegDataUrl;
        }
        this.locFrameImgEl.classList.toggle('localized-frame-img-contain', fit === 'contain');
        this.locFrameImgEl.classList.add('active');
        this.clearTagOverlay();
        const mapped = mapVideoIntrinsicsToCoverViewport(snap.intrinsics, vpW, vpH, fit);
        this.renderer.setArCameraPose(snap.pose, mapped.intrinsics);
        this.setTagBadge(`Locked · ${snap.qualityLabel}`, 'pill-ok');
        this.updateArLockHud([], this.latestLocQuality, this.latestInstantPose);
        return;
      }

      this.locFrameImgEl.classList.remove('active', 'localized-frame-img-contain');
      if (this.cameraStream) {
        this.videoEl.classList.add('active');
      }
      if (!this.lastValidLivePose || performance.now() - this.lastValidLivePose.atMs >= 650) {
        this.renderer.setArCameraPose(null, null);
      }
      this.updateArLockHud([], this.latestLocQuality, this.latestInstantPose);
    } finally {
      this.syncArScanCrosshair();
    }
  }

  private renderArViewSources(): void {
    const wrap = el<HTMLElement>('ar-view-sources');
    wrap.innerHTML = '';

    const localBtn = document.createElement('button');
    localBtn.className = `chip ${this.activeArViewSource === 'local' ? 'chip-active' : ''}`;
    localBtn.innerHTML = `<span class="view-source-dot" style="background:${this.localState.colorHex}"></span>My View`;
    localBtn.addEventListener('click', () => {
      this.activeArViewSource = 'local';
      void this.ensureLocalCameraForAr();
      this.updateArViewportDisplay();
    });
    wrap.appendChild(localBtn);

    for (const snap of this.remoteLocalizedFrames.values()) {
      const btn = document.createElement('button');
      btn.className = `chip ${this.activeArViewSource === snap.siteId ? 'chip-active' : ''}`;
      btn.innerHTML = `<span class="view-source-dot" style="background:${snap.colorHex}"></span>${escapeHtml(snap.siteName)} · ${snap.reprojErrorPx.toFixed(1)}px`;
      btn.title = `View ${snap.siteName}'s well-localized frame (${snap.qualityLabel})`;
      btn.addEventListener('click', () => {
        void this.viewRemoteLocalizedFrame(snap.siteId);
      });
      wrap.appendChild(btn);
    }
  }

  private drawTagOverlay(
    tags: DetectedAprilTag[],
    slamFeatures: SlamFeatureViz[],
    scale: number,
    offsetX: number,
    offsetY: number,
    locQuality?: LocalizationQualityResult | null,
  ): void {
    const ctx = this.tagCtx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.tagCanvas.width, this.tagCanvas.height);

    // 1. Draw live SLAM visual features (green = 3D triangulated terrain, cyan = board plane).
    for (const f of slamFeatures) {
      if (!f.inlier) continue;
      const x = f.x * scale - offsetX;
      const y = f.y * scale - offsetY;
      ctx.fillStyle = f.kind === 'triangulated-3d' ? '#4ade80' : '#38bdf8';
      ctx.beginPath();
      ctx.arc(x, y, f.kind === 'triangulated-3d' ? 3.2 : 2.3, 0, Math.PI * 2);
      ctx.fill();
    }

    // 2. Highlight each detected AprilTag with readiness color, confidence arc, threshold notch, and ID badge.
    const overallPct = locQuality?.confidencePct ?? 0;
    const thresholdPct = locQuality?.lockThresholdPct ?? LOCKED_FRAME_CONFIDENCE_THRESHOLD;
    const poseValid = locQuality?.valid ?? false;
    const tagReproj = locQuality?.reprojErrorPx;

    ctx.font = 'bold 12px monospace';
    for (const tag of tags) {
      const pts = tag.corners.map((pt) => ({
        x: pt.x * scale - offsetX,
        y: pt.y * scale - offsetY,
      }));
      const tagPct = computeDetectedTagConfidencePct(tag.decisionMargin, overallPct, poseValid, tagReproj);
      const ready = poseValid && tagPct >= thresholdPct;
      const strokeColor = ready ? '#4ade80' : tagPct >= 35 ? '#38bdf8' : '#f5b441';

      // Soft highlight fill inside detected tag polygon.
      ctx.fillStyle = ready ? 'rgba(74, 222, 128, 0.14)' : 'rgba(56, 189, 248, 0.10)';
      ctx.beginPath();
      pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.closePath();
      ctx.fill();

      ctx.lineWidth = ready ? 2.6 : 2;
      ctx.strokeStyle = strokeColor;
      ctx.stroke();

      // Bold corner brackets at the 4 corners so detection state reads clearly at a glance.
      ctx.lineWidth = 3;
      for (let i = 0; i < 4; i++) {
        const p = pts[i];
        const next = pts[(i + 1) % 4];
        const prev = pts[(i + 3) % 4];
        ctx.beginPath();
        ctx.moveTo(p.x + (prev.x - p.x) * 0.24, p.y + (prev.y - p.y) * 0.24);
        ctx.lineTo(p.x, p.y);
        ctx.lineTo(p.x + (next.x - p.x) * 0.24, p.y + (next.y - p.y) * 0.24);
        ctx.stroke();
      }

      const cx = tag.center.x * scale - offsetX;
      const cy = tag.center.y * scale - offsetY;
      const spanPx = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const topMidX = (pts[0].x + pts[1].x) * 0.5;
      const topMidY = (pts[0].y + pts[1].y) * 0.5;

      // Highlight TOP orientation vector.
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#4ade80';
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(topMidX, topMidY);
      ctx.stroke();

      // Confidence ring around tag center with threshold notch at `thresholdPct`.
      const ringR = Math.max(18, Math.min(34, spanPx * 0.42));
      const startAngle = -Math.PI * 0.5;
      const endAngle = startAngle + Math.PI * 2 * (tagPct / 100);
      const threshAngle = startAngle + Math.PI * 2 * (thresholdPct / 100);

      ctx.lineWidth = 4;
      ctx.strokeStyle = 'rgba(11, 15, 23, 0.72)';
      ctx.beginPath();
      ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
      ctx.stroke();

      ctx.lineWidth = 3;
      ctx.strokeStyle = strokeColor;
      ctx.beginPath();
      ctx.arc(cx, cy, ringR, startAngle, endAngle);
      ctx.stroke();

      // White threshold tick mark on ring.
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#ffffff';
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(threshAngle) * (ringR - 4), cy + Math.sin(threshAngle) * (ringR - 4));
      ctx.lineTo(cx + Math.cos(threshAngle) * (ringR + 4), cy + Math.sin(threshAngle) * (ringR + 4));
      ctx.stroke();

      // Crisp upright pill displaying tag ID + confidence %.
      const badgeLabel = `#${tag.id} · ${tagPct}%`;
      const minY = Math.min(...pts.map((p) => p.y));
      const bx = cx;
      const by = Math.max(18, minY - 12);
      const bw = Math.max(58, badgeLabel.length * 7.5 + 14);
      ctx.fillStyle = 'rgba(11, 15, 23, 0.88)';
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.roundRect(bx - bw * 0.5, by - 11, bw, 20, 6);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = strokeColor;
      ctx.textAlign = 'center';
      ctx.fillText(badgeLabel, bx, by + 3);
    }
  }

  private clearTagOverlay(): void {
    this.tagCtx?.clearRect(0, 0, this.tagCanvas.width, this.tagCanvas.height);
  }

  private async captureBaselineFrames(): Promise<void> {
    this.activeArViewSource = 'local';
    if (this.viewMode !== 'ar') {
      const ok = await this.setViewMode('ar');
      if (!ok) return;
      el<HTMLElement>('drawer').classList.remove('drawer-open');
      this.syncDrawerCameraPause(false);
      await new Promise((r) => setTimeout(r, 400));
    } else {
      el<HTMLElement>('drawer').classList.remove('drawer-open');
      await this.ensureLocalCameraForAr();
    }
    this.baselineCapturing = true;
    this.updateArViewportDisplay();
    let frames: SweepKeyframe[] = [];
    try {
      frames = await this.recordCalibratedSweep(6, 1500, 'Capturing static terrain baseline');
    } finally {
      this.baselineCapturing = false;
      this.updateArViewportDisplay();
    }
    if (frames.length === 0) {
      this.toast('Point at empty table + Tag #0, then tap Capture Baseline again.');
      return;
    }
    this.baselineFrames.push(...frames);
    el<HTMLElement>('baseline-count').textContent = String(this.baselineFrames.length);
    this.debugRecorder.recordEvent('baseline_captured', `Stored ${frames.length} baseline keyframes (total: ${this.baselineFrames.length})`, {
      captured: frames.length,
      totalBaseline: this.baselineFrames.length,
    });
    this.log(`Stored ${frames.length} empty-terrain baseline keyframes (total: ${this.baselineFrames.length}).`);
    this.toast(`Baseline saved (${this.baselineFrames.length} views). Deploy minis and tap Sync!`);
  }

  private beginHoldSyncSweep(pointerId: number): void {
    if (this.sweeping || this.holdSyncSession) return;
    if (this.viewMode !== 'ar') {
      this.toast('Switch to Live AR to locate & sync physical minis.');
      return;
    }
    if (this.activeArViewSource !== 'local') {
      this.activeArViewSource = 'local';
      void this.ensureLocalCameraForAr();
      this.toast('Switched back to your camera — hold Sync to localize.');
      this.updateArViewportDisplay();
      return;
    }
    if (this.localState.units.length === 0) {
      this.toast('No models placed on the board yet — open Models and tap Place first.', 4200);
      return;
    }

    const syncBtn = el<HTMLButtonElement>('btn-sync-sweep');
    try {
      syncBtn.setPointerCapture?.(pointerId);
    } catch {
      // Ignore synthetic or non-capturable pointer events.
    }

    const selectedUnitIds = this.selectedPieces.filter((p) => p.kind === 'unit').map((p) => p.id);
    const selectedSet = new Set(selectedUnitIds);
    const selectedUnits = selectedSet.size > 0 ? this.localState.units.filter((u) => selectedSet.has(u.id)) : [];
    const targetUnits = selectedUnits.length > 0 ? selectedUnits : this.localState.units;
    const focusLabel =
      targetUnits.length === 1
        ? targetUnits[0].label
        : selectedUnits.length > 0
          ? `${targetUnits.length} selected units`
          : 'target area';
    const maxSpanM = targetUnits.reduce(
      (acc, u) => Math.max(acc, u.footprintWidthM ?? 0.04, u.footprintDepthM ?? 0.04),
      0.04,
    );
    const focusRadiusM = Math.max(0.085, Math.min(0.24, maxSpanM * 0.5 + 0.055));
    // Anchor the pivot circle strictly on the tabletop floor at the center of the camera view when scan starts.
    const focus = computeCameraCenterFloorFocusTarget(
      this.latestInstantPose ?? this.latestRawPose,
      this.latestDetIntrinsics,
      focusRadiusM,
      focusLabel,
      targetUnits.length,
    );
    void triggerSingleShotAutofocus(this.cameraStream?.getVideoTracks()[0]);

    this.holdSyncSession = {
      pointerId,
      startedAtMs: performance.now(),
      lastCapturedMs: 0,
      focus,
      focusRadiusM,
      focusLabel,
      focusUnitCount: targetUnits.length,
      frames: [],
      centers: [],
      prevFrameLuma: null,
      recording: true,
      quickTapExtending: false,
      curatedMode: null,
      targetShots: targetUnits.length === 1 ? 3 : 4,
      targetUnitId: targetUnits.length === 1 ? targetUnits[0].id : undefined,
      manualSnapRequested: false,
    };

    syncBtn.classList.add('is-recording');
    this.updateArViewportDisplay();
    this.renderer.setSyncFocusGuide(focus, 'need-pan');
    this.syncHoldSweepHud(focus !== null);
  }

  private startCuratedCaptureMode(mode: CuratedShotMode): void {
    if (this.sweeping || this.holdSyncSession) return;
    if (this.viewMode !== 'ar') {
      this.setViewMode('ar');
    }
    if (this.activeArViewSource !== 'local') {
      this.activeArViewSource = 'local';
      void this.ensureLocalCameraForAr();
    }
    if (this.localState.units.length === 0) {
      this.toast('No models placed on the board yet — open Models and tap Place first.', 4200);
      return;
    }

    const selectedUnitIds = this.selectedPieces.filter((p) => p.kind === 'unit').map((p) => p.id);
    const singleUnit =
      selectedUnitIds.length === 1
        ? this.localState.units.find((u) => u.id === selectedUnitIds[0])
        : this.localState.units.length === 1
          ? this.localState.units[0]
          : undefined;
    if ((mode === 'single-locate' || mode === 'single-finetune') && !singleUnit) {
      this.toast('Tap one unit first to run Single-Model Locate or Fine-Tune.', 3500);
      return;
    }

    const targetShots = mode === 'board-curated' ? 4 : 3;
    const focusLabel =
      singleUnit && (mode === 'single-locate' || mode === 'single-finetune')
        ? singleUnit.label
        : selectedUnitIds.length > 0
          ? `${selectedUnitIds.length} selected units`
          : 'board units';
    const focusRadiusM =
      singleUnit && (mode === 'single-locate' || mode === 'single-finetune')
        ? Math.max(0.06, Math.max(singleUnit.footprintWidthM ?? 0.04, singleUnit.footprintDepthM ?? 0.04) * 0.75 + 0.03)
        : 0.14;
    const focus: SyncFocusTarget | null =
      mode === 'single-finetune' && singleUnit
        ? {
            centerXM: singleUnit.xM,
            centerYM: singleUnit.yM,
            centerZM: singleUnit.zM,
            radiusM: focusRadiusM,
            label: singleUnit.label,
            unitCount: 1,
          }
        : computeCameraCenterFloorFocusTarget(
            this.latestInstantPose ?? this.latestRawPose,
            this.latestDetIntrinsics,
            focusRadiusM,
            focusLabel,
            singleUnit ? 1 : this.localState.units.length,
          );
    void triggerSingleShotAutofocus(this.cameraStream?.getVideoTracks()[0]);

    this.holdSyncSession = {
      pointerId: -1,
      startedAtMs: performance.now(),
      lastCapturedMs: 0,
      focus,
      focusRadiusM,
      focusLabel,
      focusUnitCount: singleUnit ? 1 : this.localState.units.length,
      frames: [],
      centers: [],
      prevFrameLuma: null,
      recording: true,
      quickTapExtending: false,
      curatedMode: mode,
      targetShots,
      targetUnitId: singleUnit?.id,
      manualSnapRequested: false,
    };

    el<HTMLButtonElement>('btn-sync-sweep').classList.add('is-recording');
    this.updateArViewportDisplay();
    this.renderer.setSyncFocusGuide(focus, 'need-pan');
    this.syncHoldSweepHud(focus !== null);
  }

  private requestManualCuratedSnap(): void {
    const sess = this.holdSyncSession;
    if (!sess || !sess.recording) return;
    sess.manualSnapRequested = true;
  }

  private cancelActiveSyncSession(): void {
    const sess = this.holdSyncSession;
    if (!sess) return;
    sess.recording = false;
    this.holdSyncSession = null;
    el<HTMLButtonElement>('btn-sync-sweep').classList.remove('is-recording');
    const hud = el<HTMLElement>('sync-guide-hud');
    hud.classList.add('hidden');
    hud.classList.remove('is-interactive');
    el<HTMLElement>('sync-guide-controls').classList.add('hidden');
    el<HTMLElement>('sync-guide-lock').classList.add('hidden');
    this.renderer.setSyncFocusGuide(null);
    this.updateArViewportDisplay();
    this.toast('Cancelled localization capture.');
  }

  private async flipSelectedUnit180(): Promise<void> {
    if (this.selectedPieces.length !== 1 || this.selectedPieces[0].kind !== 'unit') return;
    const targetId = this.selectedPieces[0].id;
    let label = 'unit';
    this.localState.units = this.localState.units.map((u) => {
      if (u.id !== targetId) return u;
      label = u.label;
      let nextYaw = (u.yawRad + Math.PI) % (2 * Math.PI);
      if (nextYaw > Math.PI) nextYaw -= 2 * Math.PI;
      if (nextYaw <= -Math.PI) nextYaw += 2 * Math.PI;
      return { ...u, yawRad: nextYaw, updatedAt: Date.now() };
    });
    this.hasLocalBoardEdits = true;
    await this.commitLocalState();
    this.syncUiFromState();
    this.toast(`Flipped ${label} 180°.`);
  }

  private releaseHoldSyncSweep(pointerId: number): void {
    const sess = this.holdSyncSession;
    if (!sess || sess.pointerId !== pointerId || sess.curatedMode !== null) return;

    const syncBtn = el<HTMLButtonElement>('btn-sync-sweep');
    try {
      if (syncBtn.hasPointerCapture?.(pointerId)) {
        syncBtn.releasePointerCapture(pointerId);
      }
    } catch {
      // Ignore release errors.
    }

    const heldMs = performance.now() - sess.startedAtMs;
    if (heldMs < 350 && sess.frames.length < 3) {
      // Quick tap transitions cleanly into Curated AprilTag-Locked Shot Capture
      // (3 shots for 1 selected unit, 4 corner shots for full board / squad)!
      sess.curatedMode = sess.focusUnitCount === 1 && sess.targetUnitId ? 'single-locate' : 'board-curated';
      sess.targetShots = sess.curatedMode === 'single-locate' ? 3 : 4;
      sess.frames = [];
      sess.centers = [];
      sess.lastCapturedMs = 0;
      this.syncHoldSweepHud(this.latestInstantPose !== null || this.latestRawPose !== null);
      return;
    }

    void this.finishHoldSyncSweep();
  }

  private updateHoldSyncSweepFrame(
    instantPose: BoardCameraPose | null,
    detK: CameraIntrinsics,
    rgba: Uint8ClampedArray,
    nowMs: number,
  ): void {
    const sess = this.holdSyncSession;
    if (!sess || !sess.recording) return;

    const activePose = instantPose ?? this.latestRawPose;
    const sharpness = computeCuratedSharpnessScore(rgba, detK.width, detK.height);

    // Curated AprilTag-locked still-shot mode (3-shot single locate, 4-shot board, or 1-3 shot fine-tune).
    if (sess.curatedMode !== null) {
      if (activePose && !sess.focus && sess.curatedMode !== 'single-finetune') {
        sess.focus = computeCameraCenterFloorFocusTarget(
          activePose,
          detK,
          sess.focusRadiusM,
          sess.focusLabel,
          sess.focusUnitCount,
        );
      }
      const manualSnap = sess.manualSnapRequested;
      sess.manualSnapRequested = false;
      const evalRes = evaluateCuratedViewpointCandidate(
        sess.curatedMode,
        sess.frames.map((f) => f.pose),
        activePose,
        sharpness,
        sess.focus,
        nowMs - sess.lastCapturedMs,
        { manualSnap },
      );
      sess.lastEval = evalRes;

      if (evalRes.accepted && activePose) {
        const kf = this.captureCurrentSweepKeyframe(sess.frames.length, activePose, detK, rgba);
        sess.frames.push(kf);
        sess.centers.push(getCameraCenterInBoard(activePose));
        sess.lastCapturedMs = nowMs;

        // Progressive live AR preview during 3-shot Single-Model Locate: immediately snap the
        // target unit's preview to the triangulated reticle ray as shots 1 & 2 arrive!
        if (sess.curatedMode === 'single-locate' && sess.targetUnitId) {
          const targetU = this.localState.units.find((u) => u.id === sess.targetUnitId);
          if (targetU) {
            const tri = triangulateReticleTargetOnPlane(sess.frames, targetU.zM + targetU.heightM * 0.4);
            if (tri) {
              sess.focus = {
                centerXM: tri.xM,
                centerYM: tri.yM,
                centerZM: targetU.zM,
                radiusM: sess.focusRadiusM,
                label: targetU.label,
                unitCount: 1,
              };
              targetU.xM = tri.xM;
              targetU.yM = tri.yM;
              this.refreshMergedScene();
            }
          }
        }
      }

      this.syncHoldSweepHud(activePose !== null);
      if (sess.frames.length >= sess.targetShots) {
        void this.finishHoldSyncSweep();
      }
      return;
    }

    // Continuous hold-and-pan sweep mode (enhanced with Laplacian sharpness rejection).
    const sampleStride = 16;
    const sampleLen = Math.floor((detK.width * detK.height) / sampleStride);
    const curLuma = new Uint8Array(sampleLen);
    for (let i = 0; i < sampleLen; i++) {
      const p = i * sampleStride * 4;
      curLuma[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
    }
    let motionDelta = 0;
    if (sess.prevFrameLuma && sess.prevFrameLuma.length === sampleLen) {
      let diff = 0;
      for (let i = 0; i < sampleLen; i++) diff += Math.abs(curLuma[i] - sess.prevFrameLuma[i]);
      motionDelta = diff / sampleLen;
    }
    sess.prevFrameLuma = curLuma;

    if (activePose) {
      if (!sess.focus) {
        sess.focus = computeCameraCenterFloorFocusTarget(
          activePose,
          detK,
          sess.focusRadiusM,
          sess.focusLabel,
          sess.focusUnitCount,
        );
      }
      const camCenter = getCameraCenterInBoard(activePose);
      const sharpEnough = sharpness >= 12 || nowMs - sess.lastCapturedMs > 650;
      if (
        sharpEnough &&
        shouldAcceptHoldSweepFrame(
          sess.centers,
          camCenter,
          sess.lastCapturedMs,
          nowMs,
          motionDelta,
          10,
        )
      ) {
        sess.frames.push(this.captureCurrentSweepKeyframe(sess.frames.length, activePose, detK, rgba));
        sess.centers.push(camCenter);
        sess.lastCapturedMs = nowMs;
      }
    }

    this.syncHoldSweepHud(activePose !== null);

    const elapsedMs = nowMs - sess.startedAtMs;
    if (sess.frames.length >= 10 || elapsedMs >= 6500) {
      void this.finishHoldSyncSweep();
    }
  }

  private syncHoldSweepHud(hasPoseLock: boolean): void {
    const sess = this.holdSyncSession;
    const hud = el<HTMLElement>('sync-guide-hud');
    const controlsEl = el<HTMLElement>('sync-guide-controls');
    const lockEl = el<HTMLElement>('sync-guide-lock');
    if (!sess || !sess.recording) {
      hud.classList.add('hidden');
      hud.classList.remove('is-interactive');
      controlsEl.classList.add('hidden');
      lockEl.classList.add('hidden');
      this.renderer.setSyncFocusGuide(null);
      return;
    }
    hud.classList.remove('hidden');

    if (sess.curatedMode !== null) {
      hud.classList.add('is-interactive');
      controlsEl.classList.remove('hidden');
      lockEl.classList.remove('hidden');
      const liveEval: CuratedViewpointEvaluation = sess.lastEval ?? {
        accepted: false,
        reason: hasPoseLock ? 'too-close-angle' : 'no-tag',
        tagCount: 0,
        reprojErrorPx: 99,
        sharpness: 0,
        elevationDeg: 35,
        angleFromNearestDeg: 0,
      };
      const prompt = formatCuratedCapturePrompt(
        sess.curatedMode,
        sess.frames.length,
        sess.targetShots,
        sess.focusLabel,
        liveEval,
      );
      hud.dataset.tone = prompt.tone;
      el<HTMLElement>('sync-guide-title').textContent = prompt.headline;
      el<HTMLElement>('sync-guide-sub').textContent = prompt.detail;
      lockEl.textContent =
        liveEval.tagCount > 0
          ? `${liveEval.tagCount} tag${liveEval.tagCount === 1 ? '' : 's'} · ${liveEval.reprojErrorPx.toFixed(1)}px`
          : 'No Tag';

      const shotsEl = el<HTMLElement>('sync-guide-shots');
      let pipsHtml = '';
      for (let i = 0; i < sess.targetShots; i++) {
        const cls = i < sess.frames.length ? 'is-done' : i === sess.frames.length ? 'is-next' : '';
        pipsHtml += `<span class="sync-shot-pip ${cls}"></span>`;
      }
      shotsEl.innerHTML = pipsHtml;

      const minFinishShots = sess.curatedMode === 'single-finetune' ? 1 : 2;
      el<HTMLButtonElement>('btn-sync-finish').classList.toggle('hidden', sess.frames.length < minFinishShots);
      this.renderer.setSyncFocusGuide(sess.focus, prompt.tone);
      return;
    }

    hud.classList.remove('is-interactive');
    controlsEl.classList.add('hidden');
    lockEl.classList.add('hidden');
    const stats = computeSweepParallaxStats(sess.frames, sess.focus);
    const prompt = formatHoldSweepPrompt(stats, sess.focus, hasPoseLock);
    hud.dataset.tone = prompt.tone;
    el<HTMLElement>('sync-guide-title').textContent = prompt.headline;
    el<HTMLElement>('sync-guide-sub').textContent = prompt.detail;
    this.renderer.setSyncFocusGuide(sess.focus, prompt.tone);
  }

  private async finishHoldSyncSweep(): Promise<void> {
    const sess = this.holdSyncSession;
    if (!sess) return;
    sess.recording = false;
    this.holdSyncSession = null;

    el<HTMLButtonElement>('btn-sync-sweep').classList.remove('is-recording');
    const hud = el<HTMLElement>('sync-guide-hud');
    hud.classList.add('hidden');
    hud.classList.remove('is-interactive');
    el<HTMLElement>('sync-guide-controls').classList.add('hidden');
    el<HTMLElement>('sync-guide-lock').classList.add('hidden');
    this.renderer.setSyncFocusGuide(null);

    if (this.sweeping) return;
    const localizationMode =
      sess.curatedMode === 'single-finetune'
        ? 'finetune'
        : sess.curatedMode === 'single-locate'
          ? 'single-reticle'
          : 'full';
    const targetU = sess.targetUnitId
      ? this.localState.units.find((u) => u.id === sess.targetUnitId)
      : undefined;
    const reticleSeedM =
      localizationMode === 'single-reticle' && targetU
        ? (() => {
            const tri = triangulateReticleTargetOnPlane(sess.frames, targetU.zM + targetU.heightM * 0.4);
            return tri ? { xM: tri.xM, yM: tri.yM, zM: targetU.zM } : undefined;
          })()
        : undefined;
    await this.processLocalizationSweep(sess.frames, {
      localizationMode,
      reticleSeedM,
      overrideSelectedUnitIds: sess.targetUnitId && localizationMode !== 'full' ? [sess.targetUnitId] : undefined,
    });
    this.updateArViewportDisplay();
  }

  private async runSyncSweep(): Promise<void> {
    if (this.sweeping || this.holdSyncSession) return;
    if (this.viewMode !== 'ar') {
      this.toast('Switch to Live AR to locate & sync physical minis.');
      return;
    }
    if (this.localState.units.length === 0) {
      this.toast('No models placed on the board yet — open Models and tap Place first.', 4200);
      return;
    }

    const focus = computeCameraCenterFloorFocusTarget(
      this.latestInstantPose ?? this.latestRawPose,
      this.latestDetIntrinsics,
      0.095,
      'target area',
      this.localState.units.length,
    );
    this.renderer.setSyncFocusGuide(focus, 'need-pan');
    const syncBtn = el<HTMLButtonElement>('btn-sync-sweep');
    syncBtn.classList.add('is-syncing');
    syncBtn.disabled = true;
    this.sweeping = true;
    let frames: SweepKeyframe[] = [];
    try {
      frames = await this.recordCalibratedSweep(7, 1900);
    } finally {
      this.renderer.setSyncFocusGuide(null);
      this.sweeping = false;
      syncBtn.classList.remove('is-syncing');
      syncBtn.disabled = false;
    }
    await this.processLocalizationSweep(frames);
  }

  private async processLocalizationSweep(
    sweepFrames: SweepKeyframe[],
    modeOpts?: {
      localizationMode?: 'full' | 'single-reticle' | 'finetune';
      reticleSeedM?: { xM: number; yM: number; zM?: number };
      overrideSelectedUnitIds?: string[];
    },
  ): Promise<void> {
    if (this.sweeping) return;
    const localizationMode = modeOpts?.localizationMode ?? 'full';
    const minFramesRequired = localizationMode === 'finetune' ? 1 : 2;
    const syncBtn = el<HTMLButtonElement>('btn-sync-sweep');
    syncBtn.classList.add('is-syncing');
    syncBtn.disabled = true;
    this.sweeping = true;
    try {
      if (sweepFrames.length < minFramesRequired) {
        this.debugRecorder.recordEvent('sync_sweep_failed', `Insufficient locked sweep frames (${sweepFrames.length})`, {
          capturedFrames: sweepFrames.length,
        });
        this.toast(
          minFramesRequired === 1
            ? 'Need at least 1 AprilTag-locked photo to fine-tune pose.'
            : 'Need at least 2 tag/SLAM-locked frames — point briefly at an AprilTag.',
        );
        return;
      }

      const supportPlanes: SupportPlane[] = [];
      for (const piece of this.localState.terrain) {
        supportPlanes.push(...piece.supportPlanes);
      }

      // Populate lightweight sRGB color signatures for loaded custom GLBs before matching.
      const candidateAssets = this.localState.assets.map((a) => {
        if (a.colorSignature || !a.glbHash) return a;
        const sig = this.renderer.getGlbColorSignature(a.glbHash);
        return sig ? { ...a, colorSignature: sig } : a;
      });
      const existingSnapshot = this.localState.units.map((u) => {
        if (u.colorSignature || !u.glbHash) return { ...u };
        const sig = this.renderer.getGlbColorSignature(u.glbHash);
        return sig ? { ...u, colorSignature: sig } : { ...u };
      });
      const selectedUnitIds =
        modeOpts?.overrideSelectedUnitIds ??
        this.selectedPieces.filter((p) => p.kind === 'unit').map((p) => p.id);
      const collectDebug = this.debugRecorder.enabled;
      const req: TerrainAwareLocalizationRequest = {
        jobId: `job-${Date.now()}`,
        siteId: this.siteId,
        boardPresetId: this.localState.boardPresetId,
        supportPlanes,
        terrainPieces: this.localState.terrain,
        baselineFrames: localizationMode === 'finetune' ? [] : this.baselineFrames.slice(-12),
        sweepFrames: sweepFrames as TerrainAwareSweepKeyframe[],
        candidateAssets,
        existingUnits: existingSnapshot,
        selectedUnitIds: selectedUnitIds.length > 0 ? selectedUnitIds : undefined,
        useDinov2: el<HTMLInputElement>('chk-use-dinov2').checked,
        ...(collectDebug ? { collectDebugTrace: true } : {}),
      };

      const targetPref = el<HTMLSelectElement>('select-compute-target').value;
      const computePeers = this.p2p.getComputePeers();
      const useNeuralOpt = el<HTMLInputElement>('chk-use-neural-scan').checked;
      let result;

      if (targetPref === 'auto' && computePeers.length > 0 && localizationMode === 'full') {
        const peer = computePeers[0];
        this.log(`Sending localization job ${req.jobId} -> Desktop Compute Peer ${peer.siteName}`);
        result = await this.p2p.runRemoteCompute(req, peer.peerId);
      } else {
        const renderedTerrain =
          localizationMode === 'finetune'
            ? []
            : await this.renderer.renderTerrainDepthAndRgbViews(
                sweepFrames.map((sf) => ({
                  width: sf.width,
                  height: sf.height,
                  pose: sf.pose,
                  intrinsics: sf.intrinsics,
                })),
                this.localState.siteId,
              );
        const neuralExtra =
          localizationMode === 'finetune'
            ? null
            : await this.computeOptionalSweepNeuralDepthAndMattes(sweepFrames);
        const splatBuffersByKey = this.collectSplatBuffersMap(candidateAssets, existingSnapshot);
        result = await executeLocalizationJob(
          req,
          this.dinoMatcher,
          this.renderer.isWebGpuSupported ? 'local-webgpu' : 'local-cpu',
          (msg) => this.log(msg),
          {
            terrainPieces: this.localState.terrain,
            terrainDepthByFrame: renderedTerrain.length ? renderedTerrain.map((r) => r.terrainDepthM) : undefined,
            terrainRgbByFrame: renderedTerrain.length ? renderedTerrain.map((r) => r.terrainRgb) : undefined,
            depthMapByFrame: neuralExtra?.depthMaps,
            alphaMaskByFrame: neuralExtra?.alphaMasks,
            splatBuffersByKey,
            localizationMode,
            reticleSeedM: modeOpts?.reticleSeedM,
            useWebGpuRefiner: this.renderer.isWebGpuSupported,
            useXfeatPnp: useNeuralOpt && localizationMode !== 'finetune',
            usePromptedSegmentation: useNeuralOpt && localizationMode !== 'finetune',
            refineMasksWithMatting: true,
            useRenderCompare: true,
            collectDebugTrace: collectDebug,
          },
        );
      }

      // Strictly preserve board inventory: never allow localization to add, remove, or swap model types.
      const updatesById = new Map(result.units.map((u) => [u.id, u]));
      const syncNow = Date.now();
      let relocatedCount = 0;
      this.localState.units = this.localState.units.map((existing) => {
        const updated = updatesById.get(existing.id);
        if (!updated) return existing;
        const moved =
          Math.hypot(updated.xM - existing.xM, updated.yM - existing.yM, updated.zM - existing.zM) > 1e-4 ||
          Math.abs(updated.yawRad - existing.yawRad) > 1e-3 ||
          updated.confidence !== existing.confidence;
        if (moved) relocatedCount++;
        return {
          ...existing,
          xM: updated.xM,
          yM: updated.yM,
          zM: updated.zM,
          yawRad: updated.yawRad,
          confidence: updated.confidence,
          updatedAt: syncNow,
        };
      });
      this.hasLocalBoardEdits = true;

      const reportedMatched = result.diagnostics.matchedUnits ?? relocatedCount;
      this.debugRecorder.recordEvent(
        'sync_sweep',
        `Locate/Sync updated ${reportedMatched}/${this.localState.units.length} placed units in ${result.elapsedMs}ms`,
        {
          computeBackend: result.computeBackend,
          elapsedMs: result.elapsedMs,
          framesUsed: result.diagnostics.framesUsed,
          foregroundPixelsAvg: result.diagnostics.foregroundPixelsAvg,
          clustersFound: result.diagnostics.clustersFound,
          matchedUnits: reportedMatched,
          selectedUnitCount: selectedUnitIds.length,
          dinov2Used: result.diagnostics.dinov2Used,
          searchBoundsM: result.diagnostics.searchBoundsM,
          baselineMatchedFrames: result.diagnostics.baselineMatchedFrames,
          camSpreadM: result.diagnostics.camSpreadM,
          clusters: result.diagnostics.clusters,
          unitCount: this.localState.units.length,
        },
      );

      if (this.debugRecorder.enabled) {
        const glbBlobsByHash = await this.collectGlbBlobsByHash(candidateAssets, existingSnapshot, this.localState.terrain);
        this.debugRecorder.recordLocalization({
          jobId: req.jobId,
          siteId: req.siteId,
          boardPresetId: req.boardPresetId,
          useDinov2: req.useDinov2,
          computeBackend: result.computeBackend,
          elapsedMs: result.elapsedMs,
          supportPlanes,
          terrainPieces: this.localState.terrain,
          baselineFrames: req.baselineFrames,
          sweepFrames: req.sweepFrames,
          existingUnits: existingSnapshot,
          selectedUnitIds,
          candidateAssets,
          resultUnits: result.units,
          diagnostics: result.diagnostics,
          debugTrace: result.debugTrace,
          glbBlobsByHash,
        });
        this.syncDebugUi();
      }

      if (reportedMatched === 0) {
        this.log(
          `Locate/Sync found 0 matching clusters (clusters=${result.diagnostics.clustersFound}, avg ${result.diagnostics.foregroundPixelsAvg} fg px) — kept all ${this.localState.units.length} board units unchanged.`,
        );
        const hint =
          result.diagnostics.foregroundPixelsAvg < 80
            ? 'Low foreground pixels — capture Baseline in Terrain menu or move closer.'
            : 'Hold Sync & pan further around the glowing ring while keeping units in view.';
        this.toast(`0 models matched (avg ${result.diagnostics.foregroundPixelsAvg} fg px). ${hint}`, 4600);
        return;
      }

      await this.commitLocalState();
      this.syncUiFromState();
      this.log(
        `Relocated ${reportedMatched}/${this.localState.units.length} placed unit(s) via ${result.computeBackend} in ${result.elapsedMs}ms (DINOv2: ${result.diagnostics.dinov2Used}).`,
      );
    } catch (err) {
      this.log(`[Sync Error] ${err instanceof Error ? err.message : String(err)}`);
      this.toast(`Sync failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      this.promoteBestSweepFrameToSnapshot(sweepFrames);
      this.sweeping = false;
      syncBtn.classList.remove('is-syncing');
      syncBtn.disabled = false;
      this.updateArViewportDisplay();
    }
  }

  private captureCurrentSweepKeyframe(
    frameIndex: number,
    pose: BoardCameraPose,
    detK: CameraIntrinsics,
    exactRgba?: Uint8ClampedArray,
  ): SweepKeyframe {
    const scaled = computeScaledSweepTarget(
      this.videoEl.videoWidth,
      this.videoEl.videoHeight,
      detK.width,
      detK.height,
      detK,
      720,
    );
    let width = scaled.width;
    let height = scaled.height;
    let frameIntrinsics: CameraIntrinsics = {
      ...scaled.intrinsics,
      ...(detK.k1 !== undefined ? { k1: detK.k1 } : {}),
      ...(detK.k2 !== undefined ? { k2: detK.k2 } : {}),
    };
    let frameDataUrl: string;
    if (this.sweepCtx && scaled.width > detK.width && this.videoEl.readyState >= 2) {
      if (this.sweepCanvas.width !== scaled.width || this.sweepCanvas.height !== scaled.height) {
        this.sweepCanvas.width = scaled.width;
        this.sweepCanvas.height = scaled.height;
      }
      this.sweepCtx.drawImage(this.videoEl, 0, 0, scaled.width, scaled.height);
      frameDataUrl = this.sweepCanvas.toDataURL('image/jpeg', 0.86);
    } else if (exactRgba && this.detCtx && exactRgba.length === detK.width * detK.height * 4) {
      width = detK.width;
      height = detK.height;
      frameIntrinsics = { ...detK };
      if (this.detCanvas.width !== detK.width || this.detCanvas.height !== detK.height) {
        this.detCanvas.width = detK.width;
        this.detCanvas.height = detK.height;
      }
      const imgData = this.detCtx.createImageData(detK.width, detK.height);
      imgData.data.set(exactRgba);
      this.detCtx.putImageData(imgData, 0, 0);
      frameDataUrl = this.detCanvas.toDataURL('image/jpeg', 0.86);
    } else if (this.sweepCtx && this.videoEl.readyState >= 2) {
      if (this.sweepCanvas.width !== scaled.width || this.sweepCanvas.height !== scaled.height) {
        this.sweepCanvas.width = scaled.width;
        this.sweepCanvas.height = scaled.height;
      }
      this.sweepCtx.drawImage(this.videoEl, 0, 0, scaled.width, scaled.height);
      frameDataUrl = this.sweepCanvas.toDataURL('image/jpeg', 0.86);
    } else if (this.detCtx && this.videoEl.readyState >= 2) {
      if (this.detCanvas.width !== scaled.width || this.detCanvas.height !== scaled.height) {
        this.detCanvas.width = scaled.width;
        this.detCanvas.height = scaled.height;
      }
      this.detCtx.drawImage(this.videoEl, 0, 0, scaled.width, scaled.height);
      frameDataUrl = this.detCanvas.toDataURL('image/jpeg', 0.86);
    } else {
      frameDataUrl = this.detCanvas.toDataURL('image/jpeg', 0.86);
    }
    return {
      frameIndex,
      width,
      height,
      intrinsics: frameIntrinsics,
      pose: {
        ...pose,
        R: pose.R.slice(),
        t: [...pose.t] as [number, number, number],
        visibleTagIds: pose.visibleTagIds.slice(),
      },
      jpegDataUrl: frameDataUrl,
    };
  }

  private async computeOptionalSweepNeuralDepthAndMattes(
    sweepFrames: SweepKeyframe[],
  ): Promise<{ depthMaps?: Array<Float32Array | undefined>; alphaMasks?: Array<Float32Array | undefined> } | null> {
    if (!this.renderer.isWebGpuSupported || !el<HTMLInputElement>('chk-use-neural-scan').checked) {
      return null;
    }
    // Multi-view sweeps with >= 8 cm camera baseline already triangulate 3D geometry accurately
    // via space carving + 3DGS refinement; running per-frame monocular Depth Anything V2 on
    // mobile WebGPU adds 30-50s of latency and timeouts with no benefit.
    if (sweepFrames.length >= 3) {
      let maxSpreadM = 0;
      const centers = sweepFrames.map((sf) => getCameraCenterInBoard(sf.pose));
      for (let i = 0; i < centers.length; i++) {
        for (let j = i + 1; j < centers.length; j++) {
          const d = Math.hypot(
            centers[i][0] - centers[j][0],
            centers[i][1] - centers[j][1],
            centers[i][2] - centers[j][2],
          );
          if (d > maxSpreadM) maxSpreadM = d;
        }
      }
      if (maxSpreadM >= 0.08) {
        return null;
      }
    }
    const estimator = getSharedDepthEstimator();
    if (typeof navigator !== 'undefined' && navigator.onLine === false && !estimator.isReady) {
      return null;
    }
    try {
      // Single-view RMBG-1.4 background removal on full uncropped sweep frames latches onto AprilTags
      // or single objects and zeroes out tabletop miniatures; skip RMBG here and use multi-view
      // terrain-aware subtraction + local GrabCut matting in miniLocalizer instead.
      const depthBackend = await withTimeout(estimator.ensureLoaded(), 5000);
      if (depthBackend !== 'webgpu') {
        return null;
      }

      const preset = getBoardPreset(this.localState.boardPresetId);
      const boardTags = getBoardTrackingTags(preset);
      const boardVolume: ScanVolume = {
        centerXM: 0,
        centerYM: 0,
        baseZM: 0,
        radiusM: Math.max(preset.playWidthM, preset.playDepthM) * 0.5,
        heightM: 0.25,
      };

      // For stationary / low-parallax sweeps, estimate depth on at most 2 key frames and bail out
      // on the first timeout so zombie WebGPU jobs never pile up and throttle DINOv2.
      const depthMaps: Array<Float32Array | undefined> = new Array(sweepFrames.length).fill(undefined);
      const targetIdxs =
        sweepFrames.length <= 2 ? sweepFrames.map((_, i) => i) : [0, sweepFrames.length - 1];
      for (const idx of targetIdxs) {
        const sf = sweepFrames[idx];
        const rgba = await decodeJpegDataUrlToRgba(sf.jpegDataUrl, sf.width, sf.height);
        const viewRes = await withTimeout(
          estimator.estimateViewDepth(
            {
              azimuthDeg: 0,
              elevationDeg: 35,
              width: sf.width,
              height: sf.height,
              rgba,
              intrinsics: sf.intrinsics,
              pose: sf.pose,
            },
            boardVolume,
            boardTags,
          ),
          3500,
        );
        if (!viewRes?.metricDepth) {
          break;
        }
        depthMaps[idx] = viewRes.metricDepth;
      }
      return depthMaps.some(Boolean) ? { depthMaps } : null;
    } catch {
      return null;
    }
  }

  private async recordCalibratedSweep(
    targetCount: number,
    durationMs: number,
    label?: string,
  ): Promise<SweepKeyframe[]> {
    const frames: SweepKeyframe[] = [];
    const minSpacingMs = Math.max(150, Math.floor(durationMs / targetCount));
    const deadlineMs = performance.now() + durationMs + 700;
    let lastCapturedMs = 0;

    while (frames.length < targetCount && performance.now() < deadlineMs) {
      const now = performance.now();
      const pose = this.latestInstantPose ?? this.latestRawPose;
      if (pose && this.latestDetIntrinsics && this.latestDetIntrinsics.width > 0 && now - lastCapturedMs >= minSpacingMs) {
        lastCapturedMs = now;
        frames.push(this.captureCurrentSweepKeyframe(frames.length, pose, this.latestDetIntrinsics));
        if (label) {
          this.toast(`${label} (${frames.length}/${targetCount})...`);
        }
      }
      await new Promise((r) => setTimeout(r, 75));
    }
    return frames;
  }

  private async collectGlbBlobsByHash(
    ...groups: ReadonlyArray<ReadonlyArray<{ glbHash?: string }> | undefined>
  ): Promise<Record<string, ArrayBuffer>> {
    const hashes = new Set<string>();
    for (const grp of groups) {
      if (!grp) continue;
      for (const item of grp) {
        if (item.glbHash) hashes.add(item.glbHash);
      }
    }
    const out: Record<string, ArrayBuffer> = {};
    for (const hash of hashes) {
      try {
        const blob = await loadGlbBlob(hash);
        if (blob && blob.byteLength > 0) {
          out[hash] = blob;
        }
      } catch {
        // Ignore missing/unreadable IndexedDB entry when exporting offline debug bundle.
      }
    }
    return out;
  }

  private collectSplatBuffersMap(
    candidateAssets: ReadonlyArray<{ id: string; glbHash?: string }>,
    existingUnits?: ReadonlyArray<{ assetId: string; glbHash?: string }>,
  ): Map<string, RawGaussianSplatBuffers> {
    const out = new Map<string, RawGaussianSplatBuffers>();
    const addKey = (key: string | undefined, hash: string | undefined) => {
      if (!key || !hash) return;
      const buf = this.renderer.getRegisteredSplatBuffers(hash);
      if (buf && buf.count > 0) out.set(key, buf);
    };
    for (const a of candidateAssets) {
      addKey(a.glbHash, a.glbHash);
      addKey(a.id, a.glbHash);
    }
    if (existingUnits) {
      for (const u of existingUnits) {
        addKey(u.glbHash, u.glbHash);
        addKey(u.assetId, u.glbHash);
      }
    }
    return out;
  }

  private async handleIncomingComputeJob(
    req: LocalizationRequest,
    peerId: string,
  ): Promise<LocalizationResult> {
    this.log(`Compute Peer received job ${req.jobId} (${req.sweepFrames.length} frames) from ${peerId.slice(0, 8)}...`);
    this.toast(`Processing remote sweep (${req.sweepFrames.length} frames) on this GPU...`);
    const terrainReq = req as TerrainAwareLocalizationRequest;
    const remoteTerrain = terrainReq.terrainPieces ?? this.remoteStates.get(req.siteId)?.terrain ?? [];
    const renderedTerrain = await this.renderer.renderTerrainDepthAndRgbViews(
      req.sweepFrames.map((sf) => ({
        width: sf.width,
        height: sf.height,
        pose: sf.pose,
        intrinsics: sf.intrinsics,
      })),
      {
        siteId: req.siteId,
        terrainPieces: remoteTerrain,
        siteColorHex: this.remoteStates.get(req.siteId)?.colorHex ?? '#64748b',
      },
    );
    const splatBuffersByKey = this.collectSplatBuffersMap(req.candidateAssets, req.existingUnits);
    const res = await executeLocalizationJob(
      terrainReq,
      this.dinoMatcher,
      'desktop-peer',
      (m) => this.log(`[Compute] ${m}`),
      {
        terrainPieces: remoteTerrain,
        terrainDepthByFrame: renderedTerrain.map((r) => r.terrainDepthM),
        terrainRgbByFrame: renderedTerrain.map((r) => r.terrainRgb),
        splatBuffersByKey,
        refineMasksWithMatting: true,
        useRenderCompare: true,
        collectDebugTrace: Boolean(terrainReq.collectDebugTrace || this.debugRecorder.enabled),
      },
    );
    this.log(`Compute job ${req.jobId} finished in ${res.elapsedMs}ms (${res.units.length} units).`);
    this.toast(`Served remote phone: ${res.units.length} minis in ${res.elapsedMs}ms.`);
    return res;
  }

  private async handleIncomingScanComputeJob(
    req: RemoteScanRequest,
    peerId: string,
  ): Promise<RemoteScanResult> {
    this.log(`Compute Peer received 3D scan "${req.name}" (${req.views.length} views) from ${peerId.slice(0, 8)}...`);
    this.toast(`Reconstructing "${req.name}" (${req.views.length} views) on Desktop GPU...`);
    const views: OrbitScanView[] = [];
    for (const rv of req.views) {
      const rgba = await decodeJpegDataUrlToRgba(rv.jpegDataUrl, rv.width, rv.height);
      views.push({
        azimuthDeg: rv.azimuthDeg,
        elevationDeg: rv.elevationDeg,
        width: rv.width,
        height: rv.height,
        rgba,
        intrinsics: rv.intrinsics,
        pose: rv.pose,
        detectedTags: rv.detectedTags as DetectedAprilTag[] | undefined,
      });
    }
    const outputFormat = req.options?.outputFormat ?? 'gaussian-splat';
    const allowNeuralPrecompute = outputFormat !== 'gaussian-splat' && this.renderer.isWebGpuSupported;
    const result = await runOrbitScanReconstruction(views, req.volume, req.kind, req.name, {
      outputFormat,
      tagSpecs: req.tagSpecs,
      adaptiveResolution: req.options?.adaptiveResolution ?? true,
      useNeuralMatting: outputFormat === 'gaussian-splat' ? false : (req.options?.useNeuralMatting ?? allowNeuralPrecompute),
      useDepthEstimation: outputFormat === 'gaussian-splat' ? false : (req.options?.useDepthEstimation ?? allowNeuralPrecompute),
      usePhotometricCarving: req.options?.usePhotometricCarving ?? true,
      bakeUvTexture: req.options?.bakeUvTexture ?? true,
      textureSize: req.options?.textureSize,
      onProgress: (m) => this.log(`[Scan Compute] ${m}`),
    });
    this.log(`Served 3D scan "${req.name}" in ${result.elapsedMs}ms (${result.reconstructionMode ?? 'gaussian-splat'}).`);
    this.toast(`Served remote 3D scan "${req.name}" in ${result.elapsedMs}ms.`);
    return {
      jobId: req.jobId,
      kind: req.kind,
      name: req.name,
      baseId: req.baseId,
      baseRotationDeg: req.baseRotationDeg,
      usingCoaster: req.usingCoaster,
      volume: req.volume,
      glbBase64: arrayBufferToBase64(result.glbBuffer),
      supportPlanes: result.supportPlanes,
      sizeM: result.meshData.sizeM,
      vertexCount: result.meshData.vertexCount,
      triangleCount: result.meshData.triangleCount,
      occupiedVoxels: result.meshData.occupiedVoxels,
      calibratedFovDeg: result.calibratedFovDeg,
      elapsedMs: result.elapsedMs,
      reconstructionMode: result.reconstructionMode,
    };
  }

  private async preloadDinov2(): Promise<void> {
    const statusEl = el<HTMLParagraphElement>('dinov2-status');
    try {
      const backend = await this.dinoMatcher.ensureLoaded((msg) => {
        statusEl.textContent = msg;
        this.log(msg);
      });
      statusEl.textContent = `Ready on ${backend.toUpperCase()} (Xenova/dinov2-small).`;
      this.toast(`DINOv2-ViT-S ready on ${backend.toUpperCase()}!`);
    } catch (err) {
      statusEl.textContent = `Load error: ${err instanceof Error ? err.message : String(err)}`;
    }
  }

  private scheduleAutoIndexMissingUnits(): void {
    const ids = this.localState.assets
      .filter(
        (a) =>
          (!a.templates || a.templates.length === 0) &&
          (Boolean(a.glbHash) || this.localState.units.some((u) => u.assetId === a.id)),
      )
      .map((a) => a.id);
    this.scheduleAutoIndex(ids);
  }

  private scheduleAutoIndex(assetIds: string[], force = false): void {
    if (!el<HTMLInputElement>('chk-use-dinov2').checked) return;
    let added = false;
    for (const id of assetIds) {
      const asset = this.localState.assets.find((a) => a.id === id);
      if (!asset) continue;
      if (asset.glbHash && !this.renderer.getRegisteredGlb(asset.glbHash)) continue;
      if (force) {
        asset.templates = undefined;
      } else if (asset.templates && asset.templates.length > 0) {
        continue;
      }
      if (!this.autoIndexQueue.includes(id)) {
        this.autoIndexQueue.push(id);
        added = true;
      }
    }
    if (added && !this.autoIndexPumping) {
      void this.pumpAutoIndexQueue();
    }
  }

  private async pumpAutoIndexQueue(): Promise<void> {
    if (this.autoIndexPumping) return;
    this.autoIndexPumping = true;
    try {
      while (this.autoIndexQueue.length > 0) {
        if (!el<HTMLInputElement>('chk-use-dinov2').checked) {
          this.autoIndexQueue.length = 0;
          break;
        }
        if (this.indexingAsset) {
          await new Promise((r) => setTimeout(r, 150));
          continue;
        }
        const nextId = this.autoIndexQueue.shift()!;
        const asset = this.localState.assets.find((a) => a.id === nextId);
        if (!asset || (asset.templates && asset.templates.length > 0)) continue;
        if (asset.glbHash && !this.renderer.getRegisteredGlb(asset.glbHash)) continue;
        await this.indexAssetTemplates(nextId, { silent: true });
      }
    } finally {
      this.autoIndexPumping = false;
    }
  }

  private async indexAssetTemplates(assetId: string, options: { silent?: boolean } = {}): Promise<void> {
    if (this.indexingAsset) {
      if (!options.silent) this.toast('DINOv2 indexing already in progress...');
      return;
    }
    const asset = this.localState.assets.find((a) => a.id === assetId);
    if (!asset) {
      if (!options.silent) this.toast('No unit asset selected to index.');
      return;
    }
    if (asset.glbHash && !this.renderer.getRegisteredGlb(asset.glbHash)) {
      if (!options.silent) this.toast('Waiting for 3D .GLB mesh to finish loading before indexing.');
      return;
    }

    this.indexingAsset = true;
    const inlineStatus = el<HTMLParagraphElement>('index-inline-status');
    const viewerProg = el<HTMLDivElement>('viewer-progress');

    const reportProgress = (msg: string, notifyToast = !options.silent) => {
      if (notifyToast) this.toast(msg);
      inlineStatus.textContent = msg;
      if (this.viewerTarget?.kind === 'unit' && this.viewerTarget.id === assetId) {
        viewerProg.textContent = msg;
        viewerProg.classList.remove('hidden');
      }
    };

    reportProgress(`Auto-indexing DINOv2 views for "${asset.name}"...`, !options.silent);

    try {
      await this.dinoMatcher.ensureLoaded((m) => {
        reportProgress(m, false);
        this.log(m);
      });

      const previewUnit: PlacedUnit = {
        id: 'preview',
        siteId: this.siteId,
        assetId: asset.id,
        label: asset.name,
        xM: 0,
        yM: 0,
        zM: 0,
        yawRad: 0,
        baseId: asset.baseId,
        baseRotationDeg: asset.baseRotationDeg ?? 0,
        heightM: asset.heightM,
        footprintWidthM: asset.footprintWidthM,
        footprintDepthM: asset.footprintDepthM,
        colorHex: asset.colorHex,
        silhouette: asset.silhouette,
        glbHash: asset.glbHash,
        confidence: 1,
      };

      reportProgress(`Rendering 16 canonical angles & depth maps for "${asset.name}"...`, false);
      await new Promise((r) => setTimeout(r, 20));
      const views = await this.renderer.renderAssetTemplateViews(previewUnit, [28, 56], 8, 160);
      const templates = [];
      for (let i = 0; i < views.length; i++) {
        reportProgress(`Embedding FoundPose patches ${i + 1}/${views.length} for "${asset.name}"...`, false);
        await new Promise((r) => setTimeout(r, 0));
        const view = views[i];
        const patchRes = await this.dinoMatcher.embedCanvasWithPatches(view.canvas);
        const { patchPoints, patchForegroundFrac } = samplePatch3dCentroids(
          view.xyzLocalM,
          view.alphaMask,
          view.canvas.width,
          view.canvas.height,
          patchRes.gridSize,
        );
        templates.push({
          elevationDeg: view.elevationDeg,
          yawRad: view.yawRad,
          embedding: patchRes.embedding,
          patchGridSize: patchRes.gridSize,
          patchTokens: roundFloatArray(patchRes.patchTokens, 4),
          patchPoints: roundFloatArray(patchPoints, 4),
          patchMask: patchForegroundFrac.map((f) => (f > 0.15 ? 1 : 0)),
        });
      }

      asset.templates = templates;
      await this.commitLocalState();
      this.syncUiFromState();
      if (this.viewerTarget?.kind === 'unit' && this.viewerTarget.id === assetId) {
        // Update only metadata/progress without calling openModelViewer(), so live form edits aren't overwritten!
        this.previewViewerBaseEdits();
      }

      const doneMsg = `Indexed ${templates.length} DINOv2 views for "${asset.name}" (${this.dinoMatcher.activeBackend.toUpperCase()})!`;
      reportProgress(doneMsg, true);
      this.log(doneMsg);
    } catch (err) {
      const errMsg = `DINOv2 indexing failed: ${err instanceof Error ? err.message : String(err)}`;
      reportProgress(errMsg, !options.silent);
      this.log(errMsg);
    } finally {
      this.indexingAsset = false;
    }
  }

  private openModelViewer(target: { kind: 'unit'; id: string } | { kind: 'terrain'; id: string }): void {
    // Shut down live camera hardware while inspecting models in the 3D viewer modal.
    if (this.cameraStream) {
      this.resumeArAfterViewer = this.viewMode === 'ar';
      this.stopCamera();
      this.videoEl.classList.remove('active');
      this.clearTagOverlay();
    }

    const modal = el<HTMLDivElement>('model-viewer-modal');
    const titleEl = el<HTMLElement>('viewer-title');
    const metaEl = el<HTMLDivElement>('viewer-meta');
    const nameInput = el<HTMLInputElement>('input-viewer-name');
    const baseEditor = el<HTMLDivElement>('viewer-base-editor');
    const dlBtn = el<HTMLButtonElement>('btn-viewer-download');
    const upgBtn = el<HTMLButtonElement>('btn-viewer-upgrade-scan');
    const progEl = el<HTMLDivElement>('viewer-progress');
    progEl.classList.add('hidden');

    if (target.kind === 'unit') {
      const asset = this.localState.assets.find((a) => a.id === target.id);
      if (!asset) return;
      this.viewerTarget = target;
      modal.classList.remove('hidden');
      baseEditor.classList.remove('hidden');

      const cfg = parseBaseConfig(asset.baseId, asset.baseRotationDeg ?? 0);
      el<HTMLInputElement>('input-viewer-base-diam').value = String(Math.round(cfg.radiusMm * 20) / 10);
      el<HTMLInputElement>('input-viewer-base-length').value = String(cfg.ellipseLengthMm);
      el<HTMLInputElement>('input-viewer-base-width').value = String(cfg.ellipseWidthMm);
      el<HTMLInputElement>('input-viewer-base-rot-range').value = String(Math.round(cfg.rotationDeg));
      el<HTMLInputElement>('input-viewer-base-rot-num').value = String(Math.round(cfg.rotationDeg));
      this.setViewerBaseShape(cfg.shape);

      const glb = asset.glbHash ? this.renderer.getRegisteredGlb(asset.glbHash) : null;
      const dims = this.modelViewer.showUnitAsset(asset, glb, false);
      const modelFmt = this.getModelFormatLabel(asset.glbHash, asset.reconstructionMode);
      titleEl.textContent = `Edit Unit · ${asset.name}`;
      nameInput.value = asset.name;
      const updatedSuffix = asset.glbHash && asset.updatedAt ? ` · Updated ${formatShortTimestamp(asset.updatedAt)}` : '';
      metaEl.textContent =
        `${modelFmt} · ${formatBaseSummary(asset.baseId, asset.baseRotationDeg)} · ${(dims[0] * 1000).toFixed(0)}×${(dims[1] * 1000).toFixed(0)}×${(dims[2] * 1000).toFixed(0)} mm · ` +
        (asset.templates?.length ? `${asset.templates.length} DINOv2 views` : 'Auto-indexing...') +
        updatedSuffix;
      dlBtn.classList.toggle('hidden', !asset.glbHash);
      const hasArchive = Boolean(asset.scanArchiveId && this.knownScanArchiveIds.has(asset.scanArchiveId));
      upgBtn.classList.toggle('hidden', !hasArchive);
      upgBtn.textContent = modelFmt === '2DGS Splat' ? 'Rebuild from Raw Scan' : 'Upgrade -> 2DGS Splat';
    } else {
      const piece = this.localState.terrain.find((t) => t.id === target.id);
      if (!piece) return;
      this.viewerTarget = target;
      modal.classList.remove('hidden');
      baseEditor.classList.add('hidden');
      const glb = piece.glbHash ? this.renderer.getRegisteredGlb(piece.glbHash) : null;
      const dims = this.modelViewer.showTerrainPiece(piece, this.localState.colorHex, glb);
      const modelFmt = this.getModelFormatLabel(piece.glbHash, piece.reconstructionMode, piece.kind);
      titleEl.textContent = `Edit Terrain · ${piece.name}`;
      nameInput.value = piece.name;
      const updatedSuffix = piece.glbHash && piece.updatedAt ? ` · Updated ${formatShortTimestamp(piece.updatedAt)}` : '';
      metaEl.textContent =
        `${modelFmt} · ${(dims[0] * 1000).toFixed(0)}×${(dims[1] * 1000).toFixed(0)}×${(dims[2] * 1000).toFixed(0)} mm · ` +
        `${piece.supportPlanes.length} elevated support floor${piece.supportPlanes.length === 1 ? '' : 's'}${updatedSuffix}`;
      dlBtn.classList.toggle('hidden', !piece.glbHash);
      const hasArchive = Boolean(piece.scanArchiveId && this.knownScanArchiveIds.has(piece.scanArchiveId));
      upgBtn.classList.toggle('hidden', !hasArchive);
      upgBtn.textContent = modelFmt === '2DGS Splat' ? 'Rebuild from Raw Scan' : 'Upgrade -> 2DGS Splat';
    }
  }

  private previewViewerBaseEdits(): void {
    if (this.viewerTarget?.kind !== 'unit') return;
    const asset = this.localState.assets.find((a) => a.id === this.viewerTarget!.id);
    if (!asset) return;
    const { baseId, baseRotationDeg } = this.readViewerBaseConfig();
    const previewAsset: UnitAssetMeta = { ...asset, baseId, baseRotationDeg };
    const glb = asset.glbHash ? this.renderer.getRegisteredGlb(asset.glbHash) : null;
    const dims = this.modelViewer.showUnitAsset(previewAsset, glb, true);
    el<HTMLDivElement>('viewer-meta').textContent =
      `${formatBaseSummary(baseId, baseRotationDeg)} · ${(dims[0] * 1000).toFixed(0)}×${(dims[1] * 1000).toFixed(0)}×${(dims[2] * 1000).toFixed(0)} mm · ` +
      (asset.templates?.length ? `${asset.templates.length} DINOv2 views` : 'Not DINOv2 indexed');
  }

  private closeModelViewer(): void {
    this.modelViewer.stop();
    this.viewerTarget = null;
    el<HTMLDivElement>('model-viewer-modal').classList.add('hidden');
    if (this.resumeArAfterViewer && this.viewMode === 'ar' && !this.resumeArAfterDrawer) {
      this.resumeArAfterViewer = false;
      void this.resumeCameraAfterForeground();
    }
  }

  private async handleViewerSave(): Promise<void> {
    if (!this.viewerTarget) return;
    const newName = el<HTMLInputElement>('input-viewer-name').value.trim();

    if (this.viewerTarget.kind === 'unit') {
      const targetId = this.viewerTarget.id;
      const prev = this.localState.assets.find((a) => a.id === targetId);
      if (!prev) return;
      const prevBaseId = prev.baseId;
      const prevBaseRot = prev.baseRotationDeg ?? 0;
      const { baseId, baseRotationDeg } = this.readViewerBaseConfig();
      updateUnitAsset(this.localState, targetId, {
        name: newName || undefined,
        baseId,
        baseRotationDeg,
      });
      const updated = this.localState.assets.find((a) => a.id === targetId);
      if (updated && !updated.colorSignature && updated.glbHash) {
        updated.colorSignature = this.renderer.getGlbColorSignature(updated.glbHash);
      }
      await this.commitLocalState();
      this.syncUiFromState();
      this.closeModelViewer();
      if (updated) {
        this.toast(`Saved "${updated.name}" (${formatBaseSummary(updated.baseId, updated.baseRotationDeg)}).`);
        if (updated.baseId !== prevBaseId || (updated.baseRotationDeg ?? 0) !== prevBaseRot) {
          this.scheduleAutoIndex([updated.id], true);
        }
      }
    } else {
      if (!newName) {
        this.toast('Enter a terrain name first.');
        return;
      }
      renameTerrainPiece(this.localState, this.viewerTarget.id, newName);
      await this.commitLocalState();
      this.syncUiFromState();
      this.closeModelViewer();
      this.toast(`Saved "${newName}".`);
    }
  }

  private async downloadGlbByHash(hash: string, name?: string): Promise<void> {
    const buf = await loadGlbBlob(hash);
    if (!buf) {
      this.toast('3D .GLB data not found in local storage.');
      return;
    }
    const blob = new Blob([buf], { type: 'model/gltf-binary' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(name ?? hash).toLowerCase().replace(/[^a-z0-9-_]+/g, '-')}.glb`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  private async handleViewerDownload(): Promise<void> {
    if (!this.viewerTarget) return;
    const hash =
      this.viewerTarget.kind === 'unit'
        ? this.localState.assets.find((a) => a.id === this.viewerTarget!.id)?.glbHash
        : this.localState.terrain.find((t) => t.id === this.viewerTarget!.id)?.glbHash;
    const name =
      this.viewerTarget.kind === 'unit'
        ? this.localState.assets.find((a) => a.id === this.viewerTarget!.id)?.name
        : this.localState.terrain.find((t) => t.id === this.viewerTarget!.id)?.name;
    if (!hash) return;
    await this.downloadGlbByHash(hash, name);
  }

  private async handleViewerDelete(): Promise<void> {
    if (!this.viewerTarget) return;
    const target = this.viewerTarget;
    this.closeModelViewer();
    if (target.kind === 'unit') {
      await this.deleteUnitModel(target.id);
    } else {
      await this.deleteTerrainModel(target.id);
    }
  }

  private async deleteUnitModel(assetId: string): Promise<void> {
    const target = this.localState.assets.find((a) => a.id === assetId);
    const { removed, orphanedGlbHash } = deleteUnitAsset(this.localState, assetId);
    if (!removed) return;
    this.hasLocalBoardEdits = true;
    if (this.activePlaceAssetId === assetId) {
      this.activePlaceAssetId = null;
      if (this.activeTool === 'place-unit') this.setTool('none');
    }
    this.pruneSelectedPieces();
    if (orphanedGlbHash) {
      await deleteGlbBlob(orphanedGlbHash);
      this.knownGlbHashes.delete(orphanedGlbHash);
      this.knownGlbKinds.delete(orphanedGlbHash);
      this.renderer.unregisterGlbBlob(orphanedGlbHash);
    }
    await this.commitLocalState();
    this.syncUiFromState();
    void this.renderStorageBrowser();
    this.toast(`Deleted unit model "${target?.name ?? assetId}".`);
  }

  private async deleteTerrainModel(terrainId: string): Promise<void> {
    const target = this.localState.terrain.find((t) => t.id === terrainId);
    const { removed, orphanedGlbHash } = deleteTerrainPiece(this.localState, terrainId);
    if (!removed) return;
    this.hasLocalBoardEdits = true;
    this.pruneSelectedPieces();
    if (orphanedGlbHash) {
      await deleteGlbBlob(orphanedGlbHash);
      this.knownGlbHashes.delete(orphanedGlbHash);
      this.knownGlbKinds.delete(orphanedGlbHash);
      this.renderer.unregisterGlbBlob(orphanedGlbHash);
    }
    await this.commitLocalState();
    this.syncUiFromState();
    void this.renderStorageBrowser();
    this.toast(`Deleted terrain "${target?.name ?? terrainId}".`);
  }

  private async importMiniGlb(file: File): Promise<void> {
    const buffer = await file.arrayBuffer();
    const hash = await sha256Hex(buffer);
    const { baseId, baseRotationDeg } = this.readNewBaseConfig();

    const parsed = await parseGlbToBoardObject(buffer);
    const heightM = Math.max(0.022, Math.min(0.25, parsed.sizeM[2] || 0.04));

    await saveGlbBlob(hash, buffer);
    this.knownGlbHashes.add(hash);
    const glbKind = inspectGlbKind(buffer);
    this.knownGlbKinds.set(hash, glbKind);
    await this.renderer.registerGlbBlob(hash, buffer, heightM);

    const cleanName = file.name.replace(/\.(glb|gltf)$/i, '');
    const newAsset: UnitAssetMeta = {
      id: `glb-${hash}`,
      name: cleanName,
      faction: 'Custom Scan',
      baseId,
      baseRotationDeg,
      heightM,
      footprintWidthM: parsed.sizeM[0] || undefined,
      footprintDepthM: parsed.sizeM[1] || undefined,
      colorHex: this.localState.colorHex,
      silhouette: 'custom-glb',
      glbHash: hash,
      reconstructionMode: glbKind === 'gaussian-splat' ? 'gaussian-splat' : 'tsdf',
      colorSignature: this.renderer.getGlbColorSignature(hash),
      updatedAt: Date.now(),
    };

    this.hasLocalBoardEdits = true;
    this.localState.assets.push(newAsset);
    await this.commitLocalState();
    this.syncUiFromState();
    this.activePlaceAssetId = newAsset.id;
    this.scheduleAutoIndex([newAsset.id]);
    this.log(`Imported mini GLB "${file.name}" (${formatBaseSummary(baseId, baseRotationDeg)}, height ${(heightM * 1000).toFixed(0)} mm).`);
    this.toast(`Imported ${cleanName}! Tap "Place" on it in Models or "Edit" to tweak its base.`);
  }

  private async importTerrainGlb(file: File): Promise<void> {
    const buffer = await file.arrayBuffer();
    const hash = await sha256Hex(buffer);
    const parsed = await parseGlbToBoardObject(buffer);

    await saveGlbBlob(hash, buffer);
    this.knownGlbHashes.add(hash);
    const glbKind = inspectGlbKind(buffer);
    this.knownGlbKinds.set(hash, glbKind);
    await this.renderer.registerGlbBlob(hash, buffer);

    const cx = 0;
    const cy = 0;

    const shiftedPlanes: SupportPlane[] = parsed.supportPlanes.map((p) => ({
      ...p,
      minXM: p.minXM + cx,
      maxXM: p.maxXM + cx,
      minYM: p.minYM + cy,
      maxYM: p.maxYM + cy,
    }));

    const piece: TerrainPiece = {
      id: `${this.siteId}-terrain-${Date.now()}`,
      siteId: this.siteId,
      name: file.name.replace(/\.(glb|gltf)$/i, ''),
      xM: cx,
      yM: cy,
      zM: 0,
      yawRad: 0,
      widthM: parsed.sizeM[0] || 0.15,
      depthM: parsed.sizeM[1] || 0.15,
      heightM: parsed.sizeM[2] || 0.12,
      glbHash: hash,
      kind: 'custom-glb',
      supportPlanes: shiftedPlanes,
    };

    this.localState.terrain.push(piece);
    await this.commitLocalState();
    this.syncUiFromState();
    this.log(`Imported terrain GLB "${piece.name}" (${shiftedPlanes.length} elevated support floors detected).`);
    this.toast(`Imported terrain "${piece.name}" (${shiftedPlanes.length} elevated floors).`);
  }

  private async openOrbitScanner(kind: ScanTargetKind): Promise<void> {
    this.resumeArAfterDrawer = false;
    this.activeArViewSource = 'local';
    this.clearSelectedPieces();
    this.scanQueue.warmup();
    if (this.viewMode !== 'ar') {
      const ok = await this.setViewMode('ar');
      if (!ok) return;
    } else if (!this.cameraStream) {
      const ok = await this.startCamera();
      if (!ok) return;
    }

    const preset = getBoardPreset(this.localState.boardPresetId);
    const anchor = getBoardTrackingTags(preset)[0];

    // Automatic generous metric volume derived from target type (exact bounds auto-cropped after carving!).
    const autoRadiusM = kind === 'mini' ? 0.044 : 0.072;
    const autoHeightM = kind === 'mini' ? 0.092 : 0.155;

    // Default scan volume next to board anchor tag (auto-snaps to (0,0,0) if a 360° Coaster is detected).
    const centerXM = anchor ? anchor.xM : 0;
    const centerYM = anchor ? anchor.yM + anchor.blackSizeM * 0.65 + autoRadiusM + 0.015 : 0;

    this.scanSession = {
      kind,
      usingCoaster: false,
      coasterVariant: kind,
      volume: {
        centerXM,
        centerYM,
        baseZM: 0,
        radiusM: autoRadiusM,
        heightM: autoHeightM,
      },
      sectors: new Map(),
      currentSector: -1,
      currentRing: 0,
      lastCaptureMs: 0,
      phase: 'ready',
      captureStartedAtMs: 0,
      prevFrameLuma: null,
    };

    this.renderer.setScanVolumeGuide(this.scanSession.volume);
    this.updateArViewportDisplay();
    el<HTMLElement>('drawer').classList.remove('drawer-open');
    document.querySelector<HTMLElement>('.bottom-right-fabs')?.classList.add('hidden');
    el<HTMLElement>('scan-hud').classList.remove('hidden');

    this.prepareScanHudForReady(kind);
    this.renderScanCompassRing();
    this.toast('Point at the printed Coaster (or Tag), frame the model, then tap Start Scan!');
  }

  private prepareScanHudForReady(kind: ScanTargetKind): void {
    const label = kind === 'mini' ? 'Miniature' : 'Terrain';
    el<HTMLElement>('scan-hud-title').textContent = `Ready to Scan ${label} (0/24)`;
    el<HTMLElement>('scan-hud-sub').textContent =
      'Aim at the printed Coaster at ~25–45° so the whole model fits in view, hold steady, then tap Start Scan.';
    el<HTMLInputElement>('input-scan-name').value =
      kind === 'mini' ? `Scanned Mini ${this.scanSequenceNum}` : `Scanned Terrain ${this.scanSequenceNum}`;
    el<HTMLButtonElement>('btn-scan-start').classList.remove('hidden');
    el<HTMLButtonElement>('btn-scan-next').classList.add('hidden');
    const buildBtn = el<HTMLButtonElement>('btn-scan-reconstruct');
    buildBtn.classList.add('hidden');
    buildBtn.disabled = true;
    buildBtn.textContent = 'Finish & Queue';
  }

  private prepareScanHudForCapture(kind: ScanTargetKind): void {
    const title = kind === 'mini' ? 'Scanning Miniature (Auto 360°)' : 'Scanning Terrain (Auto 360°)';
    el<HTMLElement>('scan-hud-title').textContent = title;
    el<HTMLElement>('scan-hud-sub').textContent =
      'Slowly spin the Coaster or orbit around the bright AR ring arcs: Green = lower ring (10–38°), Blue = upper ring (38–72°), Amber = current angle.';
    el<HTMLInputElement>('input-scan-name').value =
      kind === 'mini' ? `Scanned Mini ${this.scanSequenceNum}` : `Scanned Terrain ${this.scanSequenceNum}`;
    el<HTMLButtonElement>('btn-scan-start').classList.add('hidden');
    el<HTMLButtonElement>('btn-scan-next').classList.add('hidden');
    const buildBtn = el<HTMLButtonElement>('btn-scan-reconstruct');
    buildBtn.classList.remove('hidden');
    buildBtn.disabled = true;
    buildBtn.textContent = 'Finish & Queue';
  }

  private startOrbitScanCapture(): void {
    const sess = this.scanSession;
    if (!sess) return;
    void triggerSingleShotAutofocus(this.cameraStream?.getVideoTracks()[0]);
    sess.sectors.clear();
    sess.lastCaptureMs = 0;
    sess.phase = 'capturing';
    sess.captureStartedAtMs = performance.now();
    sess.prevFrameLuma = null;
    this.syncArScanCrosshair();
    this.prepareScanHudForCapture(sess.kind);
    this.renderScanCompassRing();
    this.debugRecorder.recordEvent('scan_started', `User started scan capture for "${el<HTMLInputElement>('input-scan-name').value}"`, {
      kind: sess.kind,
      usingCoaster: sess.usingCoaster,
    });
    this.toast('Scanning started — keep steady and slowly rotate 360°!');
  }

  private startNextQueuedScan(): void {
    const sess = this.scanSession;
    if (!sess) return;
    sess.sectors.clear();
    sess.currentSector = -1;
    sess.currentRing = 0;
    sess.lastCaptureMs = 0;
    sess.phase = 'ready';
    sess.captureStartedAtMs = 0;
    sess.prevFrameLuma = null;
    this.syncArScanCrosshair();
    this.prepareScanHudForReady(sess.kind);
    this.renderScanCompassRing();
    this.toast(`Aim at "${el<HTMLInputElement>('input-scan-name').value}" and tap Start Scan when ready!`);
  }

  private async closeOrbitScanner(): Promise<void> {
    this.scanSession = null;
    this.renderer.setScanVolumeGuide(null);
    el<HTMLElement>('scan-hud').classList.add('hidden');
    document.querySelector<HTMLElement>('.bottom-right-fabs')?.classList.remove('hidden');
    this.visionClient.reset();
    // Shut down camera hardware immediately whenever the user exits scanning!
    await this.setViewMode('orbit');
  }

  private updateOrbitScanFromPose(
    instantPose: BoardCameraPose,
    K: CameraIntrinsics,
    rgba: Uint8ClampedArray,
    detectedTags: DetectedAprilTag[],
    hasLiveTagLock: boolean,
    nowMs: number,
  ): void {
    const sess = this.scanSession;
    if (!sess || sess.phase === 'awaiting-swap') return;

    const cam = getCameraCenterInBoard(instantPose);
    const dx = cam[0] - sess.volume.centerXM;
    const dy = cam[1] - sess.volume.centerYM;
    const dz = cam[2] - (sess.volume.baseZM + sess.volume.heightM * 0.35);
    const horiz = Math.hypot(dx, dy);
    if (horiz < 0.05) return;

    const azDeg = ((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360;
    const elevDeg = (Math.atan2(dz, horiz) * 180) / Math.PI;
    const sector = Math.floor(azDeg / 30) % 12;
    const ring: 0 | 1 = elevDeg >= 38 ? 1 : 0;
    const slot = ring * 12 + sector;
    sess.currentSector = sector;
    sess.currentRing = ring;

    // While in 'ready' (aiming) phase, update live sector compass preview without capturing frames!
    if (sess.phase !== 'capturing') {
      this.renderScanCompassRing();
      return;
    }

    // Wait briefly after camera start (auto-exposure settle) and Start button tap (finger-tap vibration settle).
    if (nowMs - this.cameraStartedAtMs < 550 || nowMs - sess.captureStartedAtMs < 260) {
      this.renderScanCompassRing();
      return;
    }

    // Low-motion sharpness gate: skip blurry mid-jerk frames!
    const sampleStride = 16;
    const sampleLen = Math.floor((K.width * K.height) / sampleStride);
    const curLuma = new Uint8Array(sampleLen);
    for (let i = 0; i < sampleLen; i++) {
      const p = i * sampleStride * 4;
      curLuma[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
    }
    let motionDelta = Infinity;
    if (sess.prevFrameLuma && sess.prevFrameLuma.length === sampleLen) {
      let diff = 0;
      for (let i = 0; i < sampleLen; i++) diff += Math.abs(curLuma[i] - sess.prevFrameLuma[i]);
      motionDelta = diff / sampleLen;
    }
    sess.prevFrameLuma = curLuma;

    // Require at least one prior frame comparison and crisp low-motion stability (stricter on very first frame).
    const maxMotion = sess.sectors.size === 0 ? 8.5 : 12.5;
    const poseQualityOk = sess.usingCoaster
      ? hasLiveTagLock && instantPose.visibleTagIds.length >= 2 && instantPose.reprojErrorPx < 1.8
      : instantPose.reprojErrorPx < 1.8;

    // Framing check: ensure scan center and nominal base ring stay inside the viewport with margin.
    const centerMid = projectBoardPoint(instantPose, K, [
      sess.volume.centerXM,
      sess.volume.centerYM,
      sess.volume.baseZM + sess.volume.heightM * 0.4,
    ]);
    const centerBase = projectBoardPoint(instantPose, K, [sess.volume.centerXM, sess.volume.centerYM, sess.volume.baseZM]);
    const centerTop = projectBoardPoint(instantPose, K, [
      sess.volume.centerXM,
      sess.volume.centerYM,
      sess.volume.baseZM + sess.volume.heightM,
    ]);
    const framingOk =
      centerMid.zCam > 0.14 &&
      centerMid.u >= K.width * 0.14 &&
      centerMid.u <= K.width * 0.86 &&
      centerMid.v >= K.height * 0.12 &&
      centerMid.v <= K.height * 0.88 &&
      centerBase.v <= K.height * 0.94 &&
      centerTop.v >= K.height * 0.04;

    const existing = sess.sectors.get(slot);
    const sharpnessScore = computeFrameSharpnessScore(rgba, K.width, K.height);
    const canUpgradeExisting =
      existing !== undefined &&
      ((existing.pose.reprojErrorPx > 0.85 &&
        instantPose.reprojErrorPx < existing.pose.reprojErrorPx * 0.65 &&
        instantPose.visibleTagIds.length >= existing.pose.visibleTagIds.length) ||
        (sharpnessScore > (existing.sharpnessScore ?? 0) * 1.18 &&
          instantPose.reprojErrorPx <= existing.pose.reprojErrorPx * 1.15));

    if (
      (!existing || canUpgradeExisting) &&
      poseQualityOk &&
      framingOk &&
      motionDelta < maxMotion &&
      elevDeg > 10 &&
      elevDeg < 72 &&
      nowMs - sess.lastCaptureMs > 240
    ) {
      const view: OrbitScanView & { sharpnessScore?: number } = {
        azimuthDeg: azDeg,
        elevationDeg: elevDeg,
        width: K.width,
        height: K.height,
        rgba: new Uint8ClampedArray(rgba),
        intrinsics: { ...K },
        pose: {
          R: instantPose.R.slice(),
          t: [...instantPose.t] as [number, number, number],
          reprojErrorPx: instantPose.reprojErrorPx,
          visibleTagIds: instantPose.visibleTagIds.slice(),
          timestampMs: nowMs,
        },
        detectedTags: detectedTags.map((d) => ({
          ...d,
          corners: [
            { ...d.corners[0] },
            { ...d.corners[1] },
            { ...d.corners[2] },
            { ...d.corners[3] },
          ],
          center: { ...d.center },
        })),
        sharpnessScore,
      };

      sess.sectors.set(slot, view);
      sess.lastCaptureMs = nowMs;
      const buildBtn = el<HTMLButtonElement>('btn-scan-reconstruct');
      buildBtn.disabled = sess.sectors.size < 6;
      buildBtn.textContent = sess.sectors.size >= 12 ? `Build Now (${sess.sectors.size})` : 'Finish & Queue';
      if (sess.sectors.size >= 12) {
        el<HTMLElement>('scan-hud-sub').textContent =
          `${sess.sectors.size}/24 sharp views — tap "Build Now" anytime, or tilt slightly higher for 2nd ring (auto-builds at 24/24).`;
      }
      this.renderScanCompassRing();
      this.debugRecorder.recordEvent(
        existing ? 'scan_sector_upgraded' : 'scan_sector_captured',
        `${existing ? 'Upgraded' : 'Captured'} ring ${ring} sector ${sector} (${sess.sectors.size}/24)`,
        {
          sector,
          ring,
          slot,
          capturedCount: sess.sectors.size,
          sharpnessScore: Math.round(sharpnessScore * 100) / 100,
          azDeg: Math.round(azDeg * 10) / 10,
          elevDeg: Math.round(elevDeg * 10) / 10,
          motionDelta: Math.round(motionDelta * 100) / 100,
          reprojErrorPx: Math.round(instantPose.reprojErrorPx * 100) / 100,
          visibleTagIds: instantPose.visibleTagIds,
          hasLiveTagLock,
          camCenterM: cam.map((c) => Math.round(c * 10000) / 10000),
        },
      );

      if (sess.sectors.size >= 24) {
        // Auto-conclude capture at 2 full elevation rings & queue/offload 3D build!
        this.enqueueCurrentOrbitScan();
        return;
      }
      if (!existing) {
        if (sess.sectors.size === 12) {
          this.toast('12 sharp views captured! Tap "Build Now" or tilt higher for 2nd ring (24 max).');
        } else {
          this.toast(`Captured ${sess.sectors.size}/24 sharp angles — keep rotating smoothly...`);
        }
      }
    } else {
      if (this.debugRecorder.enabled && !existing) {
        const skipReason = !poseQualityOk
          ? !hasLiveTagLock && sess.usingCoaster
            ? 'no_live_coaster_tag'
            : sess.usingCoaster && instantPose.visibleTagIds.length < 2
              ? 'fewer_than_2_tags'
              : 'reproj_too_high'
          : !framingOk
            ? 'bad_framing_or_too_close'
            : motionDelta >= maxMotion
              ? 'motion_blur'
              : elevDeg <= 10 || elevDeg >= 72
                ? 'elevation_out_of_range'
                : 'cooldown';
        this.debugRecorder.recordFrameTelemetry({
          scanning: true,
          sector,
          skipReason,
          azDeg: Math.round(azDeg * 10) / 10,
          elevDeg: Math.round(elevDeg * 10) / 10,
          motionDelta: Number.isFinite(motionDelta) ? Math.round(motionDelta * 100) / 100 : null,
          reprojErrorPx: Math.round(instantPose.reprojErrorPx * 100) / 100,
          visibleTagIds: instantPose.visibleTagIds,
          hasLiveTagLock,
          capturedSectors: sess.sectors.size,
        });
      }
      this.renderScanCompassRing();
    }
  }

  private renderScanCompassRing(): void {
    const sess = this.scanSession;
    if (!sess) return;
    const svg = document.getElementById('scan-ring-svg');
    if (!svg) return;

    const parts: string[] = [];
    const cx = 50;
    const cy = 50;
    const rings: Array<{ ring: 0 | 1; r: number; stroke: number }> = [
      { ring: 0, r: 42, stroke: 6 },
      { ring: 1, r: 31, stroke: 5 },
    ];
    for (const { ring, r, stroke } of rings) {
      for (let s = 0; s < 12; s++) {
        const a0 = ((s * 30 - 90) * Math.PI) / 180;
        const a1 = (((s + 1) * 30 - 94) * Math.PI) / 180;
        const x0 = cx + Math.cos(a0) * r;
        const y0 = cy + Math.sin(a0) * r;
        const x1 = cx + Math.cos(a1) * r;
        const y1 = cy + Math.sin(a1) * r;

        const captured = sess.sectors.has(ring * 12 + s);
        const isCurr = sess.phase !== 'awaiting-swap' && s === sess.currentSector && ring === sess.currentRing;
        const color = captured
          ? ring === 0
            ? '#22c55e'
            : '#38bdf8'
          : isCurr
            ? '#f5b441'
            : 'rgba(148,163,184,0.24)';
        parts.push(
          `<path d="M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}" fill="none" stroke="${color}" stroke-width="${isCurr ? stroke + 2 : stroke}" stroke-linecap="round"/>`,
        );
      }
    }
    svg.innerHTML = parts.join('');
    el<HTMLElement>('scan-ring-count').textContent = `${sess.sectors.size}/24`;
    this.renderer.setScanVolumeGuide(
      sess.volume,
      sess.sectors,
      sess.currentRing,
      sess.currentSector,
      sess.phase,
    );
  }

  /**
   * Hands captured frames off to either a connected Desktop GPU Compute Peer or the local
   * WebGPU neural-precompute + background Web Worker queue, transitioning immediately into
   * "Swap Model -> Scan Next" so the user can scan an entire army back-to-back!
   */
  private enqueueCurrentOrbitScan(): void {
    const sess = this.scanSession;
    if (!sess || sess.phase === 'awaiting-swap') return;
    const allViews: OrbitScanView[] = [...sess.sectors.values()].map(({ sharpnessScore: _s, ...v }) => v);
    if (allViews.length < 4) {
      this.toast('Need at least 4 angles around the model.');
      return;
    }

    const rawName = el<HTMLInputElement>('input-scan-name').value.trim() || `Scanned ${sess.kind} ${this.scanSequenceNum}`;
    this.scanSequenceNum++;
    const preset = getBoardPreset(this.localState.boardPresetId);
    const tagSpecs = sess.usingCoaster ? getScanCoasterTags(sess.coasterVariant) : getBoardTrackingTags(preset);
    const { baseId, baseRotationDeg } = this.readNewBaseConfig();

    // Pause capture immediately so the old model isn't re-scanned while being swapped off the coaster.
    sess.phase = 'awaiting-swap';
    this.syncArScanCrosshair();
    this.renderScanCompassRing();
    el<HTMLButtonElement>('btn-scan-start').classList.add('hidden');
    el<HTMLButtonElement>('btn-scan-reconstruct').classList.add('hidden');
    el<HTMLButtonElement>('btn-scan-next').classList.remove('hidden');
    el<HTMLElement>('scan-hud-title').textContent = `Queued "${rawName}" in Background!`;
    el<HTMLElement>('scan-hud-sub').textContent =
      'Place your next model on the coaster and tap "Swap Model -> Scan Next", or tap "Done" to view models & turn off camera.';
    el<HTMLInputElement>('input-scan-name').value =
      sess.kind === 'mini' ? `Scanned Mini ${this.scanSequenceNum}` : `Scanned Terrain ${this.scanSequenceNum}`;

    const jobId = `scanjob-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const volumeCopy = { ...sess.volume };
    this.scanJobKindById.set(jobId, sess.kind);

    // Capture raw JPEG frames & poses BEFORE scanQueue transfers rgba.buffer zero-copy to the Web Worker!
    if (this.debugRecorder.enabled) {
      this.debugRecorder.recordScanQueued({
        jobId,
        kind: sess.kind,
        name: rawName,
        baseId,
        baseRotationDeg,
        usingCoaster: sess.usingCoaster,
        volume: volumeCopy,
        tagSpecs,
        views: allViews,
      });
      this.syncDebugUi();
    }

    const targetPref = el<HTMLSelectElement>('select-compute-target').value;
    const computePeers = this.p2p.getComputePeers();
    const shouldOffloadPeer = targetPref === 'auto' && computePeers.length > 0;
    const peer = shouldOffloadPeer ? computePeers[0] : null;

    this.preparingScanJobs.set(jobId, {
      jobId,
      name: rawName,
      kind: sess.kind,
      state: 'building',
      viewCount: allViews.length,
      baseId,
      baseRotationDeg,
      queuedAtMs: Date.now(),
      startedAtMs: Date.now(),
      usingMainThreadFallback: false,
      stage: peer
        ? `Uploading ${allViews.length} views to ${peer.siteName} GPU...`
        : 'Optimizing 3D Gaussian Splat model...',
    });
    this.updateBuildQueueBadge();
    this.renderModelLibrary();
    if (this.p2p.isConnected) {
      void this.p2p.broadcastLocalState(this.buildNetworkState());
    }

      const payloadViews: RemoteScanViewPayload[] = allViews.map((v) => ({
        azimuthDeg: v.azimuthDeg,
        elevationDeg: v.elevationDeg,
        width: v.width,
        height: v.height,
        jpegDataUrl: encodeRgbaToJpegDataUrl(v.rgba, v.width, v.height),
        intrinsics: v.intrinsics,
        pose: v.pose,
        detectedTags: v.detectedTags,
      }));

      const archiveId = `rawscan-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      const archive: RetainedScanArchive = {
        archiveId,
        kind: sess.kind,
        name: rawName,
        baseId,
        baseRotationDeg,
        usingCoaster: sess.usingCoaster,
        volume: volumeCopy,
        tagSpecs,
        views: payloadViews,
        capturedAtMs: Date.now(),
        byteSize: estimateJsonBytes(payloadViews),
        reconstructionMode: 'gaussian-splat',
      };
      this.scanJobArchiveIdById.set(jobId, archiveId);
      this.retainedArchiveFallback.set(archiveId, archive);
      this.knownScanArchiveIds.add(archiveId);

      if (el<HTMLInputElement>('chk-retain-scan-data').checked) {
        void saveScanArchive(archive)
          .then(() => {
            this.knownScanArchiveIds.add(archiveId);
            this.renderModelLibrary();
            void this.renderStorageBrowser();
          })
          .catch((err) => {
            this.log(`[Retain Scan Warning] Could not archive raw frames: ${err instanceof Error ? err.message : String(err)}`);
            this.toast('Warning: IndexedDB scan archive write failed — keeping in memory for rebuild.', 4500);
          });
      }

      if (peer) {
        void this.offloadOrbitScanToPeer({
          jobId,
          kind: sess.kind,
          name: rawName,
          baseId,
          baseRotationDeg,
          usingCoaster: sess.usingCoaster,
          volume: volumeCopy,
          tagSpecs,
          views: allViews,
          payloadViews,
          peer,
        });
        this.toast(`Offloaded "${rawName}" (${allViews.length} views) to ${peer.siteName} GPU!`);
        return;
      }

    void this.enqueueLocalOrbitScanWithOptionalNeural({
      jobId,
      kind: sess.kind,
      name: rawName,
      baseId,
      baseRotationDeg,
      usingCoaster: sess.usingCoaster,
      volume: volumeCopy,
      tagSpecs,
      views: allViews,
    });
    this.toast(`Queued "${rawName}" (${allViews.length} views) — appears in Models now!`);
  }

  private async offloadOrbitScanToPeer(params: {
    jobId: string;
    kind: ScanTargetKind;
    name: string;
    baseId: string;
    baseRotationDeg: number;
    usingCoaster: boolean;
    volume: ScanVolume;
    tagSpecs: ReturnType<typeof getBoardTrackingTags>;
    views: OrbitScanView[];
    payloadViews?: RemoteScanViewPayload[];
    peer: PeerPresence;
  }): Promise<void> {
    const { jobId, kind, name, baseId, baseRotationDeg, usingCoaster, volume, tagSpecs, views, peer } = params;
    this.log(`Offloading 3D scan "${name}" (${views.length} views) -> Desktop Compute Peer ${peer.siteName}...`);
    const prepJob = this.preparingScanJobs.get(jobId);
    if (prepJob) {
      prepJob.stage = `Building on ${peer.siteName} GPU...`;
      this.renderModelLibrary();
    }
    try {
      const payloadViews: RemoteScanViewPayload[] =
        params.payloadViews ??
        views.map((v) => ({
          azimuthDeg: v.azimuthDeg,
          elevationDeg: v.elevationDeg,
          width: v.width,
          height: v.height,
          jpegDataUrl: encodeRgbaToJpegDataUrl(v.rgba, v.width, v.height),
          intrinsics: v.intrinsics,
          pose: v.pose,
          detectedTags: v.detectedTags,
        }));
      const req: RemoteScanRequest = {
        jobId,
        kind,
        name,
        baseId,
        baseRotationDeg,
        usingCoaster,
        volume,
        tagSpecs,
        views: payloadViews,
        options: {
          outputFormat: 'gaussian-splat',
          adaptiveResolution: true,
          useNeuralMatting: false,
          useDepthEstimation: false,
          usePhotometricCarving: true,
          bakeUvTexture: true,
        },
      };
      const remoteRes = await this.p2p.runRemoteScanCompute(req, peer.peerId);
      const glbBuffer = base64ToArrayBuffer(remoteRes.glbBase64);
      await this.handleBackgroundScanDone({
        type: 'done',
        jobId: remoteRes.jobId,
        kind: remoteRes.kind,
        name: remoteRes.name,
        baseId: remoteRes.baseId,
        baseRotationDeg: remoteRes.baseRotationDeg,
        usingCoaster: remoteRes.usingCoaster,
        volume: remoteRes.volume,
        glbBuffer,
        supportPlanes: remoteRes.supportPlanes,
        sizeM: remoteRes.sizeM,
        vertexCount: remoteRes.vertexCount,
        triangleCount: remoteRes.triangleCount,
        occupiedVoxels: remoteRes.occupiedVoxels,
        calibratedFovDeg: remoteRes.calibratedFovDeg,
        elapsedMs: remoteRes.elapsedMs,
        reconstructionMode: remoteRes.reconstructionMode,
      });
    } catch (err) {
      this.log(
        `[Scan Offload Fallback] "${name}" peer compute failed (${err instanceof Error ? err.message : String(err)}) — building locally.`,
      );
      const prepJob = this.preparingScanJobs.get(jobId);
      if (prepJob) {
        prepJob.stage = 'Peer unavailable — building locally...';
        this.renderModelLibrary();
      }
      await this.enqueueLocalOrbitScanWithOptionalNeural({
        jobId,
        kind,
        name,
        baseId,
        baseRotationDeg,
        usingCoaster,
        volume,
        tagSpecs,
        views,
      });
    }
  }

  private setPreparingJobStage(jobId: string, stage: string): void {
    const prep = this.preparingScanJobs.get(jobId);
    if (!prep || prep.stage === stage) return;
    prep.stage = stage;
    this.renderModelLibrary();
  }

  private getAllPendingScanJobs(): Array<ScanQueueJobSummary & { stage?: string }> {
    const queueJobs = this.scanQueue.getJobs();
    const queueIds = new Set(queueJobs.map((j) => j.jobId));
    const prepOnly: Array<ScanQueueJobSummary & { stage?: string }> = [];
    for (const job of this.preparingScanJobs.values()) {
      if (!queueIds.has(job.jobId)) {
        prepOnly.push(job);
      }
    }
    return [...prepOnly, ...queueJobs];
  }

  private async enqueueLocalOrbitScanWithOptionalNeural(params: {
    jobId: string;
    kind: ScanTargetKind;
    name: string;
    baseId: string;
    baseRotationDeg: number;
    usingCoaster: boolean;
    volume: ScanVolume;
    tagSpecs: ReturnType<typeof getBoardTrackingTags>;
    views: OrbitScanView[];
    outputFormat?: 'gaussian-splat' | 'mesh';
  }): Promise<void> {
    try {
      const outputFormat = params.outputFormat ?? 'gaussian-splat';
      let preparedViews = params.views;
      // Differentiable 3DGS builds its own geometry-grounded multi-view floor/turntable background
      // model and photometric carving; skip single-view portrait neural matting (which shreds
      // tabletop miniatures on fiducial coasters) and slow 24-view monocular depth estimation.
      const useNeuralScan =
        outputFormat !== 'gaussian-splat' &&
        this.renderer.isWebGpuSupported &&
        el<HTMLInputElement>('chk-use-neural-scan').checked &&
        (typeof navigator === 'undefined' || navigator.onLine !== false);

      if (useNeuralScan) {
        try {
          this.setPreparingJobStage(params.jobId, 'Running neural background matte...');
          const matted = await withAbortableTimeout(
            (signal) =>
              precomputeNeuralMattesForViews(preparedViews, params.volume, {
                tagSpecs: params.tagSpecs,
                useNeural: true,
                signal,
                onProgress: (m) => {
                  this.log(`[Scan Matte] ${m}`);
                  this.setPreparingJobStage(params.jobId, m);
                },
              }),
            28000,
          );
          if (matted) {
            preparedViews = matted.views;
          }
          this.setPreparingJobStage(params.jobId, 'Estimating depth maps...');
          const depthed = await withAbortableTimeout(
            (signal) =>
              precomputeDepthMapsForViews(preparedViews, params.volume, {
                tagSpecs: params.tagSpecs,
                signal,
                onProgress: (m) => {
                  this.log(`[Scan Depth] ${m}`);
                  this.setPreparingJobStage(params.jobId, m);
                },
              }),
            28000,
          );
          if (depthed) {
            preparedViews = depthed.views;
          }
        } catch {
          // Zero-hang fallback: worker runs deterministic matting + photometric carving if neural precompute fails.
        }
      }

      this.setPreparingJobStage(params.jobId, 'Optimizing 3D Gaussian Splat model...');
      this.scanQueue.enqueue({
        jobId: params.jobId,
        kind: params.kind,
        name: params.name,
        baseId: params.baseId,
        baseRotationDeg: params.baseRotationDeg,
        usingCoaster: params.usingCoaster,
        volume: params.volume,
        tagSpecs: params.tagSpecs,
        views: preparedViews,
        collectDiagnostics: this.debugRecorder.enabled,
        options: {
          outputFormat,
          adaptiveResolution: true,
          usePhotometricCarving: true,
          bakeUvTexture: true,
        },
      });
      this.log(`Queued "${params.name}" (${preparedViews.length} views) to background 3D build worker.`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.handleScanFailureNotice(params.jobId, params.name, params.kind, msg);
    }
  }

  private handleScanFailureNotice(
    jobId: string,
    name: string,
    fallbackKind: ScanTargetKind,
    message: string,
    diagnostics?: ScanReconstructionDiagnostics,
  ): void {
    this.debugRecorder.recordScanError(jobId, message, diagnostics);
    this.syncDebugUi();
    const queuedKind = this.scanJobKindById.get(jobId) ?? this.preparingScanJobs.get(jobId)?.kind ?? fallbackKind;
    const archiveId = this.scanJobArchiveIdById.get(jobId);
    this.scanJobKindById.delete(jobId);
    this.scanJobArchiveIdById.delete(jobId);
    this.scanJobUpgradeTargetById.delete(jobId);
    this.preparingScanJobs.delete(jobId);

    // Never discard raw scan frames when a build fails: ensure the archive is saved so it can be rebuilt later.
    if (archiveId) {
      const memArchive = this.retainedArchiveFallback.get(archiveId);
      if (memArchive) {
        this.knownScanArchiveIds.add(archiveId);
        void saveScanArchive(memArchive).catch(() => {
          // Keep memArchive in retainedArchiveFallback so Rebuild still works during this session.
        });
      }
    }

    this.failedScanNotices.unshift({
      jobId,
      name,
      kind: queuedKind,
      message,
      timestampMs: Date.now(),
      archiveId,
    });
    if (this.failedScanNotices.length > 5) this.failedScanNotices.length = 5;
    this.updateBuildQueueBadge();
    this.renderModelLibrary();
    void this.renderStorageBrowser();
    this.log(`[Scan Error] "${name}": ${message}`);
    this.toast(`Scan "${name}" failed: ${message}`, 5500);
  }

  private handleScanQueueChanged(_pending: number, _activeName: string | null): void {
    this.updateBuildQueueBadge();
    this.renderModelLibrary();
    if (this.p2p.isConnected) {
      void this.p2p.broadcastLocalState(this.buildNetworkState());
    }
  }

  private updateBuildQueueBadge(): void {
    const jobs = this.getAllPendingScanJobs();
    const pending = jobs.length;
    const badge = el<HTMLSpanElement>('badge-build-queue');
    if (pending <= 0) {
      badge.classList.add('hidden');
      return;
    }
    const activeJob = jobs.find((j) => j.state === 'building') ?? jobs[0];
    badge.classList.remove('hidden');
    badge.textContent = pending > 1 ? `Building (${pending})` : `Building ${activeJob?.name ? activeJob.name.slice(0, 12) : '...'}`;
  }

  private isGlbHashReferenced(hash: string): boolean {
    return (
      this.localState.assets.some((a) => a.glbHash === hash) ||
      this.localState.terrain.some((t) => t.glbHash === hash) ||
      this.localState.units.some((u) => u.glbHash === hash)
    );
  }

  private getModelFormatLabel(
    glbHash?: string,
    reconstructionMode?: UnitAssetMeta['reconstructionMode'],
    terrainKind?: TerrainPiece['kind'],
  ): string {
    if (!glbHash) return terrainKind ?? 'Built-in';
    const glbKind = this.knownGlbKinds.get(glbHash);
    if (glbKind === 'gaussian-splat' || reconstructionMode === 'gaussian-splat') {
      return '2DGS Splat';
    }
    if (glbKind === 'mesh') {
      return 'Triangle Mesh';
    }
    return '3D Scan';
  }

  private async handleBackgroundScanDone(result: ScanWorkerSuccess): Promise<void> {
    this.setPreparingJobStage(result.jobId, 'Saving & registering 3D model...');
    const archiveId = this.scanJobArchiveIdById.get(result.jobId);
    const upgradeTarget = this.scanJobUpgradeTargetById.get(result.jobId);
    try {
      this.scanJobKindById.delete(result.jobId);
      for (let i = this.failedScanNotices.length - 1; i >= 0; i--) {
        const f = this.failedScanNotices[i];
        if (f.jobId === result.jobId || (archiveId && f.archiveId === archiveId)) {
          this.failedScanNotices.splice(i, 1);
        }
      }

      // Capture worker mesh stats, GLB binary, calibrated poses, and lossless RLE masks when debugging!
      if (this.debugRecorder.enabled || result.diagnostics) {
        this.debugRecorder.recordScanResult(result.jobId, result);
        this.syncDebugUi();
      }

      // Apply and persist auto-calibrated phone camera FOV across the app.
      if (this.videoEl.videoWidth > 0 && this.videoEl.videoHeight > 0) {
        this.applyCalibratedFov(result.calibratedFovDeg, this.videoEl.videoWidth, this.videoEl.videoHeight);
      }

      const hash = await sha256Hex(result.glbBuffer);
      const glbKind = inspectGlbKind(result.glbBuffer);
      this.knownGlbKinds.set(hash, glbKind);
      await saveGlbBlob(hash, result.glbBuffer);
      this.knownGlbHashes.add(hash);
      await this.renderer.registerGlbBlob(hash, result.glbBuffer);

      const reconMode = result.reconstructionMode ?? (glbKind === 'gaussian-splat' ? 'gaussian-splat' : 'tsdf');
      const boardCenterX = 0;
      const boardCenterY = 0;
      const nowMs = Date.now();
      const geomSummary =
        reconMode === 'gaussian-splat'
          ? `${result.occupiedVoxels} splats`
          : `${result.triangleCount} tris`;

      // Record updated build timestamp & stats on the retained scan archive so Site Data reflects upgrades.
      if (archiveId) {
        const arch = await this.loadRetainedArchiveWithFallback(archiveId);
        if (arch) {
          arch.lastBuiltAtMs = nowMs;
          arch.calibratedFovDeg = result.calibratedFovDeg;
          arch.reconstructionMode = reconMode;
          arch.lastBuiltSplatCount = reconMode === 'gaussian-splat' ? result.occupiedVoxels : undefined;
          if (this.retainedArchiveFallback.has(archiveId)) {
            this.retainedArchiveFallback.set(archiveId, arch);
          }
          await saveScanArchive(arch).catch(() => {
            this.retainedArchiveFallback.set(archiveId, arch);
          });
        }
      }

      if (result.kind === 'mini') {
        const heightM = Math.max(0.02, result.sizeM[2]);
        const newColorSig = this.renderer.getGlbColorSignature(hash);
        const existingAsset =
          upgradeTarget?.kind === 'unit'
            ? this.localState.assets.find((a) => a.id === upgradeTarget.id)
            : undefined;

        if (existingAsset) {
          const oldHash = existingAsset.glbHash;
          existingAsset.heightM = heightM;
          existingAsset.footprintWidthM = result.sizeM[0];
          existingAsset.footprintDepthM = result.sizeM[1];
          existingAsset.silhouette = 'custom-glb';
          existingAsset.glbHash = hash;
          existingAsset.reconstructionMode = reconMode;
          if (archiveId) existingAsset.scanArchiveId = archiveId;
          existingAsset.colorSignature = newColorSig;
          existingAsset.templates = undefined;
          existingAsset.updatedAt = nowMs;

          for (const u of this.localState.units) {
            if (u.assetId === existingAsset.id) {
              u.glbHash = hash;
              u.heightM = heightM;
              u.footprintWidthM = result.sizeM[0];
              u.footprintDepthM = result.sizeM[1];
              u.colorSignature = newColorSig;
              u.silhouette = 'custom-glb';
              u.updatedAt = nowMs;
            }
          }
          this.hasLocalBoardEdits = true;
          this.preparingScanJobs.delete(result.jobId);
          if (oldHash && oldHash !== hash && !this.isGlbHashReferenced(oldHash)) {
            await deleteGlbBlob(oldHash);
            this.knownGlbHashes.delete(oldHash);
            this.knownGlbKinds.delete(oldHash);
            this.renderer.unregisterGlbBlob(oldHash);
          }
          await this.commitLocalState();
          this.syncUiFromState();
          this.scheduleAutoIndex([existingAsset.id]);
          this.log(
            `Upgraded mini "${existingAsset.name}" -> ${reconMode} in ${result.elapsedMs}ms (${geomSummary}).`,
          );
          this.toast(`✓ Upgraded "${existingAsset.name}" (${geomSummary})!`);
        } else {
          const newAsset: UnitAssetMeta = {
            id: `scan-${hash}`,
            name: result.name,
            faction: 'Camera Scan',
            baseId: result.baseId,
            baseRotationDeg: result.baseRotationDeg,
            heightM,
            footprintWidthM: result.sizeM[0],
            footprintDepthM: result.sizeM[1],
            colorHex: this.localState.colorHex,
            silhouette: 'custom-glb',
            glbHash: hash,
            scanArchiveId: archiveId,
            reconstructionMode: reconMode,
            colorSignature: newColorSig,
            updatedAt: nowMs,
          };
          this.hasLocalBoardEdits = true;
          this.localState.assets.push(newAsset);
          this.localState.units.push({
            id: `${this.siteId}-scanned-${nowMs}`,
            siteId: this.siteId,
            assetId: newAsset.id,
            label: result.name,
            xM: boardCenterX + ((this.localState.units.length % 5) - 2) * 0.036,
            yM: boardCenterY,
            zM: 0,
            yawRad: 0,
            baseId: result.baseId,
            baseRotationDeg: result.baseRotationDeg,
            heightM,
            footprintWidthM: result.sizeM[0],
            footprintDepthM: result.sizeM[1],
            colorHex: this.localState.colorHex,
            silhouette: 'custom-glb',
            glbHash: hash,
            confidence: 1,
            updatedAt: nowMs,
          });
          this.preparingScanJobs.delete(result.jobId);
          await this.commitLocalState();
          this.syncUiFromState();
          this.activePlaceAssetId = newAsset.id;
          this.scheduleAutoIndex([newAsset.id]);

          this.log(
            `Built mini "${result.name}" in ${result.elapsedMs}ms (FOV=${result.calibratedFovDeg.toFixed(1)}°, ${geomSummary}, ${(result.sizeM[0] * 1000).toFixed(0)}x${(result.sizeM[1] * 1000).toFixed(0)}x${(heightM * 1000).toFixed(0)} mm).`,
          );
          this.toast(`✓ Built "${result.name}" (${(heightM * 1000).toFixed(0)} mm, ${result.elapsedMs} ms) — saved in Models!`);

          if (!this.scanSession && this.viewMode === 'orbit') {
            this.renderer.focusOnPoint(boardCenterX, boardCenterY, heightM * 0.45, Math.max(0.14, heightM * 3.4));
          }
        }
      } else {
        const existingTerrain =
          upgradeTarget?.kind === 'terrain'
            ? this.localState.terrain.find((t) => t.id === upgradeTarget.id)
            : undefined;
        const placeX = existingTerrain
          ? existingTerrain.xM
          : result.usingCoaster
            ? boardCenterX
            : result.volume.centerXM;
        const placeY = existingTerrain
          ? existingTerrain.yM
          : result.usingCoaster
            ? boardCenterY
            : result.volume.centerYM;
        const shiftedPlanes: SupportPlane[] = result.supportPlanes.map((p) => ({
          ...p,
          minXM: p.minXM + placeX,
          maxXM: p.maxXM + placeX,
          minYM: p.minYM + placeY,
          maxYM: p.maxYM + placeY,
        }));

        if (existingTerrain) {
          const oldHash = existingTerrain.glbHash;
          existingTerrain.widthM = result.sizeM[0];
          existingTerrain.depthM = result.sizeM[1];
          existingTerrain.heightM = result.sizeM[2];
          existingTerrain.glbHash = hash;
          existingTerrain.kind = 'custom-glb';
          existingTerrain.supportPlanes = shiftedPlanes;
          existingTerrain.reconstructionMode = reconMode;
          if (archiveId) existingTerrain.scanArchiveId = archiveId;
          existingTerrain.updatedAt = nowMs;

          this.hasLocalBoardEdits = true;
          this.preparingScanJobs.delete(result.jobId);
          if (oldHash && oldHash !== hash && !this.isGlbHashReferenced(oldHash)) {
            await deleteGlbBlob(oldHash);
            this.knownGlbHashes.delete(oldHash);
            this.knownGlbKinds.delete(oldHash);
            this.renderer.unregisterGlbBlob(oldHash);
          }
          await this.commitLocalState();
          this.syncUiFromState();
          this.log(`Upgraded terrain "${existingTerrain.name}" -> ${reconMode} (${geomSummary}).`);
          this.toast(`✓ Upgraded terrain "${existingTerrain.name}" (${geomSummary})!`);
        } else {
          const piece: TerrainPiece = {
            id: `${this.siteId}-scan-terrain-${nowMs}`,
            siteId: this.siteId,
            name: result.name,
            xM: placeX,
            yM: placeY,
            zM: 0,
            yawRad: 0,
            widthM: result.sizeM[0],
            depthM: result.sizeM[1],
            heightM: result.sizeM[2],
            glbHash: hash,
            scanArchiveId: archiveId,
            reconstructionMode: reconMode,
            kind: 'custom-glb',
            supportPlanes: shiftedPlanes,
            updatedAt: nowMs,
          };
          this.hasLocalBoardEdits = true;
          this.localState.terrain.push(piece);
          this.preparingScanJobs.delete(result.jobId);
          await this.commitLocalState();
          this.syncUiFromState();
          this.log(
            `Built terrain "${result.name}" in ${result.elapsedMs}ms (FOV=${result.calibratedFovDeg.toFixed(1)}°, ${geomSummary}, ${shiftedPlanes.length} elevated floors).`,
          );
          this.toast(`✓ Built terrain "${result.name}" (${result.elapsedMs} ms, ${shiftedPlanes.length} elevated floors)!`);

          if (!this.scanSession && this.viewMode === 'orbit') {
            this.renderer.focusOnPoint(placeX, placeY, result.sizeM[2] * 0.45, Math.max(0.26, result.sizeM[2] * 3.2));
          }
        }
      }
    } finally {
      this.scanJobArchiveIdById.delete(result.jobId);
      this.scanJobUpgradeTargetById.delete(result.jobId);
      this.preparingScanJobs.delete(result.jobId);
      this.updateBuildQueueBadge();
      void this.renderStorageBrowser();
    }
  }

  private setTool(tool: ActiveTool): void {
    this.activeTool = tool;
    if (this.activeTool === 'place-unit' || this.activeTool === 'place-terrain') {
      this.clearSelectedPieces();
    }

    const banner = el<HTMLDivElement>('tool-banner');
    const bannerLabel = el<HTMLElement>('tool-banner-label');
    if (this.activeTool === 'place-unit') {
      const asset = this.localState.assets.find((a) => a.id === this.activePlaceAssetId) ?? this.localState.assets[0];
      bannerLabel.textContent = `Place: ${asset?.name ?? 'Unit'} · Tap board`;
      banner.classList.remove('hidden');
    } else if (this.activeTool === 'place-terrain') {
      bannerLabel.textContent = 'Place Terrain · Tap board';
      banner.classList.remove('hidden');
    } else {
      banner.classList.add('hidden');
      this.hideToast();
    }
  }

  private startPlaceUnit(assetId: string): void {
    this.activePlaceAssetId = assetId;
    this.setTool('place-unit');
    el<HTMLElement>('drawer').classList.remove('drawer-open');
    this.syncDrawerCameraPause(false);
  }

  private openModelsTab(): void {
    const drawer = el<HTMLElement>('drawer');
    drawer.classList.add('drawer-open');
    this.syncDrawerCameraPause(true);
    document.querySelectorAll('.tab').forEach((b) => b.classList.remove('tab-active'));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    document.querySelector<HTMLButtonElement>('.tab[data-tab="army"]')?.classList.add('tab-active');
    document.getElementById('tab-army')?.classList.add('active');
    this.renderModelLibrary();
  }

  private async checkForNewerDeploy(): Promise<void> {
    if (!window.location.protocol.startsWith('http')) return;
    const curScript = document
      .querySelector<HTMLScriptElement>('script[type="module"][src*="assets/index-"]')
      ?.getAttribute('src');
    if (!curScript) return;
    try {
      const checkUrl = `${window.location.pathname}?_vcheck=${Date.now()}`;
      const resp = await fetch(checkUrl, { cache: 'no-store' });
      if (!resp.ok) return;
      const html = await resp.text();
      const match = html.match(/src="([^"]*assets\/index-[^"]+\.js)"/);
      if (match && match[1] && match[1] !== curScript) {
        el<HTMLButtonElement>('badge-update-app').classList.remove('hidden');
        if (!this.updateBannerShown) {
          this.updateBannerShown = true;
          this.toast('New app version is live — tap "Update Live" in top bar to reload.', 5500);
        }
      }
    } catch {
      // Ignore network/offline errors during deploy check.
    }
  }

  private reloadLatestBuild(): void {
    const nextUrl = new URL(window.location.href);
    nextUrl.searchParams.set('v', String(Date.now()));
    window.location.replace(nextUrl.toString());
  }

  private syncSelectionUi(): void {
    this.renderer.setSelectedPieces(this.selectedPieces.map((p) => ({ kind: p.kind, id: p.id })));
    const bar = el<HTMLElement>('selection-bar');
    const syncBadge = el<HTMLElement>('sync-fab-count');
    const selectedUnitCount = this.selectedPieces.filter((p) => p.kind === 'unit').length;
    if (selectedUnitCount > 0) {
      syncBadge.textContent = String(selectedUnitCount);
      syncBadge.classList.remove('hidden');
    } else {
      syncBadge.classList.add('hidden');
    }

    if (this.selectedPieces.length === 0) {
      bar.classList.add('hidden');
      return;
    }

    if (this.selectedPieces.length === 1) {
      const single = this.selectedPieces[0];
      const isSingleUnit = single.kind === 'unit';
      el<HTMLElement>('selection-label').textContent = `${isSingleUnit ? 'Unit' : 'Terrain'}: ${single.label}`;
      el<HTMLButtonElement>('btn-selected-locate').classList.toggle('hidden', !isSingleUnit);
      el<HTMLButtonElement>('btn-selected-finetune').classList.toggle('hidden', !isSingleUnit);
      el<HTMLButtonElement>('btn-selected-flip180').classList.toggle('hidden', !isSingleUnit);
      const editBtn = el<HTMLButtonElement>('btn-selected-edit');
      editBtn.classList.toggle(
        'hidden',
        isSingleUnit && (!single.assetId || !this.localState.assets.some((a) => a.id === single.assetId)),
      );
    } else {
      el<HTMLElement>('selection-label').textContent = `${this.selectedPieces.length} units selected`;
      el<HTMLButtonElement>('btn-selected-locate').classList.add('hidden');
      el<HTMLButtonElement>('btn-selected-finetune').classList.add('hidden');
      el<HTMLButtonElement>('btn-selected-flip180').classList.add('hidden');
      el<HTMLButtonElement>('btn-selected-edit').classList.add('hidden');
    }
    bar.classList.remove('hidden');
  }

  private toggleBoardPieceSelection(piece: {
    kind: 'unit' | 'terrain';
    id: string;
    siteId: string;
    label: string;
    assetId?: string;
  }): void {
    const existingIdx = this.selectedPieces.findIndex((p) => p.kind === piece.kind && p.id === piece.id);
    if (existingIdx >= 0) {
      // Second tap on an already-selected piece deselects it.
      this.selectedPieces.splice(existingIdx, 1);
    } else if (piece.kind === 'terrain') {
      // Terrain selects cleanly as a single piece.
      this.selectedPieces = [piece];
    } else {
      // Selecting a unit supports multi-selection while clearing any terrain selection.
      this.selectedPieces = this.selectedPieces.filter((p) => p.kind === 'unit');
      this.selectedPieces.push(piece);
    }
    this.syncSelectionUi();
  }

  private pruneSelectedPieces(): void {
    const before = this.selectedPieces.length;
    this.selectedPieces = this.selectedPieces.filter((p) =>
      p.kind === 'unit'
        ? this.localState.units.some((u) => u.id === p.id)
        : this.localState.terrain.some((t) => t.id === p.id),
    );
    if (this.selectedPieces.length !== before) {
      this.syncSelectionUi();
    }
  }

  private clearSelectedPieces(): void {
    this.selectedPieces = [];
    this.syncSelectionUi();
  }

  private editSelectedPiece(): void {
    if (this.selectedPieces.length !== 1) return;
    const single = this.selectedPieces[0];
    if (single.kind === 'unit') {
      if (single.assetId) {
        this.openModelViewer({ kind: 'unit', id: single.assetId });
      }
    } else {
      this.openModelViewer({ kind: 'terrain', id: single.id });
    }
  }

  private async removeSelectedPieces(): Promise<void> {
    const targets = this.selectedPieces.slice();
    if (targets.length === 0) return;
    this.clearSelectedPieces();

    let removedCount = 0;
    const removedNames: string[] = [];
    for (const sel of targets) {
      const { removed, orphanedGlbHash } = removeBoardPiece(this.localState, { kind: sel.kind, id: sel.id });
      if (!removed) continue;
      removedCount++;
      removedNames.push(sel.label);
      if (orphanedGlbHash) {
        await deleteGlbBlob(orphanedGlbHash);
        this.knownGlbHashes.delete(orphanedGlbHash);
        this.renderer.unregisterGlbBlob(orphanedGlbHash);
      }
    }
    if (removedCount === 0) return;
    await this.commitLocalState();
    this.syncUiFromState();
    this.toast(
      removedCount === 1
        ? `Removed "${removedNames[0]}" from board.`
        : `Removed ${removedCount} models from board.`,
    );
  }

  private async removePlacedUnitFromBoard(unitId: string): Promise<void> {
    const unit = this.localState.units.find((u) => u.id === unitId);
    if (!removePlacedUnit(this.localState, unitId)) return;
    this.pruneSelectedPieces();
    await this.commitLocalState();
    this.syncUiFromState();
    if (unit) {
      this.toast(`Removed "${unit.label}" from board.`);
    }
  }

  private handleViewportTap(ev: MouseEvent): void {
    // Ignore pointer drags when orbiting the 3D scene so camera rotation doesn't accidentally tap/select.
    if (this.pointerDownPt && Math.hypot(ev.clientX - this.pointerDownPt.x, ev.clientY - this.pointerDownPt.y) > 8) {
      return;
    }

    // When Orbit Scanner is open on the board (not using a centered coaster), tapping the board repositions the golden scan ring!
    if (this.scanSession && !this.scanSession.usingCoaster) {
      const pt = this.renderer.pickBoardPoint(ev.clientX, ev.clientY);
      if (pt) {
        this.scanSession.volume.centerXM = pt[0];
        this.scanSession.volume.centerYM = pt[1];
        this.scanSession.volume.baseZM = pt[2];
        this.renderer.setScanVolumeGuide(
          this.scanSession.volume,
          this.scanSession.sectors,
          this.scanSession.currentRing,
          this.scanSession.currentSector,
          this.scanSession.phase,
        );
        this.toast(
          `Centered scan ring at (${(pt[0] * 1000).toFixed(0)} mm, ${(pt[1] * 1000).toFixed(0)} mm) — tap Start Orbit Capture.`,
        );
      }
      return;
    }

    if (this.activeTool === 'none') {
      const picked = this.renderer.pickBoardPiece(ev.clientX, ev.clientY);
      if (!picked) {
        if (this.selectedPieces.length > 0) this.clearSelectedPieces();
        return;
      }
      if (picked.siteId !== this.siteId) {
        const ownerState = this.remoteStates.get(picked.siteId);
        const samePlayer =
          ownerState &&
          getEffectivePlayerId(ownerState) === getEffectivePlayerId(this.localState);
        if (!samePlayer) {
          this.toast('Opponent piece — switch to or join their Side in P2P Room to control shared devices.');
          return;
        }
      }
      if (picked.kind === 'unit') {
        const unit = this.localState.units.find((u) => u.id === picked.id);
        if (!unit) return;
        this.toggleBoardPieceSelection({
          kind: 'unit',
          id: unit.id,
          siteId: unit.siteId,
          label: unit.label,
          assetId: unit.assetId,
        });
      } else {
        const piece = this.localState.terrain.find((t) => t.id === picked.id);
        if (!piece) return;
        this.toggleBoardPieceSelection({
          kind: 'terrain',
          id: piece.id,
          siteId: piece.siteId,
          label: piece.name,
        });
      }
      return;
    }
    const pt = this.renderer.pickBoardPoint(ev.clientX, ev.clientY);
    if (!pt) return;

    if (this.activeTool === 'place-unit') {
      const asset =
        this.localState.assets.find((a) => a.id === this.activePlaceAssetId) ?? this.localState.assets[0];
      if (!asset) {
        this.toast('No unit models in library — Scan or Import a model first.');
        this.setTool('none');
        return;
      }
      const placedNow = Date.now();
      const unit: PlacedUnit = {
        id: `${this.siteId}-u-${placedNow}`,
        siteId: this.siteId,
        assetId: asset.id,
        label: asset.name,
        xM: pt[0],
        yM: pt[1],
        zM: pt[2],
        yawRad: 0,
        baseId: asset.baseId,
        baseRotationDeg: asset.baseRotationDeg ?? 0,
        heightM: asset.heightM,
        footprintWidthM: asset.footprintWidthM,
        footprintDepthM: asset.footprintDepthM,
        colorHex: asset.colorHex,
        silhouette: asset.silhouette,
        glbHash: asset.glbHash,
        confidence: 1,
        updatedAt: placedNow,
      };
      this.hasLocalBoardEdits = true;
      this.localState.units.push(unit);
      void this.commitLocalState();
      this.scheduleAutoIndex([asset.id]);
      this.toast(
        `Placed ${asset.name} at (${(pt[0] / INCH_TO_M).toFixed(1)}", ${(pt[1] / INCH_TO_M).toFixed(1)}", z=${(pt[2] * 1000).toFixed(0)}mm)`,
      );
      return;
    }

    if (this.activeTool === 'place-terrain') {
      const kind = el<HTMLSelectElement>('select-terrain-kind').value as TerrainPiece['kind'];
      const isDesk = this.localState.boardPresetId === 'letter-8.5x11';
      const dims =
        kind === 'ruin-2story'
          ? isDesk
            ? [0.075, 0.065, 0.068]
            : [6 * INCH_TO_M, 5 * INCH_TO_M, 5.5 * INCH_TO_M]
          : kind === 'ruin-1story'
            ? isDesk
              ? [0.065, 0.052, 0.042]
              : [5 * INCH_TO_M, 4 * INCH_TO_M, 3.2 * INCH_TO_M]
            : kind === 'crate-stack'
              ? isDesk
                ? [0.055, 0.032, 0.032]
                : [4.5 * INCH_TO_M, 2.5 * INCH_TO_M, 2.2 * INCH_TO_M]
              : isDesk
                ? [0.06, 0.06, 0.014]
                : [5 * INCH_TO_M, 5 * INCH_TO_M, 1 * INCH_TO_M];

      const basePiece = {
        id: `${this.siteId}-t-${Date.now()}`,
        siteId: this.siteId,
        name: kind.replace('-', ' '),
        xM: pt[0],
        yM: pt[1],
        zM: 0,
        yawRad: 0,
        widthM: dims[0],
        depthM: dims[1],
        heightM: dims[2],
        kind,
      };
      const piece: TerrainPiece = {
        ...basePiece,
        supportPlanes: computeProceduralSupportPlanes(basePiece),
        updatedAt: Date.now(),
      };
      this.hasLocalBoardEdits = true;
      this.localState.terrain.push(piece);
      void this.commitLocalState();
      this.syncUiFromState();
      this.setTool('none');
      this.toast(`Placed static ${piece.name} (${piece.supportPlanes.length} elevated support surfaces).`);
    }
  }

  private loadSampleSkirmish(notify: boolean): void {
    const preset = getBoardPreset(this.localState.boardPresetId);
    const sample = buildSampleSkirmish(preset, this.siteId, this.localState.colorHex, this.localState.assets);
    this.localState.terrain = sample.terrain;
    this.localState.units = sample.units;
    this.hasLocalBoardEdits = notify;
    void this.commitLocalState();
    this.syncUiFromState();
    if (notify) this.toast('Loaded sample Warhammer 40k ruins & squad.');
  }

  private adoptMatchingRemoteSiblingStates(playerId: string): boolean {
    let anyChanged = false;
    for (const remote of this.remoteStates.values()) {
      if (getEffectivePlayerId(remote) !== playerId) continue;
      const res = syncPlayerSideInventory(this.localState, remote);
      if (res.changed) anyChanged = true;
    }
    if (anyChanged) {
      this.hasLocalBoardEdits = true;
    }
    return anyChanged;
  }

  private async linkToPeerPlayerSide(peer: PeerPresence): Promise<void> {
    const targetPid = peer.playerId?.trim() || peer.siteId;
    const remoteState = this.remoteStates.get(peer.siteId);
    const targetPlayerName =
      peer.playerName?.trim() ||
      remoteState?.playerName?.trim() ||
      peer.siteName ||
      'Player 1';
    const targetColor = remoteState?.colorHex || peer.colorHex || this.localState.colorHex;

    // If this device never left the initial auto-seeded skirmish, clear starter placeholders so they don't clutter the linked side.
    if (!this.hasLocalBoardEdits) {
      this.localState.units = [];
      this.localState.terrain = [];
      this.localState.assets = this.localState.assets.filter((a) => Boolean(a.glbHash));
    }

    this.localState.playerId = targetPid;
    this.localState.playerName = targetPlayerName;
    this.localState.colorHex = targetColor;
    savePlayerProfile(targetPid, targetPlayerName);

    this.adoptMatchingRemoteSiblingStates(targetPid);
    if (this.localState.assets.length === 0) {
      this.localState.assets = createDefaultArmyCatalog(targetColor);
    }

    this.hasLocalBoardEdits = true;
    await this.p2p.updateLocalPresence({
      playerId: targetPid,
      playerName: targetPlayerName,
      colorHex: targetColor,
    });
    await this.commitLocalState();
    this.syncUiFromState();
    this.renderPeerList(this.p2p.getPeers());
    this.toast(`Linked this device to "${targetPlayerName}" (${peer.siteName}'s side)!`);
  }

  private async joinCurrentRoom(): Promise<void> {
    const roomCode = el<HTMLInputElement>('input-room-code').value.trim() || 'sector-40k';
    window.history.replaceState(null, '', `#room=${encodeURIComponent(roomCode)}`);

    let turnConfig;
    const rawTurn = el<HTMLTextAreaElement>('input-turn-json').value.trim();
    if (rawTurn) {
      try {
        turnConfig = parseTurnConfigJson(rawTurn);
      } catch (err) {
        this.toast(`Ignoring invalid TURN JSON: ${err instanceof Error ? err.message : String(err)}`);
      }
    }

    await this.p2p.connect(
      roomCode,
      {
        siteId: this.siteId,
        siteName: this.localState.siteName,
        playerId: getEffectivePlayerId(this.localState),
        playerName: this.localState.playerName,
        role: this.peerRole,
        colorHex: this.localState.colorHex,
        webgpu: this.renderer.isWebGpuSupported,
      },
      this.localState,
      { turnConfig },
    );

    el<HTMLButtonElement>('btn-leave-room').classList.remove('hidden');
    this.updatePeerBadge();
  }

  private async leaveRoom(): Promise<void> {
    await this.p2p.disconnect();
    this.remoteStates.clear();
    this.remoteLocalizedFrames.clear();
    if (this.activeArViewSource !== 'local') {
      this.activeArViewSource = 'local';
      this.updateArViewportDisplay();
    } else {
      this.renderArViewSources();
    }
    this.refreshMergedScene();
    el<HTMLButtonElement>('btn-leave-room').classList.add('hidden');
    this.renderPeerList([]);
    this.updatePeerBadge();
    this.toast('Disconnected from P2P room.');
  }

  private async copyInviteLink(): Promise<void> {
    const roomCode = el<HTMLInputElement>('input-room-code').value.trim() || 'sector-40k';
    const url = `${window.location.origin}${window.location.pathname}#room=${encodeURIComponent(roomCode)}`;
    try {
      await navigator.clipboard.writeText(url);
      this.toast('Invite link copied! Open on another phone or desktop GPU tab.');
    } catch {
      this.toast(`Share URL: ${url}`);
    }
  }

  private async handleRemoteSiteState(state: SiteState, peerId: string): Promise<void> {
    const normalized = normalizeSiteStateToBattlefieldOrigin(state);
    this.remoteStates.set(normalized.siteId, normalized);

    const sameSide = getEffectivePlayerId(normalized) === getEffectivePlayerId(this.localState);
    if (sameSide) {
      if (!this.hasLocalBoardEdits && (normalized.units.length > 0 || normalized.assets.some((a) => Boolean(a.glbHash)))) {
        this.localState.units = [];
        this.localState.terrain = [];
        this.localState.assets = this.localState.assets.filter((a) => Boolean(a.glbHash));
      }
      const syncRes = syncPlayerSideInventory(this.localState, normalized);
      if (syncRes.changed) {
        this.hasLocalBoardEdits = true;
        savePlayerProfile(getEffectivePlayerId(this.localState), this.localState.playerName || 'Player 1');
        const roomCode = el<HTMLInputElement>('input-room-code').value.trim() || 'sector-40k';
        await saveLocalSiteState(roomCode, this.localState);
        this.syncUiFromState();
        this.scheduleAutoIndex(syncRes.adoptedAssets.map((a) => a.id));
      }
    }

    this.refreshMergedScene();
    this.renderPeerList(this.p2p.getPeers());
    this.renderModelLibrary();
    this.renderUnitList();

    // Automatically fetch any missing custom .glb terrain, unit, or library asset meshes P2P!
    const neededHashes = new Set<string>();
    for (const a of normalized.assets) if (a.glbHash) neededHashes.add(a.glbHash);
    for (const t of normalized.terrain) if (t.glbHash) neededHashes.add(t.glbHash);
    for (const u of normalized.units) if (u.glbHash) neededHashes.add(u.glbHash);

    for (const hash of neededHashes) {
      if (!this.knownGlbHashes.has(hash) || !this.renderer.getRegisteredGlb(hash)) {
        this.log(`Fetching missing 3D scan ${hash} P2P from ${normalized.siteName}...`);
        await this.p2p.fetchGlbFromPeer(hash, peerId);
      }
    }
  }

  private async importRemoteAssetCopy(remoteAsset: UnitAssetMeta, fromSiteName: string): Promise<void> {
    if (remoteAsset.glbHash && !this.renderer.getRegisteredGlb(remoteAsset.glbHash)) {
      const cached = await loadGlbBlob(remoteAsset.glbHash);
      if (cached) {
        try {
          await this.renderer.registerGlbBlob(remoteAsset.glbHash, cached);
          this.knownGlbHashes.add(remoteAsset.glbHash);
        } catch {
          // Re-fetch from peer if cached copy was unreadable.
        }
      }
      if (!this.renderer.getRegisteredGlb(remoteAsset.glbHash)) {
        const owner = this.p2p.getPeers().find((p) => {
          const st = this.remoteStates.get(p.siteId);
          return (
            st &&
            (st.assets.some((a) => a.glbHash === remoteAsset.glbHash) ||
              st.units.some((u) => u.glbHash === remoteAsset.glbHash) ||
              st.terrain.some((t) => t.glbHash === remoteAsset.glbHash))
          );
        });
        if (owner) {
          this.toast(`Downloading 3D mesh for "${remoteAsset.name}" from ${fromSiteName}...`);
          await this.p2p.fetchGlbFromPeer(remoteAsset.glbHash, owner.peerId);
        }
      }
    }

    const existing = this.localState.assets.find(
      (a) => (remoteAsset.glbHash && a.glbHash === remoteAsset.glbHash) || a.id === remoteAsset.id,
    );
    if (existing) {
      this.activePlaceAssetId = existing.id;
      this.toast(`"${existing.name}" is already in your local army library.`);
      return;
    }
    const copy: UnitAssetMeta = {
      ...remoteAsset,
      id: remoteAsset.glbHash ? `peer-${remoteAsset.glbHash.slice(0, 12)}` : `peer-${Date.now()}`,
      colorHex: this.localState.colorHex,
    };
    this.localState.assets.push(copy);
    await this.commitLocalState();
    this.syncUiFromState();
    this.activePlaceAssetId = copy.id;
    this.scheduleAutoIndex([copy.id]);
    this.toast(`Added copy of "${copy.name}" from ${fromSiteName} to your local library.`);
  }

  private async handleGlbReceived(hash: string, buf: ArrayBuffer, peerId: string): Promise<void> {
    try {
      await saveGlbBlob(hash, buf);
      await this.renderer.registerGlbBlob(hash, buf);
      this.knownGlbHashes.add(hash);
    } catch (err) {
      this.log(`Failed to register P2P 3D scan ${hash}: ${err instanceof Error ? err.message : String(err)}`);
      return;
    }
    this.renderModelLibrary();
    const unindexedUsingHash = this.localState.assets
      .filter((a) => a.glbHash === hash && (!a.templates || a.templates.length === 0))
      .map((a) => a.id);
    if (unindexedUsingHash.length > 0) {
      this.scheduleAutoIndex(unindexedUsingHash);
    }
    if (this.viewerTarget) {
      if (this.viewerTarget.kind === 'unit') {
        const activeAsset = this.localState.assets.find((a) => a.id === this.viewerTarget?.id);
        if (activeAsset?.glbHash === hash) {
          this.previewViewerBaseEdits();
        }
      } else {
        const piece = this.localState.terrain.find((t) => t.id === this.viewerTarget?.id);
        if (piece?.glbHash === hash) {
          const glb = this.renderer.getRegisteredGlb(hash);
          this.modelViewer.showTerrainPiece(piece, this.localState.colorHex, glb);
        }
      }
    }
    this.log(`Received 3D scan ${hash} (${(buf.byteLength / 1024).toFixed(0)} KB) from ${peerId.slice(0, 8)}.`);
    this.toast(`Synced 3D scan (${(buf.byteLength / 1024).toFixed(0)} KB) from peer!`, 2600);
  }

  private buildNetworkState(): SiteState {
    const jobs = this.getAllPendingScanJobs();
    const lightweightAssets = this.localState.assets.map((a) => {
      if (!a.templates || a.templates.length === 0) return a;
      return {
        ...a,
        templates: a.templates.map((t) => ({
          elevationDeg: t.elevationDeg,
          yawRad: t.yawRad,
          embedding: t.embedding,
        })),
      };
    });
    if (jobs.length === 0) {
      return { ...this.localState, assets: lightweightAssets };
    }
    const pendingScans: PendingScanInfo[] = jobs.map(
      ({ jobId, name, kind, state, viewCount, baseId, baseRotationDeg, queuedAtMs, startedAtMs }) => ({
        jobId,
        name,
        kind,
        state,
        viewCount,
        baseId,
        baseRotationDeg,
        queuedAtMs,
        startedAtMs,
      }),
    );
    return { ...this.localState, assets: lightweightAssets, pendingScans };
  }

  private async commitLocalState(): Promise<void> {
    this.localState.updatedAt = Date.now();
    this.refreshMergedScene();
    this.renderUnitList();
    const roomCode = el<HTMLInputElement>('input-room-code').value.trim() || 'sector-40k';
    await saveLocalSiteState(roomCode, this.localState);
    await this.p2p.broadcastLocalState(this.buildNetworkState());
  }

  private refreshMergedScene(): void {
    const merged = mergeSiteStates(this.localState, this.remoteStates);
    this.renderer.updateSites(merged);
  }

  private syncUiFromState(): void {
    el<HTMLInputElement>('input-player-name').value = this.localState.playerName || 'Player 1';
    el<HTMLInputElement>('input-player-id').value = getEffectivePlayerId(this.localState);
    el<HTMLInputElement>('input-site-name').value = this.localState.siteName;
    el<HTMLInputElement>('input-site-color').value = this.localState.colorHex;
    el<HTMLSelectElement>('select-board-preset').value = this.localState.boardPresetId;
    el<HTMLParagraphElement>('board-preset-desc').textContent = getBoardPreset(this.localState.boardPresetId).description;

    this.pruneSelectedPieces();
    this.renderModelLibrary();
    this.renderUnitList();
  }

  private renderModelLibrary(): void {
    const pendingJobs = this.getAllPendingScanJobs();
    const miniJobs = pendingJobs.filter((j) => j.kind === 'mini');
    const terrainJobs = pendingJobs.filter((j) => j.kind === 'terrain');
    const miniFailures = this.failedScanNotices.filter((f) => f.kind === 'mini');
    const terrainFailures = this.failedScanNotices.filter((f) => f.kind === 'terrain');

    const remotePendingMinis: Array<{ siteName: string; colorHex: string; scan: PendingScanInfo }> = [];
    const remotePendingTerrain: Array<{ siteName: string; colorHex: string; scan: PendingScanInfo }> = [];
    const remoteCustomAssets: Array<{ siteName: string; colorHex: string; asset: UnitAssetMeta }> = [];
    const remoteTerrains: Array<{ siteName: string; colorHex: string; piece: TerrainPiece }> = [];
    const localGlbHashes = new Set(this.localState.assets.map((a) => a.glbHash).filter(Boolean));
    const localPlayerId = getEffectivePlayerId(this.localState);
    for (const remote of this.remoteStates.values()) {
      for (const scan of remote.pendingScans ?? []) {
        const entry = { siteName: remote.siteName, colorHex: remote.colorHex, scan };
        if (scan.kind === 'mini') remotePendingMinis.push(entry);
        else remotePendingTerrain.push(entry);
      }
      // Sibling devices on our own player side sync directly into `localState` above.
      if (getEffectivePlayerId(remote) === localPlayerId) continue;
      for (const a of remote.assets) {
        if (a.glbHash && !localGlbHashes.has(a.glbHash)) {
          remoteCustomAssets.push({ siteName: remote.siteName, colorHex: remote.colorHex, asset: a });
        }
      }
      for (const t of remote.terrain) {
        remoteTerrains.push({ siteName: remote.siteName, colorHex: remote.colorHex, piece: t });
      }
    }

    const appendPendingJobCard = (
      listEl: HTMLUListElement,
      job: ScanQueueJobSummary & { stage?: string },
    ): void => {
      const li = document.createElement('li');
      li.className = 'model-item model-item-building';

      const statusText =
        job.state === 'building'
          ? job.usingMainThreadFallback
            ? 'In Progress (Main Thread)...'
            : 'In Progress...'
          : 'Queued...';

      const head = document.createElement('div');
      head.className = 'model-item-head';
      head.innerHTML = `<span><span class="swatch" style="background:${this.localState.colorHex}"></span><strong>${escapeHtml(job.name)}</strong></span><span class="pill pill-warn">${statusText}</span>`;

      const meta = document.createElement('div');
      meta.className = 'model-item-meta';
      const baseSummary =
        job.kind === 'mini' ? `${formatBaseSummary(job.baseId, job.baseRotationDeg)} · ` : '';
      const stagePrefix = job.stage ? `${job.stage} · ` : 'Computing 3D mesh · ';
      meta.textContent = `${stagePrefix}${job.viewCount} views · ${baseSummary}auto-appears when ready`;

      const bar = document.createElement('div');
      bar.className = 'build-progress-bar';
      const fill = document.createElement('div');
      fill.className = 'build-progress-fill';
      bar.appendChild(fill);

      li.append(head, meta, bar);
      listEl.appendChild(li);
    };

    const appendRemotePendingCard = (
      listEl: HTMLUListElement,
      entry: { siteName: string; colorHex: string; scan: PendingScanInfo },
    ): void => {
      const li = document.createElement('li');
      li.className = 'model-item model-item-building';

      const head = document.createElement('div');
      head.className = 'model-item-head';
      head.innerHTML = `<span><span class="swatch" style="background:${entry.colorHex}"></span><strong>${escapeHtml(entry.scan.name)}</strong></span><span class="pill pill-warn">${escapeHtml(entry.siteName)} · In Progress...</span>`;

      const meta = document.createElement('div');
      meta.className = 'model-item-meta';
      meta.textContent = `Remote site computing 3D mesh from ${entry.scan.viewCount} views`;

      const bar = document.createElement('div');
      bar.className = 'build-progress-bar';
      const fill = document.createElement('div');
      fill.className = 'build-progress-fill';
      bar.appendChild(fill);

      li.append(head, meta, bar);
      listEl.appendChild(li);
    };

    const appendFailedCard = (
      listEl: HTMLUListElement,
      failure: {
        jobId: string;
        name: string;
        kind: ScanTargetKind;
        message: string;
        timestampMs: number;
        archiveId?: string;
      },
    ): void => {
      const li = document.createElement('li');
      li.className = 'model-item model-item-error';

      const head = document.createElement('div');
      head.className = 'model-item-head';
      head.innerHTML = `<strong>${escapeHtml(failure.name)}</strong><span class="pill pill-danger">Build Failed</span>`;

      const meta = document.createElement('div');
      meta.className = 'model-item-meta';
      const hasArchive = Boolean(
        failure.archiveId &&
        (this.knownScanArchiveIds.has(failure.archiveId) || this.retainedArchiveFallback.has(failure.archiveId)),
      );
      meta.textContent = hasArchive
        ? `${failure.message} (Raw scan retained — toggle Debug on and click Rebuild anytime to capture a log.)`
        : failure.message;

      const actions = document.createElement('div');
      actions.className = 'model-item-actions';

      if (hasArchive && failure.archiveId) {
        const archiveId = failure.archiveId;
        const rebuildBtn = document.createElement('button');
        rebuildBtn.className = 'btn btn-ok';
        rebuildBtn.textContent = 'Rebuild';
        rebuildBtn.addEventListener('click', () => {
          rebuildBtn.disabled = true;
          rebuildBtn.textContent = 'Rebuilding...';
          void this.upgradeScanArchiveById(archiveId);
        });
        actions.appendChild(rebuildBtn);
      }

      const dismissBtn = document.createElement('button');
      dismissBtn.className = 'btn btn-secondary';
      dismissBtn.textContent = 'Dismiss';
      dismissBtn.addEventListener('click', () => {
        const idx = this.failedScanNotices.findIndex((f) => f.jobId === failure.jobId);
        if (idx >= 0) this.failedScanNotices.splice(idx, 1);
        this.renderModelLibrary();
      });
      actions.appendChild(dismissBtn);

      li.append(head, meta, actions);
      listEl.appendChild(li);
    };

    // 1. Unit Model Library (In-Progress Scans + View, Rename, Index DINOv2, Delete + Remote Room Models).
    const assetList = el<HTMLUListElement>('asset-library-list');
    const activeMiniBuilds = miniJobs.length + remotePendingMinis.length;
    el<HTMLElement>('asset-count').textContent =
      activeMiniBuilds > 0
        ? `${this.localState.assets.length + remoteCustomAssets.length} + ${activeMiniBuilds} building`
        : remoteCustomAssets.length > 0
          ? `${this.localState.assets.length} + ${remoteCustomAssets.length} peer`
          : String(this.localState.assets.length);
    assetList.innerHTML = '';

    for (const job of miniJobs) appendPendingJobCard(assetList, job);
    for (const remote of remotePendingMinis) appendRemotePendingCard(assetList, remote);
    for (const failure of miniFailures) appendFailedCard(assetList, failure);

    if (
      this.localState.assets.length === 0 &&
      remoteCustomAssets.length === 0 &&
      activeMiniBuilds === 0 &&
      miniFailures.length === 0
    ) {
      assetList.innerHTML = '<li class="model-item"><span class="model-item-meta">No unit models yet — Scan or Import a .GLB above.</span></li>';
    } else {
      for (const a of this.localState.assets) {
        const li = document.createElement('li');
        li.className = 'model-item';
        const idxBadge = a.templates?.length ? `${a.templates.length} DINOv2 views` : 'Not indexed';
        const tagText = this.getModelFormatLabel(a.glbHash, a.reconstructionMode);
        const hasRawArchive = Boolean(a.scanArchiveId && this.knownScanArchiveIds.has(a.scanArchiveId));

        const head = document.createElement('div');
        head.className = 'model-item-head';
        head.innerHTML = `<span><span class="swatch" style="background:${a.colorHex}"></span><strong>${escapeHtml(a.name)}</strong></span><span class="model-item-meta">${tagText}${hasRawArchive ? ' · Raw Saved' : ''}</span>`;

        const meta = document.createElement('div');
        meta.className = 'model-item-meta';
        const updatedText = a.glbHash && a.updatedAt ? ` · Updated ${formatShortTimestamp(a.updatedAt)}` : '';
        meta.textContent = `${formatBaseSummary(a.baseId, a.baseRotationDeg)} · ${Math.round(a.heightM * 1000)} mm tall · ${idxBadge}${updatedText}`;

        const actions = document.createElement('div');
        actions.className = 'model-item-actions';

        const placeBtn = document.createElement('button');
        placeBtn.className = 'btn btn-primary';
        placeBtn.textContent = 'Place';
        placeBtn.addEventListener('click', () => this.startPlaceUnit(a.id));

        const editBtn = document.createElement('button');
        editBtn.className = 'btn btn-secondary';
        editBtn.textContent = 'Edit';
        editBtn.addEventListener('click', () => this.openModelViewer({ kind: 'unit', id: a.id }));

        actions.append(placeBtn, editBtn);

        if (hasRawArchive) {
          const upgBtn = document.createElement('button');
          upgBtn.className = tagText === '2DGS Splat' ? 'btn btn-secondary' : 'btn btn-ok';
          upgBtn.textContent = tagText === '2DGS Splat' ? 'Rebuild' : 'Upgrade';
          upgBtn.addEventListener('click', () => void this.upgradeModelFromRetainedScan('unit', a.id));
          actions.appendChild(upgBtn);
        }

        const delBtn = document.createElement('button');
        delBtn.className = 'btn btn-danger';
        delBtn.textContent = 'Delete';
        delBtn.addEventListener('click', () => void this.deleteUnitModel(a.id));

        actions.appendChild(delBtn);
        li.append(head, meta, actions);
        assetList.appendChild(li);
      }

      for (const remote of remoteCustomAssets) {
        const a = remote.asset;
        const li = document.createElement('li');
        li.className = 'model-item';

        const head = document.createElement('div');
        head.className = 'model-item-head';
        head.innerHTML = `<span><span class="swatch" style="background:${remote.colorHex}"></span><strong>${escapeHtml(a.name)}</strong></span><span class="pill pill-muted">${escapeHtml(remote.siteName)}</span>`;

        const meta = document.createElement('div');
        meta.className = 'model-item-meta';
        const glbReady = a.glbHash && this.knownGlbHashes.has(a.glbHash) ? '3D Synced' : 'Fetching P2P...';
        meta.textContent = `${formatBaseSummary(a.baseId, a.baseRotationDeg)} · ${Math.round(a.heightM * 1000)} mm tall · ${glbReady}`;

        const actions = document.createElement('div');
        actions.className = 'model-item-actions';

        const copyBtn = document.createElement('button');
        copyBtn.className = 'btn btn-secondary';
        copyBtn.textContent = 'Copy to My Army';
        copyBtn.addEventListener('click', () => void this.importRemoteAssetCopy(a, remote.siteName));
        actions.appendChild(copyBtn);

        li.append(head, meta, actions);
        assetList.appendChild(li);
      }
    }

    // 2. Terrain Library (In-Progress Scans + Edit/View, Remove/Delete + Remote Room Terrain).
    const terrainList = el<HTMLUListElement>('terrain-library-list');
    const activeTerrainBuilds = terrainJobs.length + remotePendingTerrain.length;
    el<HTMLElement>('terrain-count').textContent =
      activeTerrainBuilds > 0
        ? `${this.localState.terrain.length + remoteTerrains.length} + ${activeTerrainBuilds} building`
        : String(this.localState.terrain.length + remoteTerrains.length);
    terrainList.innerHTML = '';

    for (const job of terrainJobs) appendPendingJobCard(terrainList, job);
    for (const remote of remotePendingTerrain) appendRemotePendingCard(terrainList, remote);
    for (const failure of terrainFailures) appendFailedCard(terrainList, failure);

    if (
      this.localState.terrain.length === 0 &&
      remoteTerrains.length === 0 &&
      activeTerrainBuilds === 0 &&
      terrainFailures.length === 0
    ) {
      terrainList.innerHTML = '<li class="model-item"><span class="model-item-meta">No terrain placed yet.</span></li>';
    } else {
      for (const t of this.localState.terrain) {
        const li = document.createElement('li');
        li.className = 'model-item';
        const fmtLabel = this.getModelFormatLabel(t.glbHash, t.reconstructionMode, t.kind);
        const hasRawArchive = Boolean(t.scanArchiveId && this.knownScanArchiveIds.has(t.scanArchiveId));

        const head = document.createElement('div');
        head.className = 'model-item-head';
        head.innerHTML = `<strong>${escapeHtml(t.name)}</strong><span class="model-item-meta">${fmtLabel}${hasRawArchive ? ' · Raw Saved' : ''}</span>`;

        const meta = document.createElement('div');
        meta.className = 'model-item-meta';
        const updatedText = t.glbHash && t.updatedAt ? ` · Updated ${formatShortTimestamp(t.updatedAt)}` : '';
        meta.textContent = `${Math.round(t.widthM * 1000)}×${Math.round(t.depthM * 1000)}×${Math.round(t.heightM * 1000)} mm · ${t.supportPlanes.length} elevated floor${t.supportPlanes.length === 1 ? '' : 's'}${updatedText}`;

        const actions = document.createElement('div');
        actions.className = 'model-item-actions';

        const editBtn = document.createElement('button');
        editBtn.className = 'btn btn-secondary';
        editBtn.textContent = 'Edit';
        editBtn.addEventListener('click', () => this.openModelViewer({ kind: 'terrain', id: t.id }));
        actions.appendChild(editBtn);

        if (hasRawArchive) {
          const upgBtn = document.createElement('button');
          upgBtn.className = fmtLabel === '2DGS Splat' ? 'btn btn-secondary' : 'btn btn-ok';
          upgBtn.textContent = fmtLabel === '2DGS Splat' ? 'Rebuild' : 'Upgrade';
          upgBtn.addEventListener('click', () => void this.upgradeModelFromRetainedScan('terrain', t.id));
          actions.appendChild(upgBtn);
        }

        const delBtn = document.createElement('button');
        delBtn.className = 'btn btn-danger';
        delBtn.textContent = 'Remove';
        delBtn.addEventListener('click', () => void this.deleteTerrainModel(t.id));

        actions.appendChild(delBtn);
        li.append(head, meta, actions);
        terrainList.appendChild(li);
      }

      for (const remote of remoteTerrains) {
        const t = remote.piece;
        const li = document.createElement('li');
        li.className = 'model-item';

        const head = document.createElement('div');
        head.className = 'model-item-head';
        head.innerHTML = `<span><span class="swatch" style="background:${remote.colorHex}"></span><strong>${escapeHtml(t.name)}</strong></span><span class="pill pill-muted">${escapeHtml(remote.siteName)}</span>`;

        const meta = document.createElement('div');
        meta.className = 'model-item-meta';
        const updatedText = t.glbHash && t.updatedAt ? ` · Updated ${formatShortTimestamp(t.updatedAt)}` : '';
        meta.textContent = `${Math.round(t.widthM * 1000)}×${Math.round(t.depthM * 1000)}×${Math.round(t.heightM * 1000)} mm · ${t.supportPlanes.length} elevated floor${t.supportPlanes.length === 1 ? '' : 's'}${updatedText}`;

        li.append(head, meta);
        terrainList.appendChild(li);
      }
    }
  }

  private renderUnitList(): void {
    const list = el<HTMLUListElement>('unit-list');
    const localPlayerId = getEffectivePlayerId(this.localState);
    const remoteUnits: Array<{ siteName: string; colorHex: string; unit: PlacedUnit }> = [];
    for (const remote of this.remoteStates.values()) {
      if (getEffectivePlayerId(remote) === localPlayerId) continue;
      for (const u of remote.units) {
        remoteUnits.push({ siteName: remote.siteName, colorHex: remote.colorHex, unit: u });
      }
    }

    const totalUnits = this.localState.units.length + remoteUnits.length;
    el<HTMLElement>('unit-count').textContent =
      remoteUnits.length > 0
        ? `${this.localState.units.length} local + ${remoteUnits.length} peer`
        : String(this.localState.units.length);
    list.innerHTML = '';

    if (totalUnits === 0) {
      const li = document.createElement('li');
      li.className = 'empty';
      li.textContent = 'No units placed yet.';
      list.appendChild(li);
      return;
    }

    for (const u of this.localState.units) {
      const li = document.createElement('li');
      const posText = `(${(u.xM / INCH_TO_M).toFixed(1)}", ${(u.yM / INCH_TO_M).toFixed(1)}"${u.zM > 0.01 ? `, +${(u.zM / INCH_TO_M).toFixed(1)}"` : ''})`;
      li.innerHTML = `<span><span class="swatch" style="background:${u.colorHex}"></span>${escapeHtml(u.label)} <small style="color:#94a3b8">${posText}</small></span>`;

      const delBtn = document.createElement('button');
      delBtn.className = 'btn btn-danger';
      delBtn.style.padding = '3px 7px';
      delBtn.textContent = '×';
      delBtn.title = `Remove "${u.label}" from board`;
      delBtn.addEventListener('click', () => {
        void this.removePlacedUnitFromBoard(u.id);
      });
      li.appendChild(delBtn);
      list.appendChild(li);
    }

    for (const remote of remoteUnits) {
      const u = remote.unit;
      const li = document.createElement('li');
      const posText = `(${(u.xM / INCH_TO_M).toFixed(1)}", ${(u.yM / INCH_TO_M).toFixed(1)}"${u.zM > 0.01 ? `, +${(u.zM / INCH_TO_M).toFixed(1)}"` : ''})`;
      li.innerHTML = `<span><span class="swatch" style="background:${remote.colorHex}"></span>${escapeHtml(u.label)} <small style="color:#94a3b8">${posText}</small></span><span class="pill pill-muted">${escapeHtml(remote.siteName)}</span>`;
      list.appendChild(li);
    }
  }

  private renderPeerList(peers: PeerPresence[]): void {
    const list = el<HTMLUListElement>('peer-list');
    el<HTMLElement>('peer-count').textContent = String(peers.length);
    this.updatePeerBadge();
    list.innerHTML = '';

    if (!this.p2p.isConnected) {
      list.innerHTML = '<li class="empty">Not connected to a room yet.</li>';
      return;
    }
    if (peers.length === 0) {
      list.innerHTML = '<li class="empty">Waiting for remote sites or Desktop Compute Peer...</li>';
      return;
    }

    const localPlayerId = getEffectivePlayerId(this.localState);
    for (const p of peers) {
      const st = this.remoteStates.get(p.siteId);
      const peerPlayerId = st ? getEffectivePlayerId(st) : p.playerId?.trim() || p.siteId;
      const isSamePlayer = peerPlayerId === localPlayerId;
      const sideLabel = p.playerName || st?.playerName;
      const roleTag = p.role === 'compute-peer' ? 'GPU Peer' : isSamePlayer ? 'Same Side' : `${st?.units.length ?? 0} minis`;
      const li = document.createElement('li');
      const left = document.createElement('span');
      left.innerHTML = `<span class="swatch" style="background:${p.colorHex}"></span><strong>${escapeHtml(p.siteName)}</strong>${sideLabel ? ` <small style="color:#94a3b8">(${escapeHtml(sideLabel)})</small>` : ''}`;
      li.appendChild(left);

      const right = document.createElement('span');
      right.style.display = 'inline-flex';
      right.style.alignItems = 'center';
      right.style.gap = '6px';
      const remoteFrame = this.remoteLocalizedFrames.get(p.siteId);
      if (remoteFrame) {
        const viewBtn = document.createElement('button');
        viewBtn.className = 'btn btn-secondary';
        viewBtn.style.padding = '3px 8px';
        viewBtn.textContent = 'View Frame';
        viewBtn.title = `Inspect ${p.siteName}'s latest well-localized frame (${remoteFrame.qualityLabel})`;
        viewBtn.addEventListener('click', () => void this.viewRemoteLocalizedFrame(p.siteId));
        right.appendChild(viewBtn);
      }
      if (!isSamePlayer) {
        const linkBtn = document.createElement('button');
        linkBtn.className = 'btn btn-secondary';
        linkBtn.style.padding = '3px 8px';
        linkBtn.textContent = 'Join Side';
        linkBtn.title = `Link this device to share ${p.siteName}'s player side and army (>1 sites, 1 player)`;
        linkBtn.addEventListener('click', () => void this.linkToPeerPlayerSide(p));
        right.appendChild(linkBtn);
      }
      const badge = document.createElement('span');
      badge.className = `pill ${isSamePlayer || p.role === 'compute-peer' ? 'pill-ok' : 'pill-muted'}`;
      badge.textContent = roleTag;
      right.appendChild(badge);
      li.appendChild(right);
      list.appendChild(li);
    }
  }

  private updatePeerBadge(): void {
    const badge = el<HTMLSpanElement>('badge-peers');
    if (!this.p2p.isConnected) {
      badge.textContent = 'Offline';
      badge.className = 'pill pill-muted';
      return;
    }
    const peers = this.p2p.getPeers();
    const totalSites = peers.length + 1;
    const playerIds = new Set<string>([getEffectivePlayerId(this.localState)]);
    for (const p of peers) {
      const st = this.remoteStates.get(p.siteId);
      playerIds.add(st ? getEffectivePlayerId(st) : p.playerId?.trim() || p.siteId);
    }
    const totalPlayers = playerIds.size;
    const gpuCount = this.p2p.getComputePeers().length;
    const siteText =
      totalPlayers < totalSites
        ? `${totalPlayers}P · ${totalSites} Sites`
        : `${totalSites} ${totalSites === 1 ? 'Site' : 'Sites'}`;
    badge.textContent = `${siteText}${gpuCount > 0 ? ' + GPU' : ''}`;
    badge.className = peers.length > 0 ? 'pill pill-ok' : 'pill pill-warn';
  }

  private setTagBadge(text: string, cls: string): void {
    const b = el<HTMLSpanElement>('badge-tags');
    b.textContent = text;
    b.className = `pill ${cls}`;
  }

  private async upgradeModelFromRetainedScan(kind: 'unit' | 'terrain', targetId: string): Promise<void> {
    const archiveId =
      kind === 'unit'
        ? this.localState.assets.find((a) => a.id === targetId)?.scanArchiveId
        : this.localState.terrain.find((t) => t.id === targetId)?.scanArchiveId;
    if (!archiveId) {
      this.toast('No retained raw scan archive is linked to this model.');
      return;
    }
    await this.upgradeScanArchiveById(archiveId, { kind, id: targetId });
  }

  private async loadRetainedArchiveWithFallback(archiveId: string): Promise<RetainedScanArchive | null> {
    try {
      const fromDb = await loadScanArchive(archiveId);
      if (fromDb) return fromDb;
    } catch {
      // Fall back to in-memory copy when IndexedDB read fails or is blocked.
    }
    return this.retainedArchiveFallback.get(archiveId) ?? null;
  }

  private async getMergedScanArchiveSummaries(): Promise<RetainedScanArchiveSummary[]> {
    let dbSummaries: RetainedScanArchiveSummary[] = [];
    try {
      dbSummaries = await listScanArchiveSummaries();
    } catch {
      dbSummaries = [];
    }
    const seen = new Set(dbSummaries.map((s) => s.archiveId));
    const merged = [...dbSummaries];
    for (const arch of this.retainedArchiveFallback.values()) {
      if (seen.has(arch.archiveId)) continue;
      merged.push(summarizeScanArchive(arch));
    }
    merged.sort((a, b) => b.capturedAtMs - a.capturedAtMs);
    return merged;
  }

  private async upgradeScanArchiveById(
    archiveId: string,
    explicitTarget?: { kind: 'unit' | 'terrain'; id: string },
  ): Promise<void> {
    const archive = await this.loadRetainedArchiveWithFallback(archiveId);
    if (!archive || archive.views.length < 3) {
      this.toast('Retained raw scan archive not found or has fewer than 3 views.');
      return;
    }

    let upgradeTarget = explicitTarget;
    if (!upgradeTarget) {
      const unitMatch = this.localState.assets.find((a) => a.scanArchiveId === archiveId);
      if (unitMatch) upgradeTarget = { kind: 'unit', id: unitMatch.id };
      else {
        const terrMatch = this.localState.terrain.find((t) => t.scanArchiveId === archiveId);
        if (terrMatch) upgradeTarget = { kind: 'terrain', id: terrMatch.id };
      }
    }

    const jobId = `upgrade-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    this.scanJobKindById.set(jobId, archive.kind);
    this.scanJobArchiveIdById.set(jobId, archiveId);
    if (upgradeTarget) {
      this.scanJobUpgradeTargetById.set(jobId, upgradeTarget);
    }

    const targetPref = el<HTMLSelectElement>('select-compute-target').value;
    const computePeers = this.p2p.getComputePeers();
    const peer = targetPref === 'auto' && computePeers.length > 0 ? computePeers[0] : null;

    this.preparingScanJobs.set(jobId, {
      jobId,
      name: archive.name,
      kind: archive.kind,
      state: 'building',
      viewCount: archive.views.length,
      baseId: archive.baseId,
      baseRotationDeg: archive.baseRotationDeg,
      queuedAtMs: Date.now(),
      startedAtMs: Date.now(),
      usingMainThreadFallback: false,
      stage: peer
        ? `Re-uploading ${archive.views.length} raw views to ${peer.siteName} GPU...`
        : `Decoding ${archive.views.length} retained views...`,
    });
    this.updateBuildQueueBadge();
    this.renderModelLibrary();

    const views: OrbitScanView[] = [];
    for (let i = 0; i < archive.views.length; i++) {
      const rv = archive.views[i];
      const rgba = await decodeJpegDataUrlToRgba(rv.jpegDataUrl, rv.width, rv.height);
      views.push({
        azimuthDeg: rv.azimuthDeg,
        elevationDeg: rv.elevationDeg,
        width: rv.width,
        height: rv.height,
        rgba,
        intrinsics: rv.intrinsics,
        pose: rv.pose,
        detectedTags: rv.detectedTags as DetectedAprilTag[] | undefined,
      });
    }

    // Record raw views into Debug Session when rebuilding with Debug enabled so the user can
    // inspect failures without having to re-capture the physical miniature orbit.
    if (this.debugRecorder.enabled) {
      this.debugRecorder.recordScanQueued({
        jobId,
        kind: archive.kind,
        name: archive.name,
        baseId: archive.baseId,
        baseRotationDeg: archive.baseRotationDeg,
        usingCoaster: archive.usingCoaster,
        volume: archive.volume,
        tagSpecs: archive.tagSpecs,
        views,
      });
      this.syncDebugUi();
    }

    if (peer) {
      void this.offloadOrbitScanToPeer({
        jobId,
        kind: archive.kind,
        name: archive.name,
        baseId: archive.baseId,
        baseRotationDeg: archive.baseRotationDeg,
        usingCoaster: archive.usingCoaster,
        volume: archive.volume,
        tagSpecs: archive.tagSpecs,
        views,
        payloadViews: archive.views,
        peer,
      });
      this.toast(`Upgrading "${archive.name}" on ${peer.siteName} GPU...`);
      return;
    }

    await this.enqueueLocalOrbitScanWithOptionalNeural({
      jobId,
      kind: archive.kind,
      name: archive.name,
      baseId: archive.baseId,
      baseRotationDeg: archive.baseRotationDeg,
      usingCoaster: archive.usingCoaster,
      volume: archive.volume,
      tagSpecs: archive.tagSpecs,
      views,
    });
    this.toast(`Queued "${archive.name}" upgrade -> 2DGS Splat!`);
  }

  private async upgradeAllRetainedScans(): Promise<void> {
    const summaries = await this.getMergedScanArchiveSummaries();
    if (summaries.length === 0) {
      this.toast('No retained raw scan archives stored.');
      return;
    }
    let started = 0;
    for (const s of summaries) {
      await this.upgradeScanArchiveById(s.archiveId);
      started++;
    }
    this.toast(`Queued ${started} retained scan${started === 1 ? '' : 's'} to rebuild with the latest 2DGS scanner!`);
  }

  private async pruneOrphanedStoredBlobs(): Promise<void> {
    const allHashes = await listGlbHashes();
    let removed = 0;
    for (const hash of allHashes) {
      if (!this.isGlbHashReferenced(hash)) {
        await deleteGlbBlob(hash);
        this.knownGlbHashes.delete(hash);
        this.knownGlbKinds.delete(hash);
        this.renderer.unregisterGlbBlob(hash);
        removed++;
      }
    }
    await this.renderStorageBrowser();
    this.toast(removed > 0 ? `Pruned ${removed} orphaned .GLB blob${removed === 1 ? '' : 's'}.` : 'No orphaned .GLB blobs found.');
  }

  private async clearAllDinov2Caches(): Promise<void> {
    let cleared = 0;
    for (const a of this.localState.assets) {
      if (a.templates && a.templates.length > 0) {
        a.templates = undefined;
        a.updatedAt = Date.now();
        cleared++;
      }
    }
    if (cleared > 0) {
      this.hasLocalBoardEdits = true;
      await this.commitLocalState();
      this.syncUiFromState();
    }
    await this.renderStorageBrowser();
    this.toast(cleared > 0 ? `Cleared DINOv2 template caches on ${cleared} unit${cleared === 1 ? '' : 's'}.` : 'No DINOv2 caches stored.');
  }

  private async deleteAllRetainedScanArchives(): Promise<void> {
    await clearAllScanArchives();
    this.retainedArchiveFallback.clear();
    this.knownScanArchiveIds.clear();
    for (const a of this.localState.assets) {
      if (a.scanArchiveId) a.scanArchiveId = undefined;
    }
    for (const t of this.localState.terrain) {
      if (t.scanArchiveId) t.scanArchiveId = undefined;
    }
    await this.commitLocalState();
    this.renderModelLibrary();
    await this.renderStorageBrowser();
    this.toast('Deleted all retained raw scan archives (finished 3D models kept).');
  }

  private async renderStorageBrowser(): Promise<void> {
    const summaryEl = document.getElementById('storage-summary');
    const listEl = document.getElementById('storage-browser-list') as HTMLUListElement | null;
    if (!summaryEl || !listEl) return;

    const filter = (document.getElementById('select-storage-filter') as HTMLSelectElement | null)?.value ?? 'all';
    const [siteEntries, blobSummaries, archiveSummaries, prefEntries] = await Promise.all([
      listSiteStateEntries(),
      listGlbBlobSummaries(),
      this.getMergedScanArchiveSummaries(),
      Promise.resolve(listLocalPrefEntries()),
    ]);

    this.knownScanArchiveIds.clear();
    for (const s of archiveSummaries) {
      this.knownScanArchiveIds.add(s.archiveId);
    }

    const totalRoomsBytes = siteEntries.reduce((acc, s) => acc + s.byteLength, 0);
    const totalGlbBytes = blobSummaries.reduce((acc, b) => acc + b.byteLength, 0);
    const totalArchiveBytes = archiveSummaries.reduce((acc, a) => acc + a.byteSize, 0);
    const totalPrefBytes = prefEntries.reduce((acc, p) => acc + p.byteLength, 0);
    const templateBytes = estimateJsonBytes(this.localState.assets.map((a) => a.templates ?? []));
    const totalBytes = totalRoomsBytes + totalGlbBytes + totalArchiveBytes + totalPrefBytes;

    summaryEl.textContent =
      `Total: ${formatStorageBytes(totalBytes)} · ` +
      `Raw Scans (${archiveSummaries.length}): ${formatStorageBytes(totalArchiveBytes)} · ` +
      `.GLBs (${blobSummaries.length}): ${formatStorageBytes(totalGlbBytes)} · ` +
      `Rooms (${siteEntries.length}): ${formatStorageBytes(totalRoomsBytes)} · ` +
      `DINOv2 Cache: ${formatStorageBytes(templateBytes)}`;

    listEl.innerHTML = '';

    const blobUsersByHash = new Map<string, string[]>();
    const archiveUsersById = new Map<string, string[]>();
    for (const s of siteEntries) {
      for (const a of s.state.assets) {
        if (a.glbHash) {
          const arr = blobUsersByHash.get(a.glbHash) ?? [];
          arr.push(`${a.name} (${s.roomCode})`);
          blobUsersByHash.set(a.glbHash, arr);
        }
        if (a.scanArchiveId) {
          const arr = archiveUsersById.get(a.scanArchiveId) ?? [];
          arr.push(`${a.name} (${s.roomCode})`);
          archiveUsersById.set(a.scanArchiveId, arr);
        }
      }
      for (const t of s.state.terrain) {
        if (t.glbHash) {
          const arr = blobUsersByHash.get(t.glbHash) ?? [];
          arr.push(`${t.name} [terrain] (${s.roomCode})`);
          blobUsersByHash.set(t.glbHash, arr);
        }
        if (t.scanArchiveId) {
          const arr = archiveUsersById.get(t.scanArchiveId) ?? [];
          arr.push(`${t.name} [terrain] (${s.roomCode})`);
          archiveUsersById.set(t.scanArchiveId, arr);
        }
      }
    }

    if (filter === 'all' || filter === 'archives') {
      for (const arch of archiveSummaries) {
        const li = document.createElement('li');
        li.className = 'model-item';
        const usedBy = archiveUsersById.get(arch.archiveId);
        const capturedStr = formatShortTimestamp(arch.capturedAtMs);
        const builtStr = arch.lastBuiltAtMs ? ` · Built ${formatShortTimestamp(arch.lastBuiltAtMs)}` : '';
        const splatStr =
          typeof arch.lastBuiltSplatCount === 'number' && arch.lastBuiltSplatCount > 0
            ? ` (${arch.lastBuiltSplatCount.toLocaleString()} splats)`
            : '';

        const head = document.createElement('div');
        head.className = 'model-item-head';
        head.innerHTML = `<strong>${escapeHtml(arch.name)}</strong><span class="pill pill-accent">Raw Scan · ${formatStorageBytes(arch.byteSize)}</span>`;

        const meta = document.createElement('div');
        meta.className = 'model-item-meta';
        meta.textContent =
          `${arch.kind.toUpperCase()} · ${arch.viewCount} views (${arch.resolutionLabel}) · Captured ${capturedStr}${builtStr}${splatStr} · ` +
          (usedBy ? `Linked: ${usedBy.join(', ')}` : 'Unlinked (can still restore/upgrade)');

        const actions = document.createElement('div');
        actions.className = 'model-item-actions';

        const upgBtn = document.createElement('button');
        upgBtn.className = 'btn btn-ok';
        upgBtn.textContent = usedBy ? 'Upgrade -> Splat' : 'Build -> Splat';
        upgBtn.addEventListener('click', () => void this.upgradeScanArchiveById(arch.archiveId));

        const expBtn = document.createElement('button');
        expBtn.className = 'btn btn-secondary';
        expBtn.textContent = 'Export JSON';
        expBtn.addEventListener('click', () => {
          void (async () => {
            const full = await this.loadRetainedArchiveWithFallback(arch.archiveId);
            if (!full) return;
            const blob = new Blob([JSON.stringify(full)], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `${arch.name.toLowerCase().replace(/[^a-z0-9-_]+/g, '-')}-raw-scan.json`;
            a.click();
            setTimeout(() => URL.revokeObjectURL(url), 5000);
          })();
        });

        const delBtn = document.createElement('button');
        delBtn.className = 'btn btn-danger';
        delBtn.textContent = 'Delete';
        delBtn.addEventListener('click', () => {
          void (async () => {
            await deleteScanArchive(arch.archiveId);
            this.retainedArchiveFallback.delete(arch.archiveId);
            this.knownScanArchiveIds.delete(arch.archiveId);
            for (const a of this.localState.assets) {
              if (a.scanArchiveId === arch.archiveId) a.scanArchiveId = undefined;
            }
            for (const t of this.localState.terrain) {
              if (t.scanArchiveId === arch.archiveId) t.scanArchiveId = undefined;
            }
            await this.commitLocalState();
            this.renderModelLibrary();
            await this.renderStorageBrowser();
            this.toast(`Deleted raw scan archive "${arch.name}".`);
          })();
        });

        actions.append(upgBtn, expBtn, delBtn);
        li.append(head, meta, actions);
        listEl.appendChild(li);
      }
    }

    if (filter === 'all' || filter === 'blobs') {
      for (const blob of blobSummaries) {
        this.knownGlbKinds.set(blob.hash, blob.kind);
        const li = document.createElement('li');
        li.className = 'model-item';
        const usedBy = blobUsersByHash.get(blob.hash);
        const kindLabel = blob.kind === 'gaussian-splat' ? '2DGS Splat' : blob.kind === 'mesh' ? 'Triangle Mesh' : 'GLB';

        const head = document.createElement('div');
        head.className = 'model-item-head';
        head.innerHTML = `<strong>.GLB ${escapeHtml(blob.hash.slice(0, 12))}</strong><span class="pill ${blob.kind === 'gaussian-splat' ? 'pill-ok' : 'pill-muted'}">${kindLabel} · ${formatStorageBytes(blob.byteLength)}</span>`;

        const meta = document.createElement('div');
        meta.className = 'model-item-meta';
        meta.textContent = usedBy ? `Used by: ${usedBy.join(', ')}` : 'Orphaned .GLB (not referenced by any saved room)';

        const actions = document.createElement('div');
        actions.className = 'model-item-actions';

        const dlBtn = document.createElement('button');
        dlBtn.className = 'btn btn-secondary';
        dlBtn.textContent = 'Download .GLB';
        dlBtn.addEventListener('click', () => void this.downloadGlbByHash(blob.hash, usedBy?.[0] ?? blob.hash));

        const delBtn = document.createElement('button');
        delBtn.className = 'btn btn-danger';
        delBtn.textContent = 'Delete';
        delBtn.addEventListener('click', () => {
          void (async () => {
            await deleteGlbBlob(blob.hash);
            this.knownGlbHashes.delete(blob.hash);
            this.knownGlbKinds.delete(blob.hash);
            this.renderer.unregisterGlbBlob(blob.hash);
            await this.renderStorageBrowser();
            this.toast(`Deleted .GLB blob ${blob.hash.slice(0, 10)}.`);
          })();
        });

        actions.append(dlBtn, delBtn);
        li.append(head, meta, actions);
        listEl.appendChild(li);
      }
    }

    if (filter === 'all' || filter === 'rooms') {
      const currentRoom = el<HTMLInputElement>('input-room-code').value.trim() || 'sector-40k';
      for (const room of siteEntries) {
        const li = document.createElement('li');
        li.className = 'model-item';
        const isCurrent = room.roomCode === currentRoom;
        const tmplBytes = estimateJsonBytes(room.state.assets.map((a) => a.templates ?? []));

        const head = document.createElement('div');
        head.className = 'model-item-head';
        head.innerHTML = `<strong>Room: ${escapeHtml(room.roomCode)}${isCurrent ? ' (Active)' : ''}</strong><span class="pill pill-muted">${formatStorageBytes(room.byteLength)}</span>`;

        const meta = document.createElement('div');
        meta.className = 'model-item-meta';
        meta.textContent =
          `${room.state.assets.length} models · ${room.state.units.length} placed · ` +
          `${room.state.terrain.length} terrain · DINOv2 cache ${formatStorageBytes(tmplBytes)}`;

        const actions = document.createElement('div');
        actions.className = 'model-item-actions';

        const expBtn = document.createElement('button');
        expBtn.className = 'btn btn-secondary';
        expBtn.textContent = 'Export Room';
        expBtn.addEventListener('click', () => {
          const blob = new Blob([JSON.stringify(room.state, null, 2)], { type: 'application/json' });
          const url = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = url;
          a.download = `ar-of-war-room-${room.roomCode}.json`;
          a.click();
          setTimeout(() => URL.revokeObjectURL(url), 5000);
        });
        actions.appendChild(expBtn);

        if (!isCurrent) {
          const delBtn = document.createElement('button');
          delBtn.className = 'btn btn-danger';
          delBtn.textContent = 'Delete Room';
          delBtn.addEventListener('click', () => {
            void (async () => {
              await deleteKvEntry(room.key);
              await this.renderStorageBrowser();
              this.toast(`Deleted saved room "${room.roomCode}".`);
            })();
          });
          actions.appendChild(delBtn);
        }

        li.append(head, meta, actions);
        listEl.appendChild(li);
      }
    }

    if (filter === 'all' || filter === 'prefs') {
      for (const pref of prefEntries) {
        const li = document.createElement('li');
        li.className = 'model-item';
        const head = document.createElement('div');
        head.className = 'model-item-head';
        head.innerHTML = `<strong>${escapeHtml(pref.key)}</strong><span class="pill pill-muted">${formatStorageBytes(pref.byteLength)}</span>`;
        const meta = document.createElement('div');
        meta.className = 'model-item-meta';
        meta.textContent = pref.preview || '(empty)';
        const actions = document.createElement('div');
        actions.className = 'model-item-actions';
        const delBtn = document.createElement('button');
        delBtn.className = 'btn btn-danger';
        delBtn.textContent = 'Clear';
        delBtn.addEventListener('click', () => {
          deleteLocalPrefKey(pref.key);
          void this.renderStorageBrowser();
          this.toast(`Cleared "${pref.key}".`);
        });
        actions.appendChild(delBtn);
        li.append(head, meta, actions);
        listEl.appendChild(li);
      }
    }

    if (listEl.children.length === 0) {
      listEl.innerHTML = '<li class="model-item"><span class="model-item-meta">No stored items in this category yet.</span></li>';
    }
  }

  private toast(msg: string, durationMs = 3600): void {
    this.statusBanner.textContent = msg;
    this.statusBanner.classList.remove('hidden');
    if (this.toastTimer) {
      window.clearTimeout(this.toastTimer);
      this.toastTimer = 0;
    }
    if (durationMs > 0) {
      this.toastTimer = window.setTimeout(() => {
        this.statusBanner.classList.add('hidden');
        this.toastTimer = 0;
      }, durationMs);
    }
  }

  private hideToast(): void {
    if (this.toastTimer) {
      window.clearTimeout(this.toastTimer);
      this.toastTimer = 0;
    }
    this.statusBanner.classList.add('hidden');
  }

  private toggleDebugMode(): void {
    const next = !this.debugRecorder.enabled;
    this.debugRecorder.setEnabled(next);
    this.syncDebugUi();
    if (next) {
      this.toast('Debug Mode ON — run your scan, then tap "Export Log" to download the diagnostic file.');
    } else {
      this.toast(
        this.debugRecorder.hasData
          ? 'Debug Mode OFF — tap "Export Log" anytime to download recorded data.'
          : 'Debug Mode OFF.',
      );
    }
  }

  private syncDebugUi(): void {
    const on = this.debugRecorder.enabled;
    const hasData = this.debugRecorder.hasData;
    const scans = this.debugRecorder.scanCount;
    const locs = this.debugRecorder.localizationCount;
    const totalCaptured = scans + locs;
    const events = this.debugRecorder.eventCount;

    const topBtn = el<HTMLButtonElement>('btn-toggle-debug');
    topBtn.textContent = on ? '● Debug' : 'Debug';
    topBtn.classList.toggle('chip-debug-on', on);

    const topExport = el<HTMLButtonElement>('btn-export-debug');
    topExport.classList.toggle('hidden', !on && !hasData);
    topExport.textContent = totalCaptured > 0 ? `Export (${totalCaptured})` : 'Export Log';

    const drawerToggle = el<HTMLButtonElement>('btn-drawer-debug');
    drawerToggle.textContent = on ? 'Disable Debug Mode' : 'Enable Debug Mode';
    drawerToggle.className = on ? 'btn btn-danger' : 'btn btn-secondary';

    const drawerExport = el<HTMLButtonElement>('btn-drawer-export-debug');
    drawerExport.disabled = !hasData;

    const drawerClear = el<HTMLButtonElement>('btn-drawer-clear-debug');
    drawerClear.classList.toggle('hidden', !hasData);

    const countsLabel = `${scans} scan${scans === 1 ? '' : 's'} · ${locs} sync${locs === 1 ? '' : 's'} · ${events} event${events === 1 ? '' : 's'}`;
    const summary = el<HTMLParagraphElement>('debug-summary');
    if (on) {
      summary.textContent = `Recording ON · ${countsLabel}. Run a scan or Locate/Sync then tap Download Debug Log for offline diagnosis.`;
    } else if (hasData) {
      summary.textContent = `Recording paused · ${countsLabel} ready to download.`;
    } else {
      summary.textContent =
        'Debug Mode OFF. Enable before scanning or Locate/Sync to capture camera views, AprilTag corners, foreground masks, poses, localization traces, and .GLB models for offline diagnosis.';
    }
  }

  private downloadDebugBundle(): void {
    if (!this.debugRecorder.hasData) {
      this.toast('Nothing recorded yet — turn on Debug, run a scan, then tap Export Log.');
      return;
    }
    const vp = el<HTMLDivElement>('viewport');
    const meta: DebugRuntimeMeta = {
      appBuild: APP_BUILD_ID,
      userAgent: navigator.userAgent,
      viewportW: vp.clientWidth || window.innerWidth,
      viewportH: vp.clientHeight || window.innerHeight,
      devicePixelRatio: window.devicePixelRatio || 1,
      viewMode: this.viewMode,
      boardPresetId: this.localState.boardPresetId,
      verticalFovDeg: this.verticalFovDeg,
      webGpuSupported: this.renderer.isWebGpuSupported,
      cameraVideoW: this.videoEl.videoWidth || 0,
      cameraVideoH: this.videoEl.videoHeight || 0,
      assetCount: this.localState.assets.length,
      terrainCount: this.localState.terrain.length,
      unitCount: this.localState.units.length,
    };

    const exported = this.debugRecorder.exportJson(meta);
    const blob = new Blob([exported.json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = exported.filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 10000);

    const sizeLabel =
      exported.byteLength >= 1024 * 1024
        ? `${(exported.byteLength / (1024 * 1024)).toFixed(2)} MB`
        : `${Math.max(1, Math.round(exported.byteLength / 1024))} KB`;
    this.toast(
      `Downloaded ${exported.filename} (${sizeLabel} · ${exported.scanCount} scan${exported.scanCount === 1 ? '' : 's'}, ${exported.localizationCount} sync${exported.localizationCount === 1 ? '' : 's'}, ${exported.viewCount} views, ${exported.eventCount} events).`,
    );
  }

  private log(msg: string): void {
    const ts = new Date().toLocaleTimeString([], { hour12: false });
    this.activityLog.textContent = `[${ts}] ${msg}\n${this.activityLog.textContent}`.slice(0, 6000);
    this.debugRecorder.recordEvent('log', msg);
  }
}

new ArOfWarApp();
