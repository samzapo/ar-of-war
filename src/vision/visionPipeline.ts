import { getBoardPreset, getBoardTrackingTags, getTagBoardCorners } from '../board/boardConfig';
import { BoardCameraPose, BoardPreset, BoardPresetId, BoardTagSpec } from '../types/game';
import { detectAprilTags36h11, DetectedAprilTag } from './apriltagDetector';
import {
  calibrateFovFromMultiTagFrame,
  calibrateIntrinsicsAndDistortionFromMultiTagFrames,
  Correspondence2D3D,
  DistortedCameraIntrinsics,
  estimateCameraIntrinsics,
  MultiTagCalibrationFrame,
  solveBoardPoseFromTags,
} from './pnpSolver';
import { assessPoseLocalizationQuality, LocalizationQualityResult } from './poseQuality';
import { SlamFeatureViz, SlamTrackingMode, VisualFeatureSlam } from './visualSlam';

export type VisionCoasterVariant = 'mini' | 'terrain' | 'full-sheet';

const STANDARD_COASTER_IDS = new Set([30, 31, 32, 33]);
const FULL_SHEET_COASTER_IDS = new Set([36, 37, 38, 39]);

export interface VisionCoasterTagSets {
  standard: BoardTagSpec[];
  fullSheet: BoardTagSpec[];
}

export interface VisionFrameInput {
  frameSeq: number;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  nowMs: number;
  boardPresetId: BoardPresetId;
  verticalFovDeg: number;
  lensK1: number;
  lensK2: number;
  filterPriorPose: BoardCameraPose | null;
  scanning: boolean;
  scanKind: 'mini' | 'terrain';
  usingCoaster: boolean;
  coasterVariant: VisionCoasterVariant;
  coasterTagSets?: VisionCoasterTagSets;
}

export interface VisionCalibratedLensUpdate {
  fovDeg: number;
  k1?: number;
  k2?: number;
}

export interface VisionFrameOutput {
  frameSeq: number;
  width: number;
  height: number;
  nowMs: number;
  didAutoReset: boolean;
  motionDelta: number;
  tags: DetectedAprilTag[];
  anchorTagId: number;
  usingCoaster: boolean;
  coasterVariant: VisionCoasterVariant;
  coasterSwitched: boolean;
  calibratedLens: VisionCalibratedLensUpdate | null;
  detK: DistortedCameraIntrinsics;
  tagPose: BoardCameraPose | null;
  slamMode: SlamTrackingMode;
  slamPose: BoardCameraPose | null;
  slamInlierCount: number;
  trackedFeatures: SlamFeatureViz[];
  bundleAdjusted: boolean;
  keyframeCount: number;
  instantPose: BoardCameraPose | null;
  locQuality: LocalizationQualityResult;
  elapsedMs: number;
}

/**
 * Pure-TypeScript stateful AR vision pipeline designed to run inside a dedicated Web Worker
 * (with zero Three.js or DOM dependencies), keeping AprilTag detection, radial distortion
 * calibration, PnP solving, and 4-level KLT Visual Feature SLAM completely off the UI/render thread.
 */
export class VisionFrameProcessor {
  private readonly visualSlam = new VisualFeatureSlam();
  private readonly calibrationRing: MultiTagCalibrationFrame[] = [];
  private activePresetId: BoardPresetId | null = null;
  private prevProcessLuma: Uint8Array | null = null;
  private prevProcessAtMs = 0;
  private lastVisionProcessMs = 0;
  private lastAutoFovCalMs = 0;

  setBoardPreset(preset: BoardPreset): void {
    this.activePresetId = preset.id;
    this.visualSlam.setBoardPreset(preset);
    this.calibrationRing.length = 0;
  }

  setBoardPresetById(presetId: BoardPresetId): void {
    if (this.activePresetId === presetId) return;
    this.setBoardPreset(getBoardPreset(presetId));
  }

  reset(): void {
    this.visualSlam.reset();
    this.prevProcessLuma = null;
    this.prevProcessAtMs = 0;
    this.lastVisionProcessMs = 0;
  }

  processFrame(input: VisionFrameInput): VisionFrameOutput {
    const tStart = performance.now();
    const {
      frameSeq,
      rgba,
      width: targetW,
      height: targetH,
      nowMs,
      boardPresetId,
      filterPriorPose,
      scanning,
      scanKind,
      coasterTagSets,
    } = input;

    let verticalFovDeg = input.verticalFovDeg;
    let lensK1 = input.lensK1;
    let lensK2 = input.lensK2;

    const preset = getBoardPreset(boardPresetId);
    if (this.activePresetId !== preset.id) {
      this.setBoardPreset(preset);
    }

    let didAutoReset = false;
    if (this.lastVisionProcessMs > 0 && nowMs - this.lastVisionProcessMs > 450) {
      // Vision paused (e.g. while displaying a Locked frame or remote view); reset KLT state before resuming.
      this.visualSlam.reset();
      this.prevProcessLuma = null;
      this.prevProcessAtMs = 0;
      didAutoReset = true;
    }
    this.lastVisionProcessMs = nowMs;

    // Measure frame-to-frame luma change normalized by elapsed frame interval.
    const sampleStride = 16;
    const sampleLen = Math.floor((targetW * targetH) / sampleStride);
    const curLuma = new Uint8Array(sampleLen);
    for (let i = 0; i < sampleLen; i++) {
      const p = i * sampleStride * 4;
      curLuma[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
    }
    let motionDelta = 0;
    if (this.prevProcessLuma && this.prevProcessLuma.length === sampleLen && this.prevProcessAtMs > 0) {
      let diff = 0;
      for (let i = 0; i < sampleLen; i++) diff += Math.abs(curLuma[i] - this.prevProcessLuma[i]);
      const rawDelta = diff / sampleLen;
      const dtMs = Math.max(30, nowMs - this.prevProcessAtMs);
      motionDelta = rawDelta * Math.min(1.0, Math.sqrt(110 / dtMs));
    }
    this.prevProcessLuma = curLuma;
    this.prevProcessAtMs = nowMs;

    const tags = detectAprilTags36h11(rgba, targetW, targetH);

    // If scanning on a 360-degree Scan Coaster (#30..#33 standard or #36..#39 full-sheet),
    // automatically switch anchor tags to the detected coaster.
    let activeTagSpecs = getBoardTrackingTags(preset);
    let usingCoaster = input.usingCoaster;
    let coasterVariant: VisionCoasterVariant = input.coasterVariant;
    let coasterSwitched = false;

    if (scanning && coasterTagSets) {
      const seesFullSheet = tags.some((d) => FULL_SHEET_COASTER_IDS.has(d.id));
      const seesStandardCoaster = !seesFullSheet && tags.some((d) => STANDARD_COASTER_IDS.has(d.id));
      if (seesFullSheet || seesStandardCoaster) {
        const detectedVariant: VisionCoasterVariant = seesFullSheet ? 'full-sheet' : scanKind;
        activeTagSpecs = seesFullSheet ? coasterTagSets.fullSheet : coasterTagSets.standard;
        if (!usingCoaster || coasterVariant !== detectedVariant) {
          usingCoaster = true;
          coasterVariant = detectedVariant;
          coasterSwitched = true;
          this.visualSlam.reset();
        }
      } else if (usingCoaster) {
        activeTagSpecs = coasterVariant === 'full-sheet' ? coasterTagSets.fullSheet : coasterTagSets.standard;
      }
    }

    // Opportunistically auto-calibrate FOV + Brown-Conrady radial distortion (k1, k2) from multi-tag views.
    let calibratedLens: VisionCalibratedLensUpdate | null = null;
    if (tags.length >= 2 && motionDelta <= 6.0 && nowMs - this.lastAutoFovCalMs >= 1400) {
      const priorCalPose = this.visualSlam.getLatestPose() ?? filterPriorPose;
      this.calibrationRing.push({
        detections: tags.map((d) => ({
          ...d,
          corners: [
            { ...d.corners[0] },
            { ...d.corners[1] },
            { ...d.corners[2] },
            { ...d.corners[3] },
          ],
          center: { ...d.center },
        })),
        boardTags: activeTagSpecs,
        priorPose: priorCalPose,
      });
      if (this.calibrationRing.length > 4) this.calibrationRing.shift();

      const multiCal =
        this.calibrationRing.length >= 2
          ? calibrateIntrinsicsAndDistortionFromMultiTagFrames(
              this.calibrationRing,
              activeTagSpecs,
              targetW,
              targetH,
              // Planar AprilTag rings over 2-4 frames constrain FOV + quadratic k1 cleanly,
              // whereas quartic k2 is ill-conditioned and can run away to non-monotonic foldback.
              { initialFovDeg: verticalFovDeg, optimizeK2: false },
            )
          : null;
      if (multiCal) {
        this.lastAutoFovCalMs = nowMs;
        verticalFovDeg = 0.65 * verticalFovDeg + 0.35 * multiCal.fovDeg;
        lensK1 = 0.65 * lensK1 + 0.35 * multiCal.k1;
        lensK2 = 0.65 * lensK2 + 0.35 * multiCal.k2;
        calibratedLens = { fovDeg: verticalFovDeg, k1: lensK1, k2: lensK2 };
      } else {
        const fovCal = calibrateFovFromMultiTagFrame(tags, activeTagSpecs, targetW, targetH);
        if (fovCal) {
          this.lastAutoFovCalMs = nowMs;
          verticalFovDeg = 0.65 * verticalFovDeg + 0.35 * fovCal.fovDeg;
          calibratedLens = { fovDeg: verticalFovDeg };
        }
      }
    }

    const clampedFov = Math.max(35, Math.min(95, Math.round(verticalFovDeg)));
    const clampedK1 = Math.max(-0.25, Math.min(0.25, lensK1));
    const clampedK2 = Math.max(-0.1, Math.min(0.1, lensK2));

    const detK: DistortedCameraIntrinsics = {
      ...estimateCameraIntrinsics(targetW, targetH, clampedFov),
      k1: clampedK1,
      k2: clampedK2,
    };

    const priorPose = this.visualSlam.getLatestPose() ?? filterPriorPose;
    const tagPose = solveBoardPoseFromTags(tags, activeTagSpecs, detK, nowMs, priorPose);

    const tagCorrs: Correspondence2D3D[] = [];
    if (tagPose) {
      const tagMap = new Map(activeTagSpecs.map((t) => [t.id, t]));
      for (const det of tags) {
        const spec = tagMap.get(det.id);
        if (!spec) continue;
        const worldCorners = getTagBoardCorners(spec);
        for (let i = 0; i < 4; i++) {
          tagCorrs.push({
            X: worldCorners[i][0],
            Y: worldCorners[i][1],
            Z: worldCorners[i][2],
            u: det.corners[i].x,
            v: det.corners[i].y,
          });
        }
      }
    }

    const slam = this.visualSlam.processFrame(
      rgba,
      targetW,
      targetH,
      detK,
      tagPose,
      tagCorrs,
      nowMs,
    );
    const instantPose = slam.pose ?? tagPose;
    const locQuality = assessPoseLocalizationQuality(
      instantPose,
      slam.mode,
      slam.inlierCount,
      motionDelta,
    );

    return {
      frameSeq,
      width: targetW,
      height: targetH,
      nowMs,
      didAutoReset,
      motionDelta,
      tags,
      anchorTagId: activeTagSpecs[0]?.id ?? 0,
      usingCoaster,
      coasterVariant,
      coasterSwitched,
      calibratedLens,
      detK,
      tagPose,
      slamMode: slam.mode,
      slamPose: slam.pose,
      slamInlierCount: slam.inlierCount,
      trackedFeatures: slam.trackedFeatures,
      bundleAdjusted: Boolean(slam.bundleAdjusted),
      keyframeCount: slam.keyframeCount ?? 0,
      instantPose,
      locQuality,
      elapsedMs: Math.round((performance.now() - tStart) * 10) / 10,
    };
  }
}
