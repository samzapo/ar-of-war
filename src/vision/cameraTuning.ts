import { CameraIntrinsics } from '../types/game';

export interface NumericRangeCap {
  min?: number;
  max?: number;
  step?: number;
}

export interface ExtendedMediaTrackCapabilities extends MediaTrackCapabilities {
  focusMode?: string[];
  focusDistance?: NumericRangeCap;
  exposureMode?: string[];
  exposureCompensation?: NumericRangeCap;
  brightness?: NumericRangeCap;
  contrast?: NumericRangeCap;
  whiteBalanceMode?: string[];
}

export interface ExtendedMediaTrackSettings extends MediaTrackSettings {
  focusMode?: string;
  focusDistance?: number;
  exposureMode?: string;
  exposureCompensation?: number;
  brightness?: number;
  contrast?: number;
  whiteBalanceMode?: string;
}

export interface ExtendedConstraintSet extends MediaTrackConstraintSet {
  focusMode?: string;
  exposureMode?: string;
  exposureCompensation?: number;
  brightness?: number;
  contrast?: number;
  whiteBalanceMode?: string;
}

export interface CameraOpticsSummary {
  width: number;
  height: number;
  frameRate: number;
  supportsContinuousFocus: boolean;
  supportsSingleShotFocus: boolean;
  supportsExposureComp: boolean;
  supportsBrightness: boolean;
  supportsContinuousWb: boolean;
  focusMode: string | null;
}

function quantizeToRange(val: number, cap: NumericRangeCap): number {
  const min = typeof cap.min === 'number' ? cap.min : val;
  const max = typeof cap.max === 'number' ? cap.max : val;
  const step = typeof cap.step === 'number' && cap.step > 0 ? cap.step : 0;
  const clamped = Math.max(min, Math.min(max, val));
  if (step <= 0) return clamped;
  const snapped = min + Math.round((clamped - min) / step) * step;
  return Math.max(min, Math.min(max, Number(snapped.toFixed(4))));
}

/**
 * Inspects a live video MediaStreamTrack to report actual negotiated resolution, FPS, focus,
 * exposure, and white-balance capabilities.
 */
export function inspectCameraOptics(track: MediaStreamTrack | null | undefined): CameraOpticsSummary | null {
  if (!track) return null;
  const caps = (track.getCapabilities?.() ?? {}) as ExtendedMediaTrackCapabilities;
  const settings = (track.getSettings?.() ?? {}) as ExtendedMediaTrackSettings;
  const focusModes = Array.isArray(caps.focusMode) ? caps.focusMode : [];
  const wbModes = Array.isArray(caps.whiteBalanceMode) ? caps.whiteBalanceMode : [];
  return {
    width: settings.width ?? 0,
    height: settings.height ?? 0,
    frameRate: Math.round(settings.frameRate ?? 0),
    supportsContinuousFocus: focusModes.includes('continuous'),
    supportsSingleShotFocus: focusModes.includes('single-shot'),
    supportsExposureComp:
      typeof caps.exposureCompensation?.min === 'number' &&
      typeof caps.exposureCompensation?.max === 'number',
    supportsBrightness:
      typeof caps.brightness?.min === 'number' &&
      typeof caps.brightness?.max === 'number',
    supportsContinuousWb: wbModes.includes('continuous'),
    focusMode: settings.focusMode ?? null,
  };
}

/**
 * Builds capability-safe MediaTrackConstraints for `applyConstraints({ advanced: [...] })`:
 *  - Enables continuous autofocus on phones & AF webcams (`focusMode: 'continuous'`)
 *  - Enables continuous exposure & auto white balance when supported (preventing fixed manual tint)
 *  - Applies `exposureBiasPct` (`-50..+50`) via `exposureCompensation` (EV) or hardware `brightness`
 *    so bright tabletops & AprilTag quiet zones don't blow out.
 */
export function buildOptimalCameraConstraintSet(
  caps: ExtendedMediaTrackCapabilities,
  exposureBiasPct: number,
): ExtendedConstraintSet {
  const out: ExtendedConstraintSet = {};
  const biasNorm = Math.max(-1, Math.min(1, exposureBiasPct / 50));

  if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
    out.focusMode = 'continuous';
  }
  if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('continuous')) {
    out.exposureMode = 'continuous';
  }
  if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes('continuous')) {
    out.whiteBalanceMode = 'continuous';
  }

  if (
    caps.exposureCompensation &&
    typeof caps.exposureCompensation.min === 'number' &&
    typeof caps.exposureCompensation.max === 'number'
  ) {
    const rawEv =
      biasNorm >= 0
        ? biasNorm * caps.exposureCompensation.max
        : biasNorm * Math.abs(caps.exposureCompensation.min);
    out.exposureCompensation = quantizeToRange(rawEv, caps.exposureCompensation);
  } else if (
    caps.brightness &&
    typeof caps.brightness.min === 'number' &&
    typeof caps.brightness.max === 'number'
  ) {
    const { min, max } = caps.brightness;
    // Standard UVC webcams (e.g. eMeet C960: 60..225, hw default 125) often default ~40% of range.
    const neutral = min + (max - min) * 0.4;
    const rawBright =
      biasNorm >= 0
        ? neutral + biasNorm * (max - neutral)
        : neutral + biasNorm * (neutral - min) * 0.85;
    out.brightness = quantizeToRange(rawBright, caps.brightness);
  }

  if (
    exposureBiasPct < 0 &&
    caps.contrast &&
    typeof caps.contrast.min === 'number' &&
    typeof caps.contrast.max === 'number'
  ) {
    const { min, max } = caps.contrast;
    out.contrast = quantizeToRange(min + (max - min) * 0.53, caps.contrast);
  }

  return out;
}

/**
 * Applies capability-guarded focus, exposure, and white-balance tuning to an active video track.
 */
export async function applyOptimalCameraConstraints(
  track: MediaStreamTrack | null | undefined,
  exposureBiasPct: number,
): Promise<boolean> {
  if (!track || typeof track.applyConstraints !== 'function') return false;
  const caps = (track.getCapabilities?.() ?? {}) as ExtendedMediaTrackCapabilities;
  const set = buildOptimalCameraConstraintSet(caps, exposureBiasPct);
  if (Object.keys(set).length === 0) return false;
  try {
    await track.applyConstraints({
      advanced: [set as MediaTrackConstraintSet],
    });
    return true;
  } catch {
    return false;
  }
}

/**
 * Triggers a single-shot autofocus cycle on motorized AF cameras / phones, then returns to
 * continuous autofocus when supported. Cleanly reports fixed-focus hardware.
 */
export async function triggerSingleShotAutofocus(
  track: MediaStreamTrack | null | undefined,
): Promise<{ ok: boolean; fixedFocus: boolean; message: string }> {
  if (!track || typeof track.applyConstraints !== 'function') {
    return { ok: false, fixedFocus: true, message: 'No active camera track.' };
  }
  const caps = (track.getCapabilities?.() ?? {}) as ExtendedMediaTrackCapabilities;
  const modes = Array.isArray(caps.focusMode) ? caps.focusMode : [];
  if (modes.length === 0) {
    return {
      ok: false,
      fixedFocus: true,
      message: 'Fixed-focus camera hardware (no autofocus capability reported).',
    };
  }
  try {
    if (modes.includes('single-shot')) {
      await track.applyConstraints({
        advanced: [{ focusMode: 'single-shot' } as MediaTrackConstraintSet],
      });
      if (modes.includes('continuous')) {
        await new Promise((r) => setTimeout(r, 550));
        if (track.readyState === 'live') {
          await track.applyConstraints({
            advanced: [{ focusMode: 'continuous' } as MediaTrackConstraintSet],
          });
        }
      }
      return { ok: true, fixedFocus: false, message: 'Refocused camera lens.' };
    }
    if (modes.includes('continuous')) {
      await track.applyConstraints({
        advanced: [{ focusMode: 'continuous' } as MediaTrackConstraintSet],
      });
      return { ok: true, fixedFocus: false, message: 'Continuous autofocus enabled.' };
    }
  } catch (err) {
    return {
      ok: false,
      fixedFocus: false,
      message: `Autofocus request failed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
  return { ok: false, fixedFocus: true, message: 'Camera does not support software autofocus triggers.' };
}

/**
 * Computes crisp capture dimensions & scaled intrinsics for calibrated sync/baseline keyframes so
 * localization caps the longest edge to `maxSweepDim` (works cleanly for both landscape and portrait phones).
 */
export function computeScaledSweepTarget(
  videoW: number,
  videoH: number,
  detW: number,
  detH: number,
  detK: CameraIntrinsics,
  maxSweepDim = 1280,
): { width: number; height: number; intrinsics: CameraIntrinsics } {
  const maxVideoDim = Math.max(videoW, videoH);
  const maxDetDim = Math.max(detW, detH);
  if (videoW <= 0 || videoH <= 0 || maxVideoDim <= maxDetDim) {
    return { width: detW, height: detH, intrinsics: { ...detK } };
  }
  const targetMax = Math.min(maxSweepDim, maxVideoDim);
  if (targetMax <= maxDetDim) {
    return { width: detW, height: detH, intrinsics: { ...detK } };
  }
  const ratio = targetMax / maxVideoDim;
  const width = Math.max(1, Math.round(videoW * ratio));
  const height = Math.max(1, Math.round(videoH * ratio));
  const scale = width / detW;
  return {
    width,
    height,
    intrinsics: {
      fx: detK.fx * scale,
      fy: detK.fy * scale,
      cx: detK.cx * scale,
      cy: detK.cy * scale,
      width,
      height,
    },
  };
}
