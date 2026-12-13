import { BoardPreset, BoardPresetId, BoardTagSpec, INCH_TO_M, SiteState } from '../types/game';

/**
 * Computes the 4 outer corners of an 8x8 black AprilTag square in board coordinates (meters, Z-up).
 *
 * Corner ordering matches the detector's clockwise image order when viewed from +Z looking down at
 * the mat (top-left -> top-right -> bottom-right -> bottom-left of the upright tag):
 *   0: (-h, +h, 0)  top-left
 *   1: (+h, +h, 0)  top-right
 *   2: (+h, -h, 0)  bottom-right
 *   3: (-h, -h, 0)  bottom-left
 */
export function getTagBoardCorners(tag: BoardTagSpec): [number, number, number][] {
  const h = tag.blackSizeM / 2;
  const local: [number, number][] = [
    [-h, h],
    [h, h],
    [h, -h],
    [-h, -h],
  ];
  const c = Math.cos(tag.yawRad);
  const s = Math.sin(tag.yawRad);
  return local.map(([lx, ly]) => [
    tag.xM + lx * c - ly * s,
    tag.yM + lx * s + ly * c,
    tag.zM,
  ]);
}

export interface TagDimensionSegment {
  x1M: number;
  y1M: number;
  x2M: number;
  y2M: number;
  distanceMm: number;
  label: string;
}

/**
 * Computes clear center-to-center millimeter measurements between adjacent tags (or from the
 * bottom-left mat origin for single-tag SLAM presets) for both the 3D table view and print sheets.
 */
export function computeTagDimensionSegments(preset: BoardPreset): TagDimensionSegment[] {
  const tags = preset.tags;
  const segments: TagDimensionSegment[] = [];
  if (tags.length === 0) return segments;

  if (tags.length === 1) {
    const t = tags[0];
    // Show exact X and Y offset in mm from the bottom-left (0, 0) mat origin.
    segments.push({
      x1M: 0,
      y1M: t.yM,
      x2M: t.xM,
      y2M: t.yM,
      distanceMm: t.xM * 1000,
      label: `X: ${(t.xM * 1000).toFixed(1)} mm`,
    });
    segments.push({
      x1M: t.xM,
      y1M: 0,
      x2M: t.xM,
      y2M: t.yM,
      distanceMm: t.yM * 1000,
      label: `Y: ${(t.yM * 1000).toFixed(1)} mm`,
    });
    return segments;
  }

  // Group collinear rows (same Y within 5 mm) and columns (same X within 5 mm) for clean chain dimensions.
  const seen = new Set<string>();
  const addSeg = (a: BoardTagSpec, b: BoardTagSpec) => {
    const key = a.id < b.id ? `${a.id}-${b.id}` : `${b.id}-${a.id}`;
    if (seen.has(key)) return;
    seen.add(key);
    const distMm = Math.hypot(b.xM - a.xM, b.yM - a.yM) * 1000;
    segments.push({
      x1M: a.xM,
      y1M: a.yM,
      x2M: b.xM,
      y2M: b.yM,
      distanceMm: distMm,
      label: `${Math.round(distMm)} mm`,
    });
  };

  // Horizontal neighbors (same Y row).
  const byY = new Map<number, BoardTagSpec[]>();
  for (const tag of tags) {
    const bucket = Math.round(tag.yM / 0.005);
    const list = byY.get(bucket) ?? [];
    list.push(tag);
    byY.set(bucket, list);
  }
  for (const row of byY.values()) {
    row.sort((a, b) => a.xM - b.xM);
    for (let i = 0; i + 1 < row.length; i++) {
      addSeg(row[i], row[i + 1]);
    }
  }

  // Vertical neighbors (same X column).
  const byX = new Map<number, BoardTagSpec[]>();
  for (const tag of tags) {
    const bucket = Math.round(tag.xM / 0.005);
    const list = byX.get(bucket) ?? [];
    list.push(tag);
    byX.set(bucket, list);
  }
  for (const col of byX.values()) {
    col.sort((a, b) => a.yM - b.yM);
    for (let i = 0; i + 1 < col.length; i++) {
      addSeg(col[i], col[i + 1]);
    }
  }

  return segments;
}

function tagIn(id: number, xIn: number, yIn: number, blackSizeMm: number, label: string): BoardTagSpec {
  return {
    id,
    xM: xIn * INCH_TO_M,
    yM: yIn * INCH_TO_M,
    zM: 0,
    blackSizeM: blackSizeMm / 1000,
    yawRad: 0,
    label,
  };
}

const RESERVED_COASTER_TAG_IDS = new Set([30, 31, 32, 33, 36, 37, 38, 39]);

/**
 * Generates a centered, 6-inch spaced rectangular AprilTag grid (`xsIn × ysIn`) skipping
 * tag IDs #30–#33 and #36–#39 (reserved for the 360° Scan Coasters).
 */
function buildSixInchGridTags(xsIn: number[], ysIn: number[], blackSizeMm: number): BoardTagSpec[] {
  const tags: BoardTagSpec[] = [];
  let id = 0;
  for (let r = 0; r < ysIn.length; r++) {
    for (let c = 0; c < xsIn.length; c++) {
      while (RESERVED_COASTER_TAG_IDS.has(id)) id++;
      tags.push(tagIn(id, xsIn[c], ysIn[r], blackSizeMm, `Grid (${xsIn[c]}", ${ysIn[r]}")`));
      id++;
    }
  }
  return tags;
}

const BANNER_24X36_TAGS = buildSixInchGridTags(
  [3.0, 9.0, 15.0, 21.0, 27.0, 33.0],
  [3.0, 9.0, 15.0, 21.0],
  36,
);

const BANNER_24X48_TAGS = buildSixInchGridTags(
  [3.0, 9.0, 15.0, 21.0, 27.0, 33.0, 39.0, 45.0],
  [3.0, 9.0, 15.0, 21.0],
  36,
);

// Exact 6" × 6" square centered on 11" × 8.5" US Letter landscape paper:
// 28 mm black square -> 35 mm (1.378") total quiet zone -> >= 0.56" (14.2 mm) clear margin on all 4 edges.
const LETTER_85X11_TAGS = buildSixInchGridTags(
  [2.5, 8.5],
  [1.25, 7.25],
  28,
);

export const BOARD_PRESETS: Record<BoardPresetId, BoardPreset> = {
  'banner-24x48': {
    id: 'banner-24x48',
    name: '4\' × 2\' Banner (48" × 24") — 6" AprilTag Grid',
    description:
      'Standard 4×2 ft (48"×24") banner with an 8×4 grid of 36 mm AprilTags at exact 6" spacing (#0–#29, #34–#35) and >= 2.1" edge margins so nothing clips at 100% print scale.',
    matWidthM: 48 * INCH_TO_M,
    matDepthM: 24 * INCH_TO_M,
    playWidthM: 48 * INCH_TO_M,
    playDepthM: 24 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: BANNER_24X48_TAGS,
  },
  'banner-24x36': {
    id: 'banner-24x36',
    name: '36" × 24" Banner / Poster — 6" AprilTag Grid',
    description:
      'Standard 36"×24" (2×3 ft / ARCH D) poster or matte vinyl banner with a 6×4 grid of 36 mm AprilTags at exact 6" spacing (#0–#23) and >= 2.1" edge margins.',
    matWidthM: 36 * INCH_TO_M,
    matDepthM: 24 * INCH_TO_M,
    playWidthM: 36 * INCH_TO_M,
    playDepthM: 24 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: BANNER_24X36_TAGS,
  },
  'letter-8.5x11': {
    id: 'letter-8.5x11',
    name: '11" × 8.5" Printer Paper (US Letter) — 6" AprilTag Grid',
    description:
      'Single US Letter landscape sheet (11"×8.5") with a centered 2×2 grid of 28 mm AprilTags at exact 6" spacing (#0–#3) and >= 0.56" (14.2 mm) printer-safe margins.',
    matWidthM: 11 * INCH_TO_M,
    matDepthM: 8.5 * INCH_TO_M,
    playWidthM: 11 * INCH_TO_M,
    playDepthM: 8.5 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: LETTER_85X11_TAGS,
  },
};

export function getBoardPreset(id: BoardPresetId | string): BoardPreset {
  return BOARD_PRESETS[id as BoardPresetId] ?? BOARD_PRESETS['banner-24x48'];
}

/**
 * Returns the center of the preset's playable area in bottom-left print coordinates.
 * Shared battlefield coordinates place `(0, 0, 0)` at this center so any player can use any
 * board size or AprilTag layout to locate the same battlefield origin.
 */
export function getBoardOriginOffset(preset: BoardPreset): { xM: number; yM: number } {
  return {
    xM: preset.playOffsetXM + preset.playWidthM * 0.5,
    yM: preset.playOffsetYM + preset.playDepthM * 0.5,
  };
}

/**
 * Returns a board preset's AprilTags expressed relative to the shared battlefield origin `(0, 0, 0)`
 * at the center of the playable area. Used for camera PnP tracking, SLAM anchoring, and tag masking.
 */
export function getBoardTrackingTags(preset: BoardPreset): BoardTagSpec[] {
  const origin = getBoardOriginOffset(preset);
  return preset.tags.map((tag) => ({
    ...tag,
    xM: tag.xM - origin.xM,
    yM: tag.yM - origin.yM,
  }));
}

/**
 * Returns generous `[minX, maxX, minY, maxY]` tracking/localization bounds centered at `(0, 0)`
 * spanning at least a full 70×46" tabletop (+15 cm margin), so compact origin-calibration boards
 * (`36×24"`, `48×24"`, `11×8.5"`) still track visual features and locate minis across any table.
 */
export function getBattlefieldBoundsM(preset?: BoardPreset): [number, number, number, number] {
  const halfW = Math.max((preset?.matWidthM ?? 0) * 0.5, 35 * INCH_TO_M) + 0.15;
  const halfD = Math.max((preset?.matDepthM ?? 0) * 0.5, 23 * INCH_TO_M) + 0.15;
  return [-halfW, halfW, -halfD, halfD];
}

const LEGACY_BOARD_ORIGIN_OFFSETS: Record<string, { xM: number; yM: number }> = {
  'strike-force-1tag-slam': { xM: 35 * INCH_TO_M, yM: 23 * INCH_TO_M },
  'strike-force-44x60': { xM: 35 * INCH_TO_M, yM: 23 * INCH_TO_M },
  'classic-46x70': { xM: 35 * INCH_TO_M, yM: 23 * INCH_TO_M },
  'banner-44x60': { xM: 30 * INCH_TO_M, yM: 22 * INCH_TO_M },
  'desk-test-1tag-slam': { xM: 5 * INCH_TO_M, yM: 3.5 * INCH_TO_M },
  'desk-test-letter': { xM: 5 * INCH_TO_M, yM: 3.5 * INCH_TO_M },
};

/**
 * Upgrades legacy `mat-bottom-left` (untagged) or retired-preset SiteState snapshots into
 * canonical center-origin battlefield coordinates.
 */
export function normalizeSiteStateToBattlefieldOrigin(state: SiteState): SiteState {
  const validPresetId: BoardPresetId =
    (state.boardPresetId as string) in BOARD_PRESETS ? state.boardPresetId : 'banner-24x48';
  if (state.coordOrigin === 'center') {
    return validPresetId === state.boardPresetId ? state : { ...state, boardPresetId: validPresetId };
  }
  const origin =
    LEGACY_BOARD_ORIGIN_OFFSETS[state.boardPresetId as string] ??
    getBoardOriginOffset(getBoardPreset(validPresetId));
  return {
    ...state,
    boardPresetId: validPresetId,
    coordOrigin: 'center',
    terrain: state.terrain.map((piece) => ({
      ...piece,
      xM: piece.xM - origin.xM,
      yM: piece.yM - origin.yM,
      supportPlanes: piece.supportPlanes.map((p) => ({
        ...p,
        minXM: p.minXM - origin.xM,
        maxXM: p.maxXM - origin.xM,
        minYM: p.minYM - origin.yM,
        maxYM: p.maxYM - origin.yM,
      })),
    })),
    units: state.units.map((unit) => ({
      ...unit,
      xM: unit.xM - origin.xM,
      yM: unit.yM - origin.yM,
    })),
  };
}
