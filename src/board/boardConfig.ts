import { BoardPreset, BoardPresetId, BoardTagSpec, INCH_TO_M } from '../types/game';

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

/**
 * Single anchor tag (64 mm black square) placed in the bottom-left margin of the LuxDesk 70x46" cutting mat.
 * Once Tag #0 locks the board coordinate frame and metric scale, visual feature SLAM tracks across
 * the entire 44x60" battlefield and static terrain with no additional tags needed.
 */
const STRIKE_FORCE_1TAG_SLAM: BoardTagSpec[] = [
  tagIn(0, 2.5, 4.0, 64, 'Anchor #0 (63.5 mm, 101.6 mm)'),
];

/**
 * Single anchor tag (40 mm black square) for the 1-page US Letter / A4 Desk Test Mat.
 * Visual feature SLAM tracks the rest of the sheet and tabletop miniatures.
 */
const DESK_TEST_1TAG_SLAM: BoardTagSpec[] = [
  { id: 20, xM: 0.032, yM: 0.032, zM: 0, blackSizeM: 0.04, yawRad: 0, label: 'Desk Anchor #20' },
];

/**
 * Multi-tag perimeter option for 44x60" Strike Force on the LuxDesk 70x46" cutting mat (16 tags).
 */
const STRIKE_FORCE_TAGS: BoardTagSpec[] = [
  tagIn(0, 2.5, 4.0, 48, 'Left-SW (2.5", 4")'),
  tagIn(1, 2.5, 16.0, 48, 'Left-MidS (2.5", 16")'),
  tagIn(2, 2.5, 30.0, 48, 'Left-MidN (2.5", 30")'),
  tagIn(3, 2.5, 42.0, 48, 'Left-NW (2.5", 42")'),
  tagIn(4, 67.5, 4.0, 48, 'Right-SE (67.5", 4")'),
  tagIn(5, 67.5, 16.0, 48, 'Right-MidS (67.5", 16")'),
  tagIn(6, 67.5, 30.0, 48, 'Right-MidN (67.5", 30")'),
  tagIn(7, 67.5, 42.0, 48, 'Right-NE (67.5", 42")'),
  tagIn(8, 15.0, 0.0, 48, 'South-1 (15", 0")'),
  tagIn(9, 28.0, 0.0, 48, 'South-2 (28", 0")'),
  tagIn(10, 42.0, 0.0, 48, 'South-3 (42", 0")'),
  tagIn(11, 55.0, 0.0, 48, 'South-4 (55", 0")'),
  tagIn(12, 15.0, 46.0, 48, 'North-1 (15", 46")'),
  tagIn(13, 28.0, 46.0, 48, 'North-2 (28", 46")'),
  tagIn(14, 42.0, 46.0, 48, 'North-3 (42", 46")'),
  tagIn(15, 55.0, 46.0, 48, 'North-4 (55", 46")'),
];

const CLASSIC_46X70_TAGS: BoardTagSpec[] = [
  tagIn(0, 1.5, 4.0, 48, 'West-1 (1.5", 4")'),
  tagIn(1, 1.5, 16.0, 48, 'West-2 (1.5", 16")'),
  tagIn(2, 1.5, 30.0, 48, 'West-3 (1.5", 30")'),
  tagIn(3, 1.5, 42.0, 48, 'West-4 (1.5", 42")'),
  tagIn(4, 68.5, 4.0, 48, 'East-1 (68.5", 4")'),
  tagIn(5, 68.5, 16.0, 48, 'East-2 (68.5", 16")'),
  tagIn(6, 68.5, 30.0, 48, 'East-3 (68.5", 30")'),
  tagIn(7, 68.5, 42.0, 48, 'East-4 (68.5", 42")'),
  tagIn(8, 14.0, 1.5, 48, 'South-1 (14", 1.5")'),
  tagIn(9, 28.0, 1.5, 48, 'South-2 (28", 1.5")'),
  tagIn(10, 42.0, 1.5, 48, 'South-3 (42", 1.5")'),
  tagIn(11, 56.0, 1.5, 48, 'South-4 (56", 1.5")'),
  tagIn(12, 14.0, 44.5, 48, 'North-1 (14", 44.5")'),
  tagIn(13, 28.0, 44.5, 48, 'North-2 (28", 44.5")'),
  tagIn(14, 42.0, 44.5, 48, 'North-3 (42", 44.5")'),
  tagIn(15, 56.0, 44.5, 48, 'North-4 (56", 44.5")'),
];

const BANNER_44X60_TAGS: BoardTagSpec[] = [
  tagIn(0, 2.25, 2.25, 54, 'SW Corner (2.25", 2.25")'),
  tagIn(1, 2.25, 15.0, 54, 'West-S (2.25", 15")'),
  tagIn(2, 2.25, 29.0, 54, 'West-N (2.25", 29")'),
  tagIn(3, 2.25, 41.75, 54, 'NW Corner (2.25", 41.75")'),
  tagIn(4, 57.75, 2.25, 54, 'SE Corner (57.75", 2.25")'),
  tagIn(5, 57.75, 15.0, 54, 'East-S (57.75", 15")'),
  tagIn(6, 57.75, 29.0, 54, 'East-N (57.75", 29")'),
  tagIn(7, 57.75, 41.75, 54, 'NE Corner (57.75", 41.75")'),
  tagIn(8, 14.0, 2.25, 54, 'South-1 (14", 2.25")'),
  tagIn(9, 24.5, 2.25, 54, 'South-2 (24.5", 2.25")'),
  tagIn(10, 35.5, 2.25, 54, 'South-3 (35.5", 2.25")'),
  tagIn(11, 46.0, 2.25, 54, 'South-4 (46", 2.25")'),
  tagIn(12, 14.0, 41.75, 54, 'North-1 (14", 41.75")'),
  tagIn(13, 24.5, 41.75, 54, 'North-2 (24.5", 41.75")'),
  tagIn(14, 35.5, 41.75, 54, 'North-3 (35.5", 41.75")'),
  tagIn(15, 46.0, 41.75, 54, 'North-4 (46", 41.75")'),
];

const BANNER_24X36_TAGS: BoardTagSpec[] = [
  tagIn(0, 1.75, 1.75, 42, 'SW Corner (1.75", 1.75")'),
  tagIn(1, 1.75, 12.0, 42, 'West-Mid (1.75", 12")'),
  tagIn(2, 1.75, 22.25, 42, 'NW Corner (1.75", 22.25")'),
  tagIn(3, 34.25, 1.75, 42, 'SE Corner (34.25", 1.75")'),
  tagIn(4, 34.25, 12.0, 42, 'East-Mid (34.25", 12")'),
  tagIn(5, 34.25, 22.25, 42, 'NE Corner (34.25", 22.25")'),
  tagIn(6, 10.0, 1.75, 42, 'South-1 (10", 1.75")'),
  tagIn(7, 18.0, 1.75, 42, 'South-2 (18", 1.75")'),
  tagIn(8, 26.0, 1.75, 42, 'South-3 (26", 1.75")'),
  tagIn(9, 10.0, 22.25, 42, 'North-1 (10", 22.25")'),
  tagIn(10, 18.0, 22.25, 42, 'North-2 (18", 22.25")'),
  tagIn(11, 26.0, 22.25, 42, 'North-3 (26", 22.25")'),
];

const BANNER_24X48_TAGS: BoardTagSpec[] = (() => {
  const xs = [2.0, 13.0, 24.0, 35.0, 46.0];
  const ys = [2.0, 12.0, 22.0];
  const tags: BoardTagSpec[] = [];
  let id = 0;
  for (let r = 0; r < ys.length; r++) {
    for (let c = 0; c < xs.length; c++) {
      tags.push(tagIn(id, xs[c], ys[r], 36, `Grid (${xs[c]}", ${ys[r]}")`));
      id++;
    }
  }
  return tags;
})();

const DESK_TEST_TAGS: BoardTagSpec[] = [
  { id: 20, xM: 0.025, yM: 0.025, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-SW' },
  { id: 21, xM: 0.127, yM: 0.025, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-S' },
  { id: 22, xM: 0.229, yM: 0.025, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-SE' },
  { id: 23, xM: 0.025, yM: 0.1528, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-NW' },
  { id: 24, xM: 0.127, yM: 0.1528, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-N' },
  { id: 25, xM: 0.229, yM: 0.1528, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-NE' },
];

export const BOARD_PRESETS: Record<BoardPresetId, BoardPreset> = {
  'strike-force-1tag-slam': {
    id: 'strike-force-1tag-slam',
    name: '44x60" Strike Force — 1 Tag + Visual SLAM (Recommended)',
    description:
      'Tape ONE 64 mm Tag #0 at (63.5 mm, 101.6 mm) in the bottom-left margin of your 70x46" cutting mat. Look at Tag #0 once to lock scale/origin; image-feature SLAM tracks the rest of the 6-foot board.',
    matWidthM: 70 * INCH_TO_M,
    matDepthM: 46 * INCH_TO_M,
    playWidthM: 60 * INCH_TO_M,
    playDepthM: 44 * INCH_TO_M,
    playOffsetXM: 5 * INCH_TO_M,
    playOffsetYM: 1 * INCH_TO_M,
    gridStepM: INCH_TO_M,
    tags: STRIKE_FORCE_1TAG_SLAM,
  },
  'desk-test-1tag-slam': {
    id: 'desk-test-1tag-slam',
    name: 'Desk Test Mat (10x7") — 1 Tag + Visual SLAM (1 Page)',
    description:
      'Single US Letter / A4 sheet with ONE 40 mm anchor Tag #20 in the bottom-left corner plus subtle SLAM-friendly grid corner markers so you can test single-tag SLAM immediately on your desk.',
    matWidthM: 10 * INCH_TO_M,
    matDepthM: 7 * INCH_TO_M,
    playWidthM: 10 * INCH_TO_M,
    playDepthM: 7 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: DESK_TEST_1TAG_SLAM,
  },
  'banner-44x60': {
    id: 'banner-44x60',
    name: '44x60" Strike Force Banner — 16 Perimeter Tags + SLAM',
    description:
      'Exact 60x44" Strike Force battlefield designed for a single 44x60" matte vinyl or fabric banner print with 16 built-in 54 mm perimeter tags (#0–#15).',
    matWidthM: 60 * INCH_TO_M,
    matDepthM: 44 * INCH_TO_M,
    playWidthM: 60 * INCH_TO_M,
    playDepthM: 44 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: BANNER_44X60_TAGS,
  },
  'banner-24x36': {
    id: 'banner-24x36',
    name: '24x36" Skirmish Banner / Poster — 12 Perimeter Tags + SLAM',
    description:
      'Standard 36x24" (ARCH D / 2x3 ft) poster or matte vinyl banner with 12 built-in 42 mm perimeter tags (#0–#11). Ideal for Kill Team, Combat Patrol, or desk play.',
    matWidthM: 36 * INCH_TO_M,
    matDepthM: 24 * INCH_TO_M,
    playWidthM: 36 * INCH_TO_M,
    playDepthM: 24 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: BANNER_24X36_TAGS,
  },
  'banner-24x48': {
    id: 'banner-24x48',
    name: '24x48" Banner (2×4 ft) — 15-Tag Sparse Grid + SLAM',
    description:
      'Standard 2×4 ft (48×24") matte vinyl banner with a 5×3 sparse grid of 36 mm tags (#0–#14, ~11" spacing) so at least 2–4 tags stay in frame everywhere while leaving >92% open mat.',
    matWidthM: 48 * INCH_TO_M,
    matDepthM: 24 * INCH_TO_M,
    playWidthM: 48 * INCH_TO_M,
    playDepthM: 24 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: BANNER_24X48_TAGS,
  },
  'strike-force-44x60': {
    id: 'strike-force-44x60',
    name: '44x60" Strike Force — 16 Perimeter Tags + SLAM',
    description:
      'Standard 44x60" board centered on the 70x46" cutting mat with 16 perimeter tag36h11 markers + SLAM bridging for zero-drift long sessions.',
    matWidthM: 70 * INCH_TO_M,
    matDepthM: 46 * INCH_TO_M,
    playWidthM: 60 * INCH_TO_M,
    playDepthM: 44 * INCH_TO_M,
    playOffsetXM: 5 * INCH_TO_M,
    playOffsetYM: 1 * INCH_TO_M,
    gridStepM: INCH_TO_M,
    tags: STRIKE_FORCE_TAGS,
  },
  'classic-46x70': {
    id: 'classic-46x70',
    name: 'Full 46x70" Cutting Mat — 16 Edge Tags + SLAM',
    description: 'Full 70x46" printed grid of the LuxDesk cutting mat with 16 edge tag36h11 markers + SLAM.',
    matWidthM: 70 * INCH_TO_M,
    matDepthM: 46 * INCH_TO_M,
    playWidthM: 70 * INCH_TO_M,
    playDepthM: 46 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: CLASSIC_46X70_TAGS,
  },
  'desk-test-letter': {
    id: 'desk-test-letter',
    name: 'Desk Test Mat (10x7") — 6 Multi-Tag + SLAM (1 Page)',
    description:
      'Single US Letter / A4 sheet with 6 perimeter tags (center-to-center mm spacing shown) to compare multi-tag PnP vs single-tag SLAM.',
    matWidthM: 10 * INCH_TO_M,
    matDepthM: 7 * INCH_TO_M,
    playWidthM: 10 * INCH_TO_M,
    playDepthM: 7 * INCH_TO_M,
    playOffsetXM: 0,
    playOffsetYM: 0,
    gridStepM: INCH_TO_M,
    tags: DESK_TEST_TAGS,
  },
};

export function getBoardPreset(id: BoardPresetId): BoardPreset {
  return BOARD_PRESETS[id] ?? BOARD_PRESETS['strike-force-1tag-slam'];
}
