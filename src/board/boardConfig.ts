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
 * 44x60" Warhammer 40k Strike Force board centered on the LuxDesk 70x46" cutting mat grid.
 * Playable area occupies X in [5", 65"], Y in [1", 45"].
 * 16 perimeter tag36h11 markers (48 mm black square / 60 mm tile) sit neatly in the side margins
 * and along the top/bottom edges so they never collide with deployment zones while keeping tags
 * visible from almost any tabletop camera angle.
 */
const STRIKE_FORCE_TAGS: BoardTagSpec[] = [
  // Left margin (X = 2.5 in, outside 5..65" play zone)
  tagIn(0, 2.5, 4.0, 48, 'Left-SW (2.5", 4")'),
  tagIn(1, 2.5, 16.0, 48, 'Left-MidS (2.5", 16")'),
  tagIn(2, 2.5, 30.0, 48, 'Left-MidN (2.5", 30")'),
  tagIn(3, 2.5, 42.0, 48, 'Left-NW (2.5", 42")'),
  // Right margin (X = 67.5 in, outside 5..65" play zone)
  tagIn(4, 67.5, 4.0, 48, 'Right-SE (67.5", 4")'),
  tagIn(5, 67.5, 16.0, 48, 'Right-MidS (67.5", 16")'),
  tagIn(6, 67.5, 30.0, 48, 'Right-MidN (67.5", 30")'),
  tagIn(7, 67.5, 42.0, 48, 'Right-NE (67.5", 42")'),
  // Bottom edge (Y = 0.0 in, tape along mat bottom border)
  tagIn(8, 15.0, 0.0, 48, 'South-1 (15", 0")'),
  tagIn(9, 28.0, 0.0, 48, 'South-2 (28", 0")'),
  tagIn(10, 42.0, 0.0, 48, 'South-3 (42", 0")'),
  tagIn(11, 55.0, 0.0, 48, 'South-4 (55", 0")'),
  // Top edge (Y = 46.0 in, tape along mat top border)
  tagIn(12, 15.0, 46.0, 48, 'North-1 (15", 46")'),
  tagIn(13, 28.0, 46.0, 48, 'North-2 (28", 46")'),
  tagIn(14, 42.0, 46.0, 48, 'North-3 (42", 46")'),
  tagIn(15, 55.0, 46.0, 48, 'North-4 (55", 46")'),
];

/**
 * Full 70x46" LuxDesk cutting mat usable grid (classic 40k / Onslaught tabletop).
 * 16 tags placed right on the outer border ticks.
 */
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

/**
 * Single-page US Letter / A4 Landscape Desk Test Mat (254 x 177.8 mm = 10" x 7").
 * Print one page at 100% scale to immediately test AprilTag AR tracking, P2P sync,
 * and miniature pose localization on a desk before setting up the full 6-foot mat.
 */
const DESK_TEST_TAGS: BoardTagSpec[] = [
  { id: 20, xM: 0.025, yM: 0.025, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-SW' },
  { id: 21, xM: 0.127, yM: 0.025, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-S' },
  { id: 22, xM: 0.229, yM: 0.025, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-SE' },
  { id: 23, xM: 0.025, yM: 0.1528, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-NW' },
  { id: 24, xM: 0.127, yM: 0.1528, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-N' },
  { id: 25, xM: 0.229, yM: 0.1528, zM: 0, blackSizeM: 0.032, yawRad: 0, label: 'Desk-NE' },
];

export const BOARD_PRESETS: Record<BoardPresetId, BoardPreset> = {
  'strike-force-44x60': {
    id: 'strike-force-44x60',
    name: 'Warhammer 40k Strike Force (44x60" on 70x46" Mat)',
    description: 'Standard 10th-edition 44x60" board centered on the LuxDesk 48x72" cutting mat (70x46" grid) with 16 perimeter tag36h11 markers.',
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
    name: 'Full LuxDesk Cutting Mat (46x70" / Classic 4x6 ft)',
    description: 'Full 70x46" printed grid of the LuxDesk cutting mat with 16 edge tag36h11 markers.',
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
    name: 'Desk Test Mat (10x7" — Single US Letter / A4 Sheet)',
    description: 'Print one landscape sheet at 100% scale to immediately test multi-tag AR tracking, P2P sync, and mini localization on your desk.',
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
  return BOARD_PRESETS[id] ?? BOARD_PRESETS['strike-force-44x60'];
}
