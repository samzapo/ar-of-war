import type { ScanCoasterVariant } from '../scan/orbitScanner';

export interface CoasterCircleBaseGuide {
  /** Circle diameter in millimeters. */
  diameterMm: number;
  /** Circle radius in millimeters (`diameterMm / 2`). */
  radiusMm: number;
  /** True for core Citadel / Warhammer 40k standard diameters (drawn slightly darker for instant reading). */
  primary: boolean;
  /** Short crisp dimension label (e.g. "32", "28.5", "130"). */
  label: string;
  /** Label center X offset from coaster center in mm (+X right = unit FRONT). */
  labelOffsetXMm: number;
  /** Label center Y offset from coaster center in mm (+Y up = board North). */
  labelOffsetYMm: number;
}

export interface CoasterEllipseBaseGuide {
  /** Major axis length along local X (horizontal on coaster, unit FRONT = +X) in millimeters. */
  lengthMm: number;
  /** Minor axis width along local Y (vertical on coaster) in millimeters. */
  widthMm: number;
  /** Semi-major axis along X (`lengthMm / 2`) in millimeters. */
  rxMm: number;
  /** Semi-minor axis along Y (`widthMm / 2`) in millimeters. */
  ryMm: number;
  /** True for core Citadel / Warhammer 40k oval sizes. */
  primary: boolean;
  /** Short crisp dimension label (e.g. "75×42", "170×105"). */
  label: string;
  /** ASCII-safe label for Type1 PDF fonts (e.g. "75x42", "170x105"). */
  pdfLabel: string;
  /** Label center X offset from coaster center in mm (+X right = unit FRONT). */
  labelOffsetXMm: number;
  /** Label center Y offset from coaster center in mm (+Y up = board North). */
  labelOffsetYMm: number;
}

export interface CoasterBaseGuideSet {
  variant: ScanCoasterVariant;
  maxRadiusMm: number;
  circles: CoasterCircleBaseGuide[];
  ellipses: CoasterEllipseBaseGuide[];
}

interface RawCircleSpec {
  diameterMm: number;
  primary: boolean;
}

interface RawEllipseSpec {
  lengthMm: number;
  widthMm: number;
  primary: boolean;
}

/**
 * Comprehensive tabletop circular base diameters (mm): covers every Citadel / Warhammer 40k /
 * Age of Sigmar / Horus Heresy round base plus standard D&D (1"–4") and skirmish sizes.
 */
export const COASTER_CIRCLE_SPECS: readonly RawCircleSpec[] = [
  { diameterMm: 20, primary: false },
  { diameterMm: 25, primary: true },
  { diameterMm: 28.5, primary: true },
  { diameterMm: 30, primary: false },
  { diameterMm: 32, primary: true },
  { diameterMm: 35, primary: false },
  { diameterMm: 40, primary: true },
  { diameterMm: 45, primary: false },
  { diameterMm: 50, primary: true },
  { diameterMm: 55, primary: false },
  { diameterMm: 60, primary: true },
  { diameterMm: 65, primary: false },
  { diameterMm: 70, primary: false },
  { diameterMm: 75, primary: false },
  { diameterMm: 80, primary: true },
  { diameterMm: 90, primary: true },
  { diameterMm: 100, primary: true },
  { diameterMm: 120, primary: false },
  { diameterMm: 130, primary: true },
  { diameterMm: 150, primary: false },
  { diameterMm: 160, primary: true },
  { diameterMm: 180, primary: false },
];

/**
 * Comprehensive tabletop elliptical / oval base sizes (Length x Width in mm).
 * Canonical AR of War orientation (`baseRotationDeg = 0`):
 *  - Length (`widthM` / `ellipseLengthMm`) runs horizontally along local X (FRONT = +X, right on sheet).
 *  - Width (`depthM` / `ellipseWidthMm`) runs vertically along local Y (board +Y, up on sheet).
 */
export const COASTER_ELLIPSE_SPECS: readonly RawEllipseSpec[] = [
  { lengthMm: 40, widthMm: 25, primary: false },
  { lengthMm: 50, widthMm: 25, primary: false },
  { lengthMm: 60, widthMm: 35, primary: true },
  { lengthMm: 70, widthMm: 25, primary: true },
  { lengthMm: 75, widthMm: 42, primary: true },
  { lengthMm: 90, widthMm: 52, primary: true },
  { lengthMm: 100, widthMm: 60, primary: false },
  { lengthMm: 105, widthMm: 70, primary: true },
  { lengthMm: 120, widthMm: 92, primary: true },
  { lengthMm: 150, widthMm: 95, primary: true },
  { lengthMm: 170, widthMm: 105, primary: true },
];

// Four steep alternating radial rays for circle labels (kept >= 50 deg away from ellipse rays).
const CIRCLE_LABEL_ANGLES_DEG = [72, 108, -108, -72] as const;

// Four shallow alternating parametric rays for ellipse labels (kept clear of both +X/-X arrows and circle rays).
const ELLIPSE_LABEL_ANGLES_DEG = [22, -22, 158, -158] as const;

function fmtDim(mm: number): string {
  return Number.isInteger(mm) ? String(mm) : mm.toFixed(1);
}

/**
 * Returns the exact millimeter-scale circular and elliptical base placement guides that fit safely
 * inside the open scan stage of a given coaster variant without encroaching on AprilTag quiet zones.
 */
export function getCoasterBaseGuides(variant: ScanCoasterVariant): CoasterBaseGuideSet {
  // Keep every outline + label strictly inside each coaster's scan stage & clear of tag quiet zones:
  //  - mini: cardinal tags at 60 mm (quiet zone inner edge 42.5 mm, #32 label at 39.5 mm) -> max 38 mm (75 mm bases)
  //  - terrain: corner tags at (+/-90, +/-64), stage ring 66 mm -> max 65 mm (130 mm circles, 120x92 ovals)
  //  - full-sheet: corner tags at (+/-111, +/-79), stage ring 95 mm -> max 92 mm (all 22 circles + all 11 ovals)
  const maxRadiusMm = variant === 'mini' ? 38 : variant === 'terrain' ? 65 : 92;

  const circles: CoasterCircleBaseGuide[] = [];
  let cIdx = 0;
  for (const spec of COASTER_CIRCLE_SPECS) {
    const r = spec.diameterMm * 0.5;
    if (r > maxRadiusMm + 1e-6) continue;
    const angleRad = (CIRCLE_LABEL_ANGLES_DEG[cIdx % 4] * Math.PI) / 180;
    cIdx++;
    circles.push({
      diameterMm: spec.diameterMm,
      radiusMm: r,
      primary: spec.primary,
      label: fmtDim(spec.diameterMm),
      labelOffsetXMm: Math.cos(angleRad) * r,
      labelOffsetYMm: Math.sin(angleRad) * r,
    });
  }

  const ellipses: CoasterEllipseBaseGuide[] = [];
  let eIdx = 0;
  for (const spec of COASTER_ELLIPSE_SPECS) {
    const rx = spec.lengthMm * 0.5;
    const ry = spec.widthMm * 0.5;
    if (rx > maxRadiusMm + 1e-6 || ry > maxRadiusMm + 1e-6) continue;
    const angleRad = (ELLIPSE_LABEL_ANGLES_DEG[eIdx % 4] * Math.PI) / 180;
    eIdx++;
    const lStr = fmtDim(spec.lengthMm);
    const wStr = fmtDim(spec.widthMm);
    ellipses.push({
      lengthMm: spec.lengthMm,
      widthMm: spec.widthMm,
      rxMm: rx,
      ryMm: ry,
      primary: spec.primary,
      label: `${lStr}×${wStr}`,
      pdfLabel: `${lStr}x${wStr}`,
      labelOffsetXMm: Math.cos(angleRad) * rx,
      labelOffsetYMm: Math.sin(angleRad) * ry,
    });
  }

  return { variant, maxRadiusMm, circles, ellipses };
}
