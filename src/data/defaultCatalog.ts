import { computeProceduralSupportPlanes } from '../render/models';
import {
  BoardPreset,
  INCH_TO_M,
  PlacedUnit,
  TerrainPiece,
  UnitAssetMeta,
} from '../types/game';

export function createDefaultArmyCatalog(colorHex: string): UnitAssetMeta[] {
  return [
    {
      id: 'intercessor-32',
      name: 'Intercessor Marine (32mm)',
      faction: 'Astartes',
      baseId: 'round-32',
      heightM: 0.038,
      colorHex,
      silhouette: 'marine',
    },
    {
      id: 'terminator-40',
      name: 'Terminator Captain (40mm)',
      faction: 'Astartes',
      baseId: 'round-40',
      heightM: 0.046,
      colorHex,
      silhouette: 'terminator',
    },
    {
      id: 'dreadnought-60',
      name: 'Dreadnought Walker (60mm)',
      faction: 'Astartes',
      baseId: 'round-60',
      heightM: 0.072,
      colorHex,
      silhouette: 'dreadnought',
    },
    {
      id: 'rhino-hull',
      name: 'Armoured Transport (Hull)',
      faction: 'Astartes',
      baseId: 'hull-rhino',
      heightM: 0.056,
      colorHex,
      silhouette: 'tank',
    },
    {
      id: 'monster-50',
      name: 'Bio-Monster (50mm)',
      faction: 'Xenos',
      baseId: 'round-50',
      heightM: 0.064,
      colorHex: '#a855f7',
      silhouette: 'monster',
    },
  ];
}

/**
 * Generates a realistic sample Warhammer 40k terrain + squad deployment scaled cleanly
 * for either the full 44x60" Strike Force cutting mat or the 10x7" Desk Test Mat.
 */
export function buildSampleSkirmish(
  preset: BoardPreset,
  siteId: string,
  colorHex: string,
  assets: UnitAssetMeta[],
): { terrain: TerrainPiece[]; units: PlacedUnit[] } {
  const cx = preset.playOffsetXM + preset.playWidthM * 0.5;
  const cy = preset.playOffsetYM + preset.playDepthM * 0.5;
  const isDesk = preset.id === 'desk-test-letter' || preset.id === 'desk-test-1tag-slam';

  const ruinBase = {
    id: `${siteId}-ruin-1`,
    siteId,
    name: 'Gothic Ruin Alpha',
    xM: cx - (isDesk ? 0.05 : 6 * INCH_TO_M),
    yM: cy + (isDesk ? 0.01 : 2 * INCH_TO_M),
    zM: 0,
    yawRad: 0.15,
    widthM: isDesk ? 0.075 : 6 * INCH_TO_M,
    depthM: isDesk ? 0.065 : 5 * INCH_TO_M,
    heightM: isDesk ? 0.068 : 5.5 * INCH_TO_M,
    kind: 'ruin-2story' as const,
  };

  const ruin1: TerrainPiece = {
    ...ruinBase,
    supportPlanes: computeProceduralSupportPlanes(ruinBase),
  };

  const crateBase = {
    id: `${siteId}-crates-1`,
    siteId,
    name: 'Supply Crates',
    xM: cx + (isDesk ? 0.055 : 8 * INCH_TO_M),
    yM: cy - (isDesk ? 0.018 : 5 * INCH_TO_M),
    zM: 0,
    yawRad: -0.4,
    widthM: isDesk ? 0.055 : 4.5 * INCH_TO_M,
    depthM: isDesk ? 0.032 : 2.5 * INCH_TO_M,
    heightM: isDesk ? 0.032 : 2.2 * INCH_TO_M,
    kind: 'crate-stack' as const,
  };

  const crates: TerrainPiece = {
    ...crateBase,
    supportPlanes: computeProceduralSupportPlanes(crateBase),
  };

  const marine = assets[0] ?? createDefaultArmyCatalog(colorHex)[0];
  const term = assets[1] ?? createDefaultArmyCatalog(colorHex)[1];
  const dread = assets[2] ?? createDefaultArmyCatalog(colorHex)[2];

  const floor2Z = ruin1.supportPlanes[0]?.zM ?? 0;
  const step = isDesk ? 0.036 : 1.7 * INCH_TO_M;

  const units: PlacedUnit[] = [
    // Elevated squad member standing on the 2nd floor of the gothic ruin!
    {
      id: `${siteId}-u-1`,
      siteId,
      assetId: marine.id,
      label: 'Intercessor Sniper (Floor 2)',
      xM: ruin1.xM,
      yM: ruin1.yM,
      zM: floor2Z,
      yawRad: 0.2,
      baseId: marine.baseId,
      heightM: marine.heightM,
      colorHex,
      silhouette: marine.silhouette,
      glbHash: marine.glbHash,
      confidence: 1,
    },
    {
      id: `${siteId}-u-2`,
      siteId,
      assetId: marine.id,
      label: 'Intercessor #1',
      xM: cx + step * 0.2,
      yM: cy - step * 0.3,
      zM: 0,
      yawRad: 0.6,
      baseId: marine.baseId,
      heightM: marine.heightM,
      colorHex,
      silhouette: marine.silhouette,
      glbHash: marine.glbHash,
      confidence: 1,
    },
    {
      id: `${siteId}-u-3`,
      siteId,
      assetId: term.id,
      label: 'Terminator Captain',
      xM: cx + step * 1.1,
      yM: cy + step * 0.4,
      zM: 0,
      yawRad: 0.9,
      baseId: term.baseId,
      heightM: term.heightM,
      colorHex,
      silhouette: term.silhouette,
      glbHash: term.glbHash,
      confidence: 1,
    },
    {
      id: `${siteId}-u-4`,
      siteId,
      assetId: dread.id,
      label: 'Dreadnought',
      xM: cx - (isDesk ? 0.01 : 2 * INCH_TO_M),
      yM: cy - (isDesk ? 0.045 : 7 * INCH_TO_M),
      zM: 0,
      yawRad: 1.2,
      baseId: dread.baseId,
      heightM: dread.heightM,
      colorHex,
      silhouette: dread.silhouette,
      glbHash: dread.glbHash,
      confidence: 1,
    },
  ];

  return { terrain: [ruin1, crates], units };
}
