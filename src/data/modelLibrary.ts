import { normalizeBaseRotationDeg, SiteState } from '../types/game';

/** Renames a unit asset in the library and propagates the new label to placed instances of that asset. */
export function renameUnitAsset(state: SiteState, assetId: string, newName: string): boolean {
  const trimmed = newName.trim();
  if (!trimmed) return false;
  const asset = state.assets.find((a) => a.id === assetId);
  if (!asset) return false;
  const oldName = asset.name;
  asset.name = trimmed;
  for (const unit of state.units) {
    if (unit.assetId === assetId && (unit.label === oldName || unit.label.startsWith(oldName))) {
      unit.label = trimmed;
    }
  }
  return true;
}

/**
 * Updates editable unit model fields (name, custom baseId, and base Z-rotation in degrees)
 * and propagates them to all placed instances of that unit on the local board.
 */
export function updateUnitAsset(
  state: SiteState,
  assetId: string,
  patch: { name?: string; baseId?: string; baseRotationDeg?: number },
): boolean {
  const asset = state.assets.find((a) => a.id === assetId);
  if (!asset) return false;

  const oldName = asset.name;
  if (patch.name !== undefined) {
    const trimmed = patch.name.trim();
    if (trimmed) asset.name = trimmed;
  }
  if (patch.baseId !== undefined) {
    asset.baseId = patch.baseId;
  }
  if (patch.baseRotationDeg !== undefined) {
    asset.baseRotationDeg = asset.baseId === 'none' ? 0 : normalizeBaseRotationDeg(patch.baseRotationDeg);
  } else if (asset.baseId === 'none') {
    asset.baseRotationDeg = 0;
  }

  for (const unit of state.units) {
    if (unit.assetId !== assetId) continue;
    if (patch.name !== undefined && asset.name !== oldName && (unit.label === oldName || unit.label.startsWith(oldName))) {
      unit.label = asset.name;
    }
    if (patch.baseId !== undefined) {
      unit.baseId = asset.baseId;
    }
    if (patch.baseRotationDeg !== undefined || asset.baseId === 'none') {
      unit.baseRotationDeg = asset.baseRotationDeg ?? 0;
    }
  }
  return true;
}

/**
 * Deletes a unit asset and all placed board instances referencing it.
 * Returns any now-unreferenced `glbHash` so the caller can reclaim IndexedDB / GPU cache storage.
 */
export function deleteUnitAsset(state: SiteState, assetId: string): { removed: boolean; orphanedGlbHash?: string } {
  const idx = state.assets.findIndex((a) => a.id === assetId);
  if (idx === -1) return { removed: false };

  const [removed] = state.assets.splice(idx, 1);
  state.units = state.units.filter((u) => u.assetId !== assetId);

  const hash = removed.glbHash;
  if (hash && !isGlbHashReferenced(state, hash)) {
    return { removed: true, orphanedGlbHash: hash };
  }
  return { removed: true };
}

/** Renames a local static terrain piece. */
export function renameTerrainPiece(state: SiteState, terrainId: string, newName: string): boolean {
  const trimmed = newName.trim();
  if (!trimmed) return false;
  const piece = state.terrain.find((t) => t.id === terrainId);
  if (!piece) return false;
  piece.name = trimmed;
  return true;
}

/**
 * Removes a single placed unit instance from the board while keeping its asset template in the library.
 */
export function removePlacedUnit(state: SiteState, unitId: string): boolean {
  const before = state.units.length;
  state.units = state.units.filter((u) => u.id !== unitId);
  return state.units.length !== before;
}

/**
 * Removes a placed unit or terrain piece from the board and returns any orphaned GLB hash.
 */
export function removeBoardPiece(
  state: SiteState,
  target: { kind: 'unit' | 'terrain'; id: string },
): { removed: boolean; orphanedGlbHash?: string } {
  if (target.kind === 'unit') {
    return { removed: removePlacedUnit(state, target.id) };
  }
  return deleteTerrainPiece(state, target.id);
}

/**
 * Deletes a local static terrain piece and returns any now-unreferenced `glbHash`.
 */
export function deleteTerrainPiece(state: SiteState, terrainId: string): { removed: boolean; orphanedGlbHash?: string } {
  const idx = state.terrain.findIndex((t) => t.id === terrainId);
  if (idx === -1) return { removed: false };

  const [removed] = state.terrain.splice(idx, 1);
  const hash = removed.glbHash;
  if (hash && !isGlbHashReferenced(state, hash)) {
    return { removed: true, orphanedGlbHash: hash };
  }
  return { removed: true };
}

function isGlbHashReferenced(state: SiteState, hash: string): boolean {
  return (
    state.assets.some((a) => a.glbHash === hash) ||
    state.terrain.some((t) => t.glbHash === hash) ||
    state.units.some((u) => u.glbHash === hash)
  );
}
