import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { GLTFGaussianSplatLoaderExtension } from 'three/examples/jsm/loaders/GLTFGaussianSplatLoaderExtension.js';
import { GaussianSplat } from 'three/examples/jsm/objects/GaussianSplat.js';
import { createGaussianSplatGeometry, GaussianSplatSphericalHarmonics } from 'three/examples/jsm/utils/GaussianSplatUtils.js';
import { TAG36H11_BLACK_CELLS, TAG36H11_TOTAL_CELLS } from '../board/apriltag36h11';
import { computeTagDimensionSegments, getBoardOriginOffset } from '../board/boardConfig';
import { normalizeGlbArrayBuffer } from '../storage/localStore';
import {
  BoardPreset,
  ColorSignature,
  getBaseSpec,
  getEffectiveFootprintM,
  INCH_TO_M,
  PlacedUnit,
  SupportPlane,
  TerrainPiece,
  UnitAssetMeta,
} from '../types/game';

const gltfLoader = new GLTFLoader();
gltfLoader.register((parser) => new GLTFGaussianSplatLoaderExtension(parser));

export function isGaussianSplatNode(obj: THREE.Object3D): obj is THREE.Object3D & GaussianSplat {
  return Boolean((obj as unknown as { isGaussianSplat?: boolean }).isGaussianSplat);
}

const _splatInvMat = new THREE.Matrix4();
const _splatRay = new THREE.Ray();
const _splatSphere = new THREE.Sphere();
const _splatHitLocal = new THREE.Vector3();

/**
 * Populates cached bounding volumes on a GaussianSplat and replaces the per-splat O(N) CPU raycast
 * with an O(1) oriented bounding-box test so tapping/picking scales to dozens of splat models.
 */
export function installFastSplatBoundsAndRaycast(splat: THREE.Object3D & GaussianSplat): void {
  const geo = splat.splatGeometry;
  if (geo) {
    if (!geo.boundingBox) geo.computeBoundingBox();
    if (!geo.boundingSphere) geo.computeBoundingSphere();
    if (!splat.boundingBox && geo.boundingBox) {
      splat.boundingBox = geo.boundingBox.clone().expandByScalar(0.002);
    }
    if (!splat.boundingSphere && geo.boundingSphere) {
      splat.boundingSphere = geo.boundingSphere.clone();
      splat.boundingSphere.radius += 0.002;
    }
  }
  if (!splat.boundingBox) splat.computeBoundingBox();
  if (!splat.boundingSphere) splat.computeBoundingSphere();
  splat.frustumCulled = true;

  splat.raycast = (raycaster: THREE.Raycaster, intersects: THREE.Intersection[]) => {
    const matrixWorld = splat.matrixWorld;
    if (splat.boundingSphere) {
      _splatSphere.copy(splat.boundingSphere).applyMatrix4(matrixWorld);
      if (!raycaster.ray.intersectsSphere(_splatSphere)) return;
    }
    if (!splat.boundingBox) return;
    _splatInvMat.copy(matrixWorld).invert();
    _splatRay.copy(raycaster.ray).applyMatrix4(_splatInvMat);
    const hit = _splatRay.intersectBox(splat.boundingBox, _splatHitLocal);
    if (!hit) return;
    const worldPoint = hit.clone().applyMatrix4(matrixWorld);
    const distance = raycaster.ray.origin.distanceTo(worldPoint);
    if (distance < raycaster.near || distance > raycaster.far) return;
    intersects.push({ distance, point: worldPoint, object: splat });
  };
}

function cloneGaussianSplatNode(
  src: THREE.Object3D & GaussianSplat,
  mode: OcclusionRenderMode,
  fallbackMat: THREE.Material,
): THREE.Object3D {
  if (mode === 'occlude') {
    if (!src.boundingBox) {
      if (src.splatGeometry?.boundingBox) src.boundingBox = src.splatGeometry.boundingBox.clone();
      else src.computeBoundingBox();
    }
    const box = src.boundingBox ?? new THREE.Box3(new THREE.Vector3(-0.015, -0.015, 0), new THREE.Vector3(0.015, 0.015, 0.04));
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);
    const proxy = new THREE.Mesh(
      new THREE.BoxGeometry(Math.max(0.008, size.x * 0.8), Math.max(0.008, size.y * 0.8), Math.max(0.01, size.z * 0.92)),
      fallbackMat,
    );
    proxy.position.copy(src.position).add(center.applyQuaternion(src.quaternion).multiply(src.scale));
    proxy.rotation.copy(src.rotation);
    proxy.renderOrder = src.renderOrder;
    return proxy;
  }

  let splatGeo = src.splatGeometry;
  if (mode === 'ghost') {
    const pos = src.splatGeometry.getAttribute('position') as THREE.BufferAttribute;
    const cov = src.splatGeometry.getAttribute('covariance') as THREE.BufferAttribute;
    const col = src.splatGeometry.getAttribute('color') as THREE.BufferAttribute;
    const srcCol = col.array as Uint8ClampedArray | Uint8Array;
    const faded = new Uint8ClampedArray(srcCol.length);
    for (let i = 0; i < faded.length; i += 4) {
      faded[i] = srcCol[i];
      faded[i + 1] = srcCol[i + 1];
      faded[i + 2] = srcCol[i + 2];
      faded[i + 3] = Math.round(srcCol[i + 3] * 0.35);
    }
    const sh: GaussianSplatSphericalHarmonics = {};
    const sh1 = src.splatGeometry.getAttribute('sphericalHarmonics1')?.array as Uint32Array | undefined;
    const sh2 = src.splatGeometry.getAttribute('sphericalHarmonics2')?.array as Uint32Array | undefined;
    const sh3 = src.splatGeometry.getAttribute('sphericalHarmonics3')?.array as Uint32Array | undefined;
    if (sh1) sh.sh1 = sh1;
    if (sh2) sh.sh2 = sh2;
    if (sh3) sh.sh3 = sh3;
    splatGeo = createGaussianSplatGeometry(
      pos.array as Float32Array,
      cov.array as Float32Array,
      faded,
      sh,
    );
    if (src.splatGeometry.boundingBox) splatGeo.boundingBox = src.splatGeometry.boundingBox.clone();
    if (src.splatGeometry.boundingSphere) splatGeo.boundingSphere = src.splatGeometry.boundingSphere.clone();
  }

  const cloned = new GaussianSplat(splatGeo, { autoSort: src.autoSort }) as unknown as THREE.Object3D & GaussianSplat;
  cloned.name = src.name;
  cloned.position.copy(src.position);
  cloned.rotation.copy(src.rotation);
  cloned.scale.copy(src.scale);
  cloned.userData = { ...src.userData };
  if (mode === 'ghost') cloned.userData.__ownsSplatGeometry = true;
  installFastSplatBoundsAndRaycast(cloned);
  return cloned;
}

/**
 * Safely clones cached board GLB subtrees containing standard `Mesh` and/or `GaussianSplat` nodes.
 */
export function cloneBoardObjectHierarchy(
  src: THREE.Object3D,
  mode: OcclusionRenderMode,
  overrideMat: THREE.Material,
): THREE.Object3D {
  if (isGaussianSplatNode(src)) {
    return cloneGaussianSplatNode(src, mode, overrideMat);
  }
  const copy = src.clone(false);
  if (mode !== 'solid' && (copy as THREE.Mesh).isMesh) {
    (copy as THREE.Mesh).material = overrideMat;
  }
  for (const child of src.children) {
    copy.add(cloneBoardObjectHierarchy(child, mode, overrideMat));
  }
  return copy;
}

/**
 * Builds the cutting mat mesh (Z = 0) with 1-inch grid lines, 44x60" battlefield boundary,
 * and crisp tag36h11 textures at exact calibrated locations (used in Orbit/Virtual view).
 */
export function createCuttingMatGroup(preset: BoardPreset): THREE.Group {
  const group = new THREE.Group();
  group.name = 'cutting-mat';

  const canvas = document.createElement('canvas');
  const isDesk = preset.id === 'letter-8.5x11';
  const pxPerInch = isDesk ? 130 : 36;
  const wIn = preset.matWidthM / INCH_TO_M;
  const hIn = preset.matDepthM / INCH_TO_M;
  canvas.width = Math.min(4096, Math.round(wIn * pxPerInch));
  canvas.height = Math.min(4096, Math.round(hIn * pxPerInch));

  const ctx = canvas.getContext('2d');
  if (ctx) {
    const sx = canvas.width / preset.matWidthM;
    const sy = canvas.height / preset.matDepthM;

    ctx.fillStyle = '#15181d';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // 1-inch grid lines.
    ctx.strokeStyle = 'rgba(220, 228, 240, 0.24)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= preset.matWidthM + 1e-4; x += preset.gridStepM) {
      const px = x * sx;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, canvas.height);
      ctx.stroke();
    }
    for (let y = 0; y <= preset.matDepthM + 1e-4; y += preset.gridStepM) {
      const py = canvas.height - y * sy;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(canvas.width, py);
      ctx.stroke();
    }

    // Major 5-inch lines.
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.42)';
    ctx.lineWidth = 1.5;
    for (let x = 0; x <= preset.matWidthM + 1e-4; x += preset.gridStepM * 5) {
      const px = x * sx;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, canvas.height);
      ctx.stroke();
    }
    for (let y = 0; y <= preset.matDepthM + 1e-4; y += preset.gridStepM * 5) {
      const py = canvas.height - y * sy;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(canvas.width, py);
      ctx.stroke();
    }

    // Playable battlefield rectangle highlight.
    const rx = preset.playOffsetXM * sx;
    const ry = canvas.height - (preset.playOffsetYM + preset.playDepthM) * sy;
    const rw = preset.playWidthM * sx;
    const rh = preset.playDepthM * sy;
    ctx.strokeStyle = 'rgba(245, 180, 65, 0.85)';
    ctx.lineWidth = Math.max(2, sx * 0.004);
    ctx.strokeRect(rx, ry, rw, rh);

    // Draw crisp center-to-center millimeter measurement lines between tags (or from origin for 1-tag SLAM).
    const dimSegments = computeTagDimensionSegments(preset);
    for (const seg of dimSegments) {
      const x1 = seg.x1M * sx;
      const y1 = canvas.height - seg.y1M * sy;
      const x2 = seg.x2M * sx;
      const y2 = canvas.height - seg.y2M * sy;
      const mx = (x1 + x2) * 0.5;
      const my = (y1 + y2) * 0.5;
      const angle = Math.atan2(y2 - y1, x2 - x1);

      ctx.save();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.92)';
      ctx.lineWidth = Math.max(2, sx * 0.0025);
      ctx.setLineDash([Math.max(6, sx * 0.008), Math.max(4, sx * 0.005)]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);

      // End-tick markers perpendicular to the dimension line.
      const tick = Math.max(6, sx * 0.009);
      const nx = -Math.sin(angle) * tick;
      const ny = Math.cos(angle) * tick;
      ctx.beginPath();
      ctx.moveTo(x1 - nx, y1 - ny);
      ctx.lineTo(x1 + nx, y1 + ny);
      ctx.moveTo(x2 - nx, y2 - ny);
      ctx.lineTo(x2 + nx, y2 + ny);
      ctx.stroke();

      // Readable pill label right on the dimension segment.
      const fontSize = Math.max(15, Math.round(sx * (isDesk ? 0.0075 : 0.017)));
      ctx.font = `700 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const textW = ctx.measureText(seg.label).width;
      const padX = fontSize * 0.45;
      const pillH = fontSize * 1.45;

      ctx.translate(mx, my);
      // Keep text upright when segment runs vertically.
      let textAngle = angle;
      if (textAngle > Math.PI / 2) textAngle -= Math.PI;
      if (textAngle < -Math.PI / 2) textAngle += Math.PI;
      ctx.rotate(textAngle);

      ctx.fillStyle = 'rgba(11, 15, 23, 0.92)';
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
      ctx.lineWidth = Math.max(1.5, fontSize * 0.08);
      ctx.beginPath();
      ctx.roundRect(-(textW / 2 + padX), -pillH / 2, textW + padX * 2, pillH, pillH * 0.35);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#7dd3fc';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(seg.label, 0, 1);
      ctx.restore();
    }

    // Draw oriented Tag Placement Badges (bold #ID + TOP arrow + mm size) instead of raw barcode pixels
    // so players can easily align and tape physical markers in the exact orientation.
    for (const tag of preset.tags) {
      const cellM = tag.blackSizeM / TAG36H11_BLACK_CELLS;
      const totalM = cellM * TAG36H11_TOTAL_CELLS;
      const cxPx = tag.xM * sx;
      const cyPx = canvas.height - tag.yM * sy;
      const blackW = tag.blackSizeM * sx;
      const totalW = totalM * sx;

      ctx.save();
      ctx.translate(cxPx, cyPx);
      // Board yawRad is CCW around +Z; canvas Y is inverted, so rotate by -yawRad.
      ctx.rotate(-tag.yawRad);

      // Dashed white quiet-zone footprint.
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
      ctx.lineWidth = Math.max(1.5, blackW * 0.03);
      ctx.setLineDash([Math.max(4, blackW * 0.08), Math.max(3, blackW * 0.06)]);
      ctx.strokeRect(-totalW / 2, -totalW / 2, totalW, totalW);
      ctx.setLineDash([]);

      // Solid placement badge for the exact black-square footprint.
      ctx.fillStyle = 'rgba(15, 23, 42, 0.96)';
      ctx.strokeStyle = '#f5b441';
      ctx.lineWidth = Math.max(2.5, blackW * 0.055);
      ctx.fillRect(-blackW / 2, -blackW / 2, blackW, blackW);
      ctx.strokeRect(-blackW / 2, -blackW / 2, blackW, blackW);

      // Prominent golden TOP orientation arrow pointing along tag +Y (canvas -Y).
      const arrowH = blackW * 0.22;
      const arrowW = blackW * 0.34;
      const arrowTop = -blackW * 0.44;
      ctx.fillStyle = '#f5b441';
      ctx.beginPath();
      ctx.moveTo(0, arrowTop);
      ctx.lineTo(-arrowW / 2, arrowTop + arrowH);
      ctx.lineTo(arrowW / 2, arrowTop + arrowH);
      ctx.closePath();
      ctx.fill();

      // Oriented Tag ID number right in the center.
      const idFont = Math.max(14, Math.round(blackW * 0.38));
      ctx.font = `800 ${idFont}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(`#${tag.id}`, 0, blackW * 0.06);

      // Physical black-square size in mm at bottom edge of badge.
      const subFont = Math.max(10, Math.round(blackW * 0.17));
      ctx.font = `700 ${subFont}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.fillStyle = '#fcd34d';
      ctx.fillText(`${Math.round(tag.blackSizeM * 1000)}mm`, 0, blackW * 0.36);

      ctx.restore();
    }

    // Crisp battlefield origin crosshair at center (0, 0) in 3D space.
    const originInCtx = getBoardOriginOffset(preset);
    const oxPx = originInCtx.xM * sx;
    const oyPx = canvas.height - originInCtx.yM * sy;
    const arm = Math.max(16, sx * 0.04);
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
    ctx.lineWidth = Math.max(2, sx * 0.003);
    ctx.beginPath();
    ctx.moveTo(oxPx - arm, oyPx);
    ctx.lineTo(oxPx + arm, oyPx);
    ctx.moveTo(oxPx, oyPx - arm);
    ctx.lineTo(oxPx, oyPx + arm);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(oxPx, oyPx, Math.max(6, sx * 0.012), 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  const origin = getBoardOriginOffset(preset);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;

  const geo = new THREE.PlaneGeometry(preset.matWidthM, preset.matDepthM);
  const mat = new THREE.MeshStandardMaterial({
    map: tex,
    roughness: 0.85,
    metalness: 0.05,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(preset.matWidthM / 2 - origin.xM, preset.matDepthM / 2 - origin.yM, -0.0004);
  mesh.receiveShadow = true;
  mesh.name = 'cutting-mat-surface';
  group.add(mesh);

  return group;
}

/** Creates an AR-safe translucent grid overlay (play area + 1" perimeter ticks) centered at (0, 0, 0). */
export function createArPlayAreaGuide(preset: BoardPreset): THREE.Group {
  const group = new THREE.Group();
  group.name = 'ar-play-guide';

  const origin = getBoardOriginOffset(preset);
  const x0 = preset.playOffsetXM - origin.xM;
  const y0 = preset.playOffsetYM - origin.yM;
  const x1 = x0 + preset.playWidthM;
  const y1 = y0 + preset.playDepthM;

  const pts = [
    new THREE.Vector3(x0, y0, 0.001),
    new THREE.Vector3(x1, y0, 0.001),
    new THREE.Vector3(x1, y1, 0.001),
    new THREE.Vector3(x0, y1, 0.001),
    new THREE.Vector3(x0, y0, 0.001),
  ];
  const borderGeo = new THREE.BufferGeometry().setFromPoints(pts);
  const borderMat = new THREE.LineBasicMaterial({ color: 0xf5b441, transparent: true, opacity: 0.85 });
  group.add(new THREE.Line(borderGeo, borderMat));

  // If player is using a compact calibration board (< 60x44"), show the shared Strike Force arena boundary around (0, 0).
  const sfHalfW = 30 * INCH_TO_M;
  const sfHalfD = 22 * INCH_TO_M;
  if (preset.playWidthM < sfHalfW * 2 - 0.01 || preset.playDepthM < sfHalfD * 2 - 0.01) {
    const outerGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-sfHalfW, -sfHalfD, 0.0008),
      new THREE.Vector3(sfHalfW, -sfHalfD, 0.0008),
      new THREE.Vector3(sfHalfW, sfHalfD, 0.0008),
      new THREE.Vector3(-sfHalfW, sfHalfD, 0.0008),
      new THREE.Vector3(-sfHalfW, -sfHalfD, 0.0008),
    ]);
    const outerMat = new THREE.LineDashedMaterial({
      color: 0x38bdf8,
      dashSize: 0.04,
      gapSize: 0.03,
      transparent: true,
      opacity: 0.45,
    });
    const outerLine = new THREE.Line(outerGeo, outerMat);
    outerLine.computeLineDistances();
    group.add(outerLine);
  }

  // Centerline for deployment reference passing through shared battlefield origin (0, 0).
  const spanX0 = Math.min(x0, -sfHalfW);
  const spanX1 = Math.max(x1, sfHalfW);
  const spanY0 = Math.min(y0, -sfHalfD);
  const spanY1 = Math.max(y1, sfHalfD);
  const crossGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, preset.playWidthM < 0.4 ? y0 : spanY0, 0.001),
    new THREE.Vector3(0, preset.playWidthM < 0.4 ? y1 : spanY1, 0.001),
    new THREE.Vector3(preset.playWidthM < 0.4 ? x0 : spanX0, 0, 0.001),
    new THREE.Vector3(preset.playWidthM < 0.4 ? x1 : spanX1, 0, 0.001),
  ]);
  const crossMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.35 });
  group.add(new THREE.LineSegments(crossGeo, crossMat));

  return group;
}

export type OcclusionRenderMode = 'solid' | 'occlude' | 'ghost';

/** Builds a procedural 40k terrain piece (or wraps a loaded GLB) in board Z-up coordinates. */
export function createTerrainObject(
  piece: TerrainPiece,
  siteColorHex: string,
  mode: OcclusionRenderMode,
  customGlbScene?: THREE.Object3D | null,
): THREE.Group {
  const root = new THREE.Group();
  root.position.set(piece.xM, piece.yM, piece.zM);
  root.rotation.set(0, 0, piece.yawRad);
  root.userData = { terrainId: piece.id, siteId: piece.siteId, kind: 'terrain' };

  const mat = makeTerrainMaterial(siteColorHex, mode);

  if (customGlbScene) {
    const clone = cloneBoardObjectHierarchy(customGlbScene, mode, mat);
    if (mode === 'occlude') {
      clone.renderOrder = -10;
    }
    root.add(clone);
    return root;
  }

  const w = piece.widthM;
  const d = piece.depthM;
  const h = piece.heightM;
  const wallT = 0.012;

  const addBox = (bw: number, bd: number, bh: number, cx: number, cy: number, cz: number) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(bw, bd, bh), mat);
    mesh.position.set(cx, cy, cz);
    mesh.castShadow = mode === 'solid';
    mesh.receiveShadow = mode === 'solid';
    if (mode === 'occlude') mesh.renderOrder = -10;
    root.add(mesh);
  };

  if (piece.kind === 'ruin-2story' || piece.kind === 'ruin-1story') {
    const floor2Z = piece.kind === 'ruin-2story' ? h * 0.55 : h * 0.88;
    // Base footprint slab.
    addBox(w, d, 0.004, 0, 0, 0.002);
    // L-shaped gothic walls along -X and +Y edges.
    addBox(wallT, d, h, -w / 2 + wallT / 2, 0, h / 2);
    addBox(w, wallT, h, 0, d / 2 - wallT / 2, h / 2);
    // Elevated floor deck (walkable 2nd story in 40k).
    addBox(w * 0.72, d * 0.68, 0.008, -w * 0.12, d * 0.14, floor2Z);
    // Battlement merlons along top edges.
    const merlonCount = 4;
    for (let i = 0; i < merlonCount; i++) {
      const t = -0.36 + (0.72 * i) / (merlonCount - 1);
      addBox(0.022, wallT * 1.15, 0.018, t * w, d / 2 - wallT / 2, h + 0.009);
    }
  } else if (piece.kind === 'crate-stack') {
    addBox(w, d, h * 0.6, 0, 0, h * 0.3);
    addBox(w * 0.65, d * 0.7, h * 0.4, -w * 0.1, 0, h * 0.8);
  } else {
    // Crater rim ring.
    const ringGeo = new THREE.TorusGeometry(Math.min(w, d) * 0.42, h * 0.5, 10, 24);
    const ring = new THREE.Mesh(ringGeo, mat);
    ring.position.set(0, 0, h * 0.25);
    ring.scale.set(1, d / w, 0.6);
    if (mode === 'occlude') ring.renderOrder = -10;
    root.add(ring);
  }

  return root;
}

function makeTerrainMaterial(siteColorHex: string, mode: OcclusionRenderMode): THREE.Material {
  if (mode === 'occlude') {
    return new THREE.MeshBasicMaterial({
      colorWrite: false,
      depthWrite: true,
    });
  }
  if (mode === 'ghost') {
    return new THREE.MeshStandardMaterial({
      color: new THREE.Color(siteColorHex),
      transparent: true,
      opacity: 0.22,
      wireframe: false,
      roughness: 0.8,
      depthWrite: false,
    });
  }
  const base = new THREE.Color('#647080').lerp(new THREE.Color(siteColorHex), 0.22);
  return new THREE.MeshStandardMaterial({
    color: base,
    roughness: 0.88,
    metalness: 0.12,
  });
}

/** Computes default walkable support planes for a procedural terrain piece in board coordinates. */
export function computeProceduralSupportPlanes(piece: Omit<TerrainPiece, 'supportPlanes'>): SupportPlane[] {
  if (piece.kind === 'ruin-2story') {
    const floorZ = piece.heightM * 0.55 + 0.004;
    const hw = piece.widthM * 0.36;
    const hd = piece.depthM * 0.34;
    return [
      {
        id: `${piece.id}-floor2`,
        zM: piece.zM + floorZ,
        minXM: piece.xM - hw,
        maxXM: piece.xM + hw,
        minYM: piece.yM - hd,
        maxYM: piece.yM + hd,
        label: `${piece.name} Floor 2`,
      },
    ];
  }
  if (piece.kind === 'crate-stack') {
    return [
      {
        id: `${piece.id}-top`,
        zM: piece.zM + piece.heightM,
        minXM: piece.xM - piece.widthM * 0.32,
        maxXM: piece.xM + piece.widthM * 0.32,
        minYM: piece.yM - piece.depthM * 0.35,
        maxYM: piece.yM + piece.depthM * 0.35,
        label: `${piece.name} Top`,
      },
    ];
  }
  return [];
}

/**
 * Builds a Warhammer 40k miniature visual (exact Citadel base + custom GLB or crisp silhouette)
 * plus optional 1" engagement ring & 2" coherency ring.
 */
export function createUnitObject(
  unit: PlacedUnit,
  mode: OcclusionRenderMode,
  showEngagementRing: boolean,
  showCoherencyRing: boolean,
  customGlbScene?: THREE.Object3D | null,
): THREE.Group {
  const root = new THREE.Group();
  root.position.set(unit.xM, unit.yM, unit.zM);
  root.rotation.set(0, 0, unit.yawRad);
  root.userData = { unitId: unit.id, siteId: unit.siteId, kind: 'unit' };

  const base = getBaseSpec(unit.baseId, unit.baseRotationDeg ?? 0);
  const footprint = getEffectiveFootprintM(unit);
  const hasBase = base.shape !== 'none' && base.widthM > 0 && base.depthM > 0;
  const baseHeight = hasBase ? 0.0035 : 0;
  const baseYawRad = ((unit.baseRotationDeg ?? base.rotationDeg ?? 0) * Math.PI) / 180;

  const baseMat =
    mode === 'occlude'
      ? new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true })
      : new THREE.MeshStandardMaterial({
          color: 0x262c38,
          roughness: 0.72,
          metalness: 0.18,
          transparent: mode === 'ghost',
          opacity: mode === 'ghost' ? 0.35 : 1,
        });

  const bodyMat =
    mode === 'occlude'
      ? new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true })
      : new THREE.MeshStandardMaterial({
          color: new THREE.Color(unit.colorHex),
          roughness: 0.45,
          metalness: 0.28,
          transparent: mode === 'ghost',
          opacity: mode === 'ghost' ? 0.35 : 1,
        });

  // 1. Optional base disc / ellipse / hull footprint (omitted completely when shape === 'none').
  if (hasBase) {
    const baseGroup = new THREE.Group();
    baseGroup.name = 'unit-base';
    baseGroup.rotation.z = baseYawRad;

    if (base.shape === 'hull') {
      const hullBase = new THREE.Mesh(
        new THREE.BoxGeometry(base.widthM, base.depthM, baseHeight),
        baseMat,
      );
      hullBase.position.set(0, 0, baseHeight / 2);
      if (mode === 'occlude') hullBase.renderOrder = -9;
      baseGroup.add(hullBase);
    } else {
      const radiusX = base.widthM * 0.5;
      const aspectY = base.depthM / Math.max(1e-6, base.widthM);
      const cyl = new THREE.Mesh(
        new THREE.CylinderGeometry(radiusX, radiusX + 0.001, baseHeight, 36),
        baseMat,
      );
      cyl.rotation.x = Math.PI / 2;
      cyl.scale.set(1, 1, aspectY);
      cyl.position.set(0, 0, baseHeight / 2);
      if (mode === 'occlude') cyl.renderOrder = -9;
      baseGroup.add(cyl);

      // Subtle rim edge highlight so custom circle/ellipse shape & rotation are clear even on dark mats.
      if (mode !== 'occlude') {
        const rimPts: THREE.Vector3[] = [];
        const segs = 40;
        for (let i = 0; i <= segs; i++) {
          const th = (2 * Math.PI * i) / segs;
          rimPts.push(
            new THREE.Vector3(
              Math.cos(th) * (base.widthM * 0.5),
              Math.sin(th) * (base.depthM * 0.5),
              baseHeight + 0.0003,
            ),
          );
        }
        const rimLine = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(rimPts),
          new THREE.LineBasicMaterial({
            color: 0x94a3b8,
            transparent: true,
            opacity: mode === 'ghost' ? 0.35 : 0.72,
          }),
        );
        baseGroup.add(rimLine);
      }
    }

    // Crisp base-facing arrow along the rotated base's +X axis (visible when not purely occluding).
    if (mode !== 'occlude') {
      const rimRadius = Math.max(base.widthM, base.depthM) * 0.5;
      const arrowGeo = new THREE.ConeGeometry(Math.min(0.005, rimRadius * 0.24), Math.min(0.011, rimRadius * 0.5), 3);
      const arrow = new THREE.Mesh(
        arrowGeo,
        new THREE.MeshBasicMaterial({ color: 0xf8fafc }),
      );
      arrow.rotation.z = -Math.PI / 2;
      arrow.position.set(base.widthM * 0.5 + 0.005, 0, baseHeight);
      baseGroup.add(arrow);
    }

    root.add(baseGroup);
  }

  // 2. Miniature body (either custom GLB scan/splat or stylized 40k silhouette).
  if (customGlbScene) {
    const clone = cloneBoardObjectHierarchy(customGlbScene, mode, bodyMat);
    clone.position.z += baseHeight;
    if (mode === 'occlude') clone.renderOrder = -9;
    root.add(clone);
  } else {
    addProceduralSilhouette(
      root,
      unit.silhouette,
      unit.heightM,
      footprint.widthM,
      footprint.depthM,
      baseHeight,
      bodyMat,
      mode === 'occlude',
    );
  }

  // 3. Optional Warhammer 40k gameplay rings (1" Engagement Range, 2" Unit Coherency).
  if (mode !== 'occlude' && showEngagementRing) {
    const rOuter = Math.max(footprint.widthM, footprint.depthM) * 0.5 + INCH_TO_M;
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(rOuter - 0.0018, rOuter, 40),
      new THREE.MeshBasicMaterial({ color: 0xef4444, side: THREE.DoubleSide, transparent: true, opacity: 0.72 }),
    );
    ring.userData.ignorePick = true;
    ring.position.z = 0.0012;
    root.add(ring);
  }

  if (mode !== 'occlude' && showCoherencyRing) {
    const rOuter = Math.max(footprint.widthM, footprint.depthM) * 0.5 + 2 * INCH_TO_M;
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(rOuter - 0.0016, rOuter, 48),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.45 }),
    );
    ring.userData.ignorePick = true;
    ring.position.z = 0.0008;
    root.add(ring);
  }

  return root;
}

function addProceduralSilhouette(
  root: THREE.Group,
  kind: UnitAssetMeta['silhouette'],
  heightM: number,
  baseW: number,
  baseD: number,
  z0: number,
  mat: THREE.Material,
  occlude: boolean,
): void {
  const h = Math.max(0.02, heightM - z0);
  const addPart = (geo: THREE.BufferGeometry, x: number, y: number, z: number, rx = 0, ry = 0, rz = 0) => {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x, y, z0 + z);
    m.rotation.set(rx, ry, rz);
    m.castShadow = !occlude;
    m.receiveShadow = !occlude;
    if (occlude) m.renderOrder = -9;
    root.add(m);
  };

  if (kind === 'tank') {
    addPart(new THREE.BoxGeometry(baseW * 0.96, baseD * 0.92, h * 0.52), 0, 0, h * 0.26);
    addPart(new THREE.BoxGeometry(baseW * 0.48, baseD * 0.56, h * 0.34), -baseW * 0.05, 0, h * 0.68);
    // Main gun barrel pointing along +X.
    addPart(new THREE.CylinderGeometry(h * 0.06, h * 0.07, baseW * 0.55, 10), baseW * 0.38, 0, h * 0.72, 0, 0, Math.PI / 2);
    return;
  }

  if (kind === 'dreadnought') {
    const w = Math.min(baseW, baseD) * 0.72;
    addPart(new THREE.BoxGeometry(w * 0.75, w * 0.9, h * 0.48), 0, 0, h * 0.64);
    addPart(new THREE.BoxGeometry(w * 0.3, w * 0.28, h * 0.42), 0, -w * 0.28, h * 0.21);
    addPart(new THREE.BoxGeometry(w * 0.3, w * 0.28, h * 0.42), 0, w * 0.28, h * 0.21);
    // Heavy weapon arm facing +X.
    addPart(new THREE.CylinderGeometry(w * 0.1, w * 0.12, w * 0.85, 10), w * 0.45, -w * 0.5, h * 0.62, 0, 0, Math.PI / 2);
    addPart(new THREE.BoxGeometry(w * 0.45, w * 0.28, h * 0.26), w * 0.28, w * 0.5, h * 0.58);
    return;
  }

  if (kind === 'monster') {
    const r = Math.min(baseW, baseD) * 0.32;
    addPart(new THREE.CapsuleGeometry(r * 0.75, h * 0.42, 6, 12), 0, 0, h * 0.45, Math.PI / 2, 0, 0);
    addPart(new THREE.SphereGeometry(r * 0.55, 12, 10), r * 0.5, 0, h * 0.82);
    addPart(new THREE.ConeGeometry(r * 0.45, h * 0.48, 8), -r * 0.3, -r * 0.6, h * 0.72, -0.5, 0, 0);
    addPart(new THREE.ConeGeometry(r * 0.45, h * 0.48, 8), -r * 0.3, r * 0.6, h * 0.72, 0.5, 0, 0);
    return;
  }

  // Infantry (marine / terminator): armored torso, pauldrons, head, and weapon pointing +X.
  const scaleW = kind === 'terminator' ? 0.56 : 0.44;
  const torsoW = baseW * scaleW;
  // Legs
  addPart(new THREE.CylinderGeometry(torsoW * 0.22, torsoW * 0.26, h * 0.42, 8), 0, -torsoW * 0.28, h * 0.21, Math.PI / 2);
  addPart(new THREE.CylinderGeometry(torsoW * 0.22, torsoW * 0.26, h * 0.42, 8), 0, torsoW * 0.28, h * 0.21, Math.PI / 2);
  // Torso + backpack
  addPart(new THREE.BoxGeometry(torsoW * 0.78, torsoW * 0.95, h * 0.36), 0, 0, h * 0.58);
  addPart(new THREE.BoxGeometry(torsoW * 0.45, torsoW * 0.72, h * 0.28), -torsoW * 0.48, 0, h * 0.62);
  // Pauldrons
  addPart(new THREE.SphereGeometry(torsoW * 0.34, 10, 8), 0, -torsoW * 0.58, h * 0.68);
  addPart(new THREE.SphereGeometry(torsoW * 0.34, 10, 8), 0, torsoW * 0.58, h * 0.68);
  // Helmet
  addPart(new THREE.SphereGeometry(torsoW * 0.3, 10, 8), torsoW * 0.05, 0, h * 0.87);
  // Bolter/weapon facing +X
  addPart(new THREE.BoxGeometry(torsoW * 1.15, torsoW * 0.22, h * 0.14), torsoW * 0.68, -torsoW * 0.2, h * 0.58);
}

/**
 * Parses a GLB ArrayBuffer into a normalized Three.js Group aligned to Board Z-up coordinates:
 * - Converts standard glTF Y-up -> Board Z-up (+90 deg around X)
 * - Centers X/Y at origin and places lowest vertex cleanly at Z = 0
 * - Optionally scales to match `targetHeightM` if provided.
 */
/**
 * Computes tight board-space bounds for an imported GLB scene.
 * For `GaussianSplat` nodes, uses opaque splat centers directly instead of Three.js's
 * `GaussianSplat.computeBoundingBox()`, which pads every splat isotropically by `±2 * maxScale`
 * (~4-5 mm) and would otherwise float scanned miniatures off the board and shrink them under
 * `targetHeightM` scaling.
 */
function computeTightBoardObjectBounds(root: THREE.Object3D): THREE.Box3 {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3();
  const pt = new THREE.Vector3();
  const meshBox = new THREE.Box3();

  root.traverse((obj) => {
    if (isGaussianSplatNode(obj)) {
      const posAttr = obj.splatGeometry?.getAttribute('position') as THREE.BufferAttribute | undefined;
      if (!posAttr || posAttr.count === 0) return;
      const colAttr = obj.splatGeometry?.getAttribute('color') as THREE.BufferAttribute | undefined;
      const colArr = colAttr?.array as Uint8ClampedArray | Uint8Array | undefined;
      const n = posAttr.count;
      let addedOpaque = 0;
      for (let i = 0; i < n; i++) {
        if (colArr && colArr[i * 4 + 3] < 20) continue;
        pt.set(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)).applyMatrix4(obj.matrixWorld);
        box.expandByPoint(pt);
        addedOpaque++;
      }
      if (addedOpaque === 0) {
        for (let i = 0; i < n; i++) {
          pt.set(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)).applyMatrix4(obj.matrixWorld);
          box.expandByPoint(pt);
        }
      }
      return;
    }
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
    if (!mesh.geometry.boundingBox || mesh.geometry.boundingBox.isEmpty()) return;
    meshBox.copy(mesh.geometry.boundingBox).applyMatrix4(mesh.matrixWorld);
    box.union(meshBox);
  });

  if (box.isEmpty()) {
    box.setFromObject(root);
  }
  return box;
}

export async function parseGlbToBoardObject(
  buffer: ArrayBuffer | ArrayBufferView,
  targetHeightM?: number,
): Promise<{ object: THREE.Group; sizeM: [number, number, number]; supportPlanes: SupportPlane[] }> {
  const cleanBuffer = normalizeGlbArrayBuffer(buffer);
  const gltf = await parseGlbSceneSafe(cleanBuffer);

  const wrapper = new THREE.Group();
  const model = gltf.scene;
  // When a GLB embeds both baseColorTexture (`map`) and COLOR_0, avoid double-multiplying in Three.js
  // while keeping COLOR_0 on the geometry intact for extractObjectColorSignature fallback.
  model.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const mat of mats) {
      if (mat && 'map' in mat && mat.map && mat.vertexColors) {
        mat.vertexColors = false;
        mat.needsUpdate = true;
      }
    }
  });
  // glTF is Y-up; rotate +90 deg about X so +Y becomes +Z (board up).
  model.rotation.x = Math.PI / 2;
  model.updateMatrixWorld(true);

  let box = computeTightBoardObjectBounds(model);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  let scale = 1;
  if (targetHeightM && size.z > 1e-4) {
    scale = targetHeightM / size.z;
    model.scale.multiplyScalar(scale);
    model.updateMatrixWorld(true);
    box = computeTightBoardObjectBounds(model);
    box.getSize(size);
    box.getCenter(center);
  }

  model.position.set(-center.x, -center.y, -box.min.z);
  wrapper.add(model);
  wrapper.updateMatrixWorld(true);

  const supportPlanes = extractSupportPlanesFromMesh(wrapper, 'glb');
  return {
    object: wrapper,
    sizeM: [size.x, size.y, size.z],
    supportPlanes,
  };
}

interface ParsedGlbImage {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

/**
 * Decodes an uncompressed or zlib-deflated PNG byte buffer into RGBA pixels without DOM APIs.
 * Used in headless/Vitest runtimes where `document` and `createImageBitmap` are absent.
 */
async function decodePngRgbaHeadless(pngBytes: Uint8Array): Promise<ParsedGlbImage | null> {
  if (pngBytes.length < 33) return null;
  // Verify PNG signature: 89 50 4E 47 0D 0A 1A 0A
  if (
    pngBytes[0] !== 0x89 ||
    pngBytes[1] !== 0x50 ||
    pngBytes[2] !== 0x4e ||
    pngBytes[3] !== 0x47
  ) {
    return null;
  }

  const view = new DataView(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength);
  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 8;
  let colorType = 6;
  const idatChunks: Uint8Array[] = [];

  while (offset + 12 <= pngBytes.length) {
    const chunkLen = view.getUint32(offset, false);
    const type = String.fromCharCode(
      pngBytes[offset + 4],
      pngBytes[offset + 5],
      pngBytes[offset + 6],
      pngBytes[offset + 7],
    );
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkLen;
    if (dataEnd + 4 > pngBytes.length) break;

    if (type === 'IHDR' && chunkLen >= 13) {
      width = view.getUint32(dataStart, false);
      height = view.getUint32(dataStart + 4, false);
      bitDepth = pngBytes[dataStart + 8];
      colorType = pngBytes[dataStart + 9];
    } else if (type === 'IDAT') {
      idatChunks.push(pngBytes.subarray(dataStart, dataEnd));
    } else if (type === 'IEND') {
      break;
    }
    offset = dataEnd + 4;
  }

  if (width <= 0 || height <= 0 || bitDepth !== 8 || idatChunks.length === 0) return null;
  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 0 ? 1 : colorType === 4 ? 2 : 0;
  if (channels === 0) return null;

  const totalIdat = idatChunks.reduce((acc, c) => acc + c.length, 0);
  const compressed = new Uint8Array(totalIdat);
  let pos = 0;
  for (const chunk of idatChunks) {
    compressed.set(chunk, pos);
    pos += chunk.length;
  }

  if (typeof DecompressionStream === 'undefined') return null;
  let raw: Uint8Array;
  try {
    const ds = new DecompressionStream('deflate');
    const writer = ds.writable.getWriter();
    void writer.write(compressed.slice());
    void writer.close();
    const resp = new Response(ds.readable);
    raw = new Uint8Array(await resp.arrayBuffer());
  } catch {
    return null;
  }

  const stride = width * channels;
  if (raw.length < height * (stride + 1)) return null;

  const recon = new Uint8Array(height * stride);
  const paeth = (a: number, b: number, c: number) => {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };

  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const srcRow = y * (stride + 1) + 1;
    const dstRow = y * stride;
    const prevRow = (y - 1) * stride;
    for (let x = 0; x < stride; x++) {
      const val = raw[srcRow + x];
      const a = x >= channels ? recon[dstRow + x - channels] : 0;
      const b = y > 0 ? recon[prevRow + x] : 0;
      const c = y > 0 && x >= channels ? recon[prevRow + x - channels] : 0;
      let out = val;
      if (filter === 1) out = (val + a) & 0xff;
      else if (filter === 2) out = (val + b) & 0xff;
      else if (filter === 3) out = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) out = (val + paeth(a, b, c)) & 0xff;
      recon[dstRow + x] = out;
    }
  }

  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const s = i * channels;
    const d = i * 4;
    if (channels === 4) {
      rgba[d] = recon[s];
      rgba[d + 1] = recon[s + 1];
      rgba[d + 2] = recon[s + 2];
      rgba[d + 3] = recon[s + 3];
    } else if (channels === 3) {
      rgba[d] = recon[s];
      rgba[d + 1] = recon[s + 1];
      rgba[d + 2] = recon[s + 2];
      rgba[d + 3] = 255;
    } else if (channels === 2) {
      rgba[d] = recon[s];
      rgba[d + 1] = recon[s];
      rgba[d + 2] = recon[s];
      rgba[d + 3] = recon[s + 1];
    } else {
      rgba[d] = recon[s];
      rgba[d + 1] = recon[s];
      rgba[d + 2] = recon[s];
      rgba[d + 3] = 255;
    }
  }
  return { width, height, data: rgba };
}

/**
 * Parses a GLB buffer with `GLTFLoader`. When running headless (no DOM `document`/`self.URL`),
 * decodes embedded PNG textures via `DecompressionStream` into `THREE.DataTexture`s so
 * UV-textured `.glb` models load cleanly in Vitest and background Node checks.
 */
async function parseGlbSceneSafe(cleanBuffer: ArrayBuffer): Promise<{ scene: THREE.Group }> {
  if (typeof document !== 'undefined') {
    return new Promise<{ scene: THREE.Group }>((resolve, reject) => {
      gltfLoader.parse(cleanBuffer, '', (res) => resolve(res), reject);
    });
  }

  const header = new DataView(cleanBuffer);
  if (cleanBuffer.byteLength < 20 || header.getUint32(0, true) !== 0x46546c67) {
    return new Promise<{ scene: THREE.Group }>((resolve, reject) => {
      gltfLoader.parse(cleanBuffer, '', (res) => resolve(res), reject);
    });
  }

  const jsonLen = header.getUint32(12, true);
  const jsonType = header.getUint32(16, true);
  if (jsonType !== 0x4e4f534a || 20 + jsonLen > cleanBuffer.byteLength) {
    return new Promise<{ scene: THREE.Group }>((resolve, reject) => {
      gltfLoader.parse(cleanBuffer, '', (res) => resolve(res), reject);
    });
  }

  const jsonStr = new TextDecoder().decode(new Uint8Array(cleanBuffer, 20, jsonLen));
  const gltfJson = JSON.parse(jsonStr) as {
    images?: Array<{ bufferView?: number; mimeType?: string; uri?: string }>;
    textures?: Array<{ source?: number }>;
    bufferViews?: Array<{ byteOffset?: number; byteLength: number }>;
    materials?: Array<{ pbrMetallicRoughness?: { baseColorTexture?: { index: number } } }>;
  };

  const hasEmbeddedTextures = Boolean(gltfJson.images?.length && gltfJson.textures?.length);
  if (!hasEmbeddedTextures) {
    return new Promise<{ scene: THREE.Group }>((resolve, reject) => {
      gltfLoader.parse(cleanBuffer, '', (res) => resolve(res), reject);
    });
  }

  // Locate BIN chunk to decode PNG images into DataTextures before stripping DOM-only image refs.
  const binHeaderOff = 20 + jsonLen;
  let binBytes: Uint8Array | null = null;
  if (binHeaderOff + 8 <= cleanBuffer.byteLength) {
    const binLen = header.getUint32(binHeaderOff, true);
    const binType = header.getUint32(binHeaderOff + 4, true);
    if (binType === 0x004e4942 && binHeaderOff + 8 + binLen <= cleanBuffer.byteLength) {
      binBytes = new Uint8Array(cleanBuffer, binHeaderOff + 8, binLen);
    }
  }

  const decodedByImageIdx = new Map<number, THREE.DataTexture>();
  const images = gltfJson.images ?? [];
  for (let i = 0; i < images.length; i++) {
    const img = images[i];
    let imgBytes: Uint8Array | null = null;
    if (img.bufferView !== undefined && binBytes && gltfJson.bufferViews?.[img.bufferView]) {
      const bv = gltfJson.bufferViews[img.bufferView];
      const off = bv.byteOffset ?? 0;
      if (off + bv.byteLength <= binBytes.length) {
        imgBytes = binBytes.subarray(off, off + bv.byteLength);
      }
    } else if (img.uri?.startsWith('data:image/png;base64,')) {
      const b64 = img.uri.slice('data:image/png;base64,'.length);
      const binStr = atob(b64);
      imgBytes = new Uint8Array(binStr.length);
      for (let k = 0; k < binStr.length; k++) imgBytes[k] = binStr.charCodeAt(k);
    }
    if (imgBytes) {
      const decoded = await decodePngRgbaHeadless(imgBytes);
      if (decoded) {
        const tex = new THREE.DataTexture(decoded.data, decoded.width, decoded.height, THREE.RGBAFormat);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.flipY = false;
        tex.needsUpdate = true;
        decodedByImageIdx.set(i, tex);
      }
    }
  }

  // Map material index -> decoded DataTexture, then strip texture/image entries so GLTFLoader never hits DOM.
  const matTexMap = new Map<number, THREE.DataTexture>();
  const textures = gltfJson.textures ?? [];
  (gltfJson.materials ?? []).forEach((mat, mIdx) => {
    const texIdx = mat.pbrMetallicRoughness?.baseColorTexture?.index;
    if (texIdx !== undefined && textures[texIdx]?.source !== undefined) {
      const dt = decodedByImageIdx.get(textures[texIdx].source!);
      if (dt) matTexMap.set(mIdx, dt);
    }
    if (mat.pbrMetallicRoughness?.baseColorTexture) {
      delete mat.pbrMetallicRoughness.baseColorTexture;
    }
  });
  delete gltfJson.textures;
  delete gltfJson.images;

  const strippedJsonBytes = new TextEncoder().encode(JSON.stringify(gltfJson));
  const paddedJsonLen = (strippedJsonBytes.length + 3) & ~3;
  const binChunkLen = binBytes ? 8 + ((binBytes.length + 3) & ~3) : 0;
  const totalLen = 12 + 8 + paddedJsonLen + binChunkLen;
  const outBuf = new ArrayBuffer(totalLen);
  const outView = new DataView(outBuf);
  const outU8 = new Uint8Array(outBuf);

  outView.setUint32(0, 0x46546c67, true);
  outView.setUint32(4, 2, true);
  outView.setUint32(8, totalLen, true);
  outView.setUint32(12, paddedJsonLen, true);
  outView.setUint32(16, 0x4e4f534a, true);
  outU8.set(strippedJsonBytes, 20);
  for (let p = 20 + strippedJsonBytes.length; p < 20 + paddedJsonLen; p++) outU8[p] = 0x20;

  if (binBytes) {
    const bOff = 20 + paddedJsonLen;
    const paddedBinLen = (binBytes.length + 3) & ~3;
    outView.setUint32(bOff, paddedBinLen, true);
    outView.setUint32(bOff + 4, 0x004e4942, true);
    outU8.set(binBytes, bOff + 8);
  }

  const parsed = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
    gltfLoader.parse(outBuf, '', (res) => resolve(res), reject);
  });

  if (matTexMap.size > 0) {
    const defaultTex = matTexMap.get(0) ?? matTexMap.values().next().value;
    parsed.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      const mat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
      if (mat && 'map' in mat && !mat.map && defaultTex) {
        (mat as THREE.MeshStandardMaterial).map = defaultTex;
        mat.needsUpdate = true;
      }
    });
  }

  return parsed;
}

interface SampledTexturePixels {
  width: number;
  height: number;
  data: Uint8Array | Uint8ClampedArray;
  isSrgb: boolean;
}

function extractTexturePixels(tex: THREE.Texture): SampledTexturePixels | null {
  const img = tex.image as
    | { width?: number; height?: number; data?: Uint8Array | Uint8ClampedArray }
    | undefined;
  if (!img) return null;
  const isSrgb = tex.colorSpace === THREE.SRGBColorSpace;
  if (img.data && img.width && img.height) {
    return { width: img.width, height: img.height, data: img.data, isSrgb };
  }
  if (typeof document !== 'undefined' && img.width && img.height) {
    const maxDim = 128;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * scale));
    const h = Math.max(1, Math.round(img.height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
      const imgData = ctx.getImageData(0, 0, w, h);
      return { width: w, height: h, data: imgData.data, isSrgb: true };
    }
  }
  return null;
}

/**
 * Extracts a compact sRGB color palette from any parsed GLB / Three.js mesh hierarchy.
 * Supports vertex colors (`COLOR_0`), UV-mapped `baseColorTexture` (`map`), and flat material colors.
 */
export function extractObjectColorSignature(root: THREE.Object3D): ColorSignature | undefined {
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let count = 0;

  let satR = 0;
  let satG = 0;
  let satB = 0;
  let satCount = 0;

  const toSrgb = (lin: number) => Math.max(0, Math.min(1, Math.pow(Math.max(0, lin), 1 / 2.2)));
  const recordSample = (r: number, g: number, b: number) => {
    sumR += r;
    sumG += g;
    sumB += b;
    count++;
    const sat = Math.max(r, g, b) - Math.min(r, g, b);
    if (sat > 0.12) {
      satR += r;
      satG += g;
      satB += b;
      satCount++;
    }
  };

  root.traverse((obj) => {
    if (isGaussianSplatNode(obj)) {
      const colAttr = obj.splatGeometry?.getAttribute('color') as THREE.BufferAttribute | undefined;
      if (colAttr && colAttr.count > 0) {
        const arr = colAttr.array as Uint8ClampedArray | Uint8Array;
        const step = Math.max(1, Math.floor(colAttr.count / 1200));
        for (let i = 0; i < colAttr.count; i += step) {
          const o = i * 4;
          if (arr[o + 3] < 38) continue;
          recordSample(toSrgb(arr[o] / 255), toSrgb(arr[o + 1] / 255), toSrgb(arr[o + 2] / 255));
        }
      }
      return;
    }
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    const beforeCount = count;
    const mat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const tex = mat && 'map' in mat && mat.map instanceof THREE.Texture ? mat.map : null;
    const texPixels = tex ? extractTexturePixels(tex) : null;
    const colorAttr = mesh.geometry.getAttribute('color');

    if (tex && texPixels) {
      const tintR = mat && 'color' in mat && mat.color instanceof THREE.Color ? toSrgb(mat.color.r) : 1;
      const tintG = mat && 'color' in mat && mat.color instanceof THREE.Color ? toSrgb(mat.color.g) : 1;
      const tintB = mat && 'color' in mat && mat.color instanceof THREE.Color ? toSrgb(mat.color.b) : 1;
      const uvAttr = mesh.geometry.getAttribute('uv');
      const index = mesh.geometry.getIndex();

      const sampleTexAtUv = (uRaw: number, vRaw: number) => {
        const u = ((uRaw % 1) + 1) % 1;
        const vWrapped = ((vRaw % 1) + 1) % 1;
        const v = tex.flipY ? 1 - vWrapped : vWrapped;
        const px = Math.min(texPixels.width - 1, Math.max(0, Math.floor(u * texPixels.width)));
        const py = Math.min(texPixels.height - 1, Math.max(0, Math.floor(v * texPixels.height)));
        const pIdx = (py * texPixels.width + px) * 4;
        if (texPixels.data[pIdx + 3] < 128) return;
        const rawR = texPixels.data[pIdx] / 255;
        const rawG = texPixels.data[pIdx + 1] / 255;
        const rawB = texPixels.data[pIdx + 2] / 255;
        const r = (texPixels.isSrgb ? rawR : toSrgb(rawR)) * tintR;
        const g = (texPixels.isSrgb ? rawG : toSrgb(rawG)) * tintG;
        const b = (texPixels.isSrgb ? rawB : toSrgb(rawB)) * tintB;
        recordSample(r, g, b);
      };

      if (uvAttr && uvAttr.count > 0) {
        const triCount = index ? Math.floor(index.count / 3) : Math.floor(uvAttr.count / 3);
        if (triCount > 0) {
          const step = Math.max(1, Math.floor(triCount / 900));
          for (let t = 0; t < triCount; t += step) {
            const i0 = index ? index.getX(t * 3) : t * 3;
            const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
            const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;
            const uMid = (uvAttr.getX(i0) + uvAttr.getX(i1) + uvAttr.getX(i2)) / 3;
            const vMid = (uvAttr.getY(i0) + uvAttr.getY(i1) + uvAttr.getY(i2)) / 3;
            sampleTexAtUv(uMid, vMid);
          }
        } else {
          const step = Math.max(1, Math.floor(uvAttr.count / 1200));
          for (let i = 0; i < uvAttr.count; i += step) {
            sampleTexAtUv(uvAttr.getX(i), uvAttr.getY(i));
          }
        }
        if (count > beforeCount) return;
      }

      // No UV attribute — sample texture pixels uniformly.
      const totalPx = texPixels.width * texPixels.height;
      const step = Math.max(1, Math.floor(totalPx / 1200));
      for (let i = 0; i < totalPx; i += step) {
        const pIdx = i * 4;
        if (texPixels.data[pIdx + 3] < 128) continue;
        const rawR = texPixels.data[pIdx] / 255;
        const rawG = texPixels.data[pIdx + 1] / 255;
        const rawB = texPixels.data[pIdx + 2] / 255;
        recordSample(
          (texPixels.isSrgb ? rawR : toSrgb(rawR)) * tintR,
          (texPixels.isSrgb ? rawG : toSrgb(rawG)) * tintG,
          (texPixels.isSrgb ? rawB : toSrgb(rawB)) * tintB,
        );
      }
      if (count > beforeCount) return;
    }

    if (colorAttr && colorAttr.count > 0) {
      const step = Math.max(1, Math.floor(colorAttr.count / 1200));
      for (let i = 0; i < colorAttr.count; i += step) {
        const r = toSrgb(colorAttr.getX(i));
        const g = toSrgb(colorAttr.getY(i));
        const b = toSrgb(colorAttr.getZ(i));
        recordSample(r, g, b);
      }
      return;
    }

    if (mat && 'color' in mat && mat.color instanceof THREE.Color) {
      recordSample(toSrgb(mat.color.r), toSrgb(mat.color.g), toSrgb(mat.color.b));
    }
  });

  if (count === 0) return undefined;
  return {
    meanRgb: [sumR / count, sumG / count, sumB / count],
    accentRgb: satCount > 0 ? [satR / satCount, satG / satCount, satB / satCount] : undefined,
    saturatedFrac: satCount / count,
  };
}

/**
 * Extracts horizontal walkable support planes (e.g., 2nd/3rd story ruin floors) from any Three.js
 * terrain mesh by clustering upward-facing triangles (normal.z > 0.9) into discrete height bands.
 */
export function extractSupportPlanesFromMesh(
  root: THREE.Object3D,
  idPrefix: string,
  minAreaM2 = 0.0012, // ~35x35 mm minimum walkable ledge
): SupportPlane[] {
  root.updateMatrixWorld(true);
  const bands = new Map<
    number,
    { zSum: number; area: number; minX: number; maxX: number; minY: number; maxY: number }
  >();

  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();
  const ab = new THREE.Vector3();
  const ac = new THREE.Vector3();
  const cross = new THREE.Vector3();

  root.traverse((obj) => {
    if (isGaussianSplatNode(obj)) {
      const posAttr = obj.splatGeometry?.getAttribute('position') as THREE.BufferAttribute | undefined;
      const covAttr = obj.splatGeometry?.getAttribute('covariance') as THREE.BufferAttribute | undefined;
      const colAttr = obj.splatGeometry?.getAttribute('color') as THREE.BufferAttribute | undefined;
      if (!posAttr || !covAttr) return;
      const matW = obj.matrixWorld;
      const n = posAttr.count;
      for (let i = 0; i < n; i++) {
        if (colAttr && colAttr.array[i * 4 + 3] < 48) continue;
        vA.fromBufferAttribute(posAttr, i).applyMatrix4(matW);
        if (vA.z < 0.015) continue;

        const c00 = covAttr.getComponent(i, 0);
        const c11 = covAttr.getComponent(i, 3);
        const c22 = covAttr.getComponent(i, 5);
        const sx2 = vB.set(1, 0, 0).transformDirection(matW);
        const sy2 = vC.set(0, 1, 0).transformDirection(matW);
        const sz2 = ab.set(0, 0, 1).transformDirection(matW);
        const varZ = sx2.z * sx2.z * c00 + sy2.z * sy2.z * c11 + sz2.z * sz2.z * c22;
        const maxVar = Math.max(c00, c11, c22, 1e-9);
        if (n > 200 && varZ > maxVar * 0.65) continue;

        const bin = Math.round(vA.z / 0.012);
        const area = Math.PI * Math.sqrt(Math.max(1e-12, (c00 + c11 + c22 - varZ) * 0.5)) * 0.5;
        const clampedArea = Math.max(1e-7, Math.min(0.002, area));
        const cur = bands.get(bin);
        if (!cur) {
          bands.set(bin, { zSum: vA.z * clampedArea, area: clampedArea, minX: vA.x, maxX: vA.x, minY: vA.y, maxY: vA.y });
        } else {
          cur.zSum += vA.z * clampedArea;
          cur.area += clampedArea;
          cur.minX = Math.min(cur.minX, vA.x);
          cur.maxX = Math.max(cur.maxX, vA.x);
          cur.minY = Math.min(cur.minY, vA.y);
          cur.maxY = Math.max(cur.maxY, vA.y);
        }
      }
      return;
    }
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    const pos = mesh.geometry.getAttribute('position');
    if (!pos) return;

    const index = mesh.geometry.getIndex();
    const triCount = index ? index.count / 3 : pos.count / 3;
    const matW = mesh.matrixWorld;

    for (let t = 0; t < triCount; t++) {
      const i0 = index ? index.getX(t * 3) : t * 3;
      const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;

      vA.fromBufferAttribute(pos, i0).applyMatrix4(matW);
      vB.fromBufferAttribute(pos, i1).applyMatrix4(matW);
      vC.fromBufferAttribute(pos, i2).applyMatrix4(matW);

      ab.subVectors(vB, vA);
      ac.subVectors(vC, vA);
      cross.crossVectors(ab, ac);
      const twoArea = cross.length();
      if (twoArea < 1e-8) continue;

      const nz = cross.z / twoArea;
      if (nz < 0.9) continue; // not a flat horizontal upward-facing surface

      const zMean = (vA.z + vB.z + vC.z) / 3;
      if (zMean < 0.015) continue; // ignore base/mat floor itself (z = 0 is always included)

      const bin = Math.round(zMean / 0.012); // 12 mm vertical height bands
      const area = twoArea * 0.5;
      const cur = bands.get(bin);
      const minX = Math.min(vA.x, vB.x, vC.x);
      const maxX = Math.max(vA.x, vB.x, vC.x);
      const minY = Math.min(vA.y, vB.y, vC.y);
      const maxY = Math.max(vA.y, vB.y, vC.y);

      if (!cur) {
        bands.set(bin, { zSum: zMean * area, area, minX, maxX, minY, maxY });
      } else {
        cur.zSum += zMean * area;
        cur.area += area;
        cur.minX = Math.min(cur.minX, minX);
        cur.maxX = Math.max(cur.maxX, maxX);
        cur.minY = Math.min(cur.minY, minY);
        cur.maxY = Math.max(cur.maxY, maxY);
      }
    }
  });

  const planes: SupportPlane[] = [];
  let idx = 0;
  for (const b of bands.values()) {
    if (b.area < minAreaM2) continue;
    planes.push({
      id: `${idPrefix}-layer-${idx++}`,
      zM: b.zSum / b.area,
      minXM: b.minX,
      maxXM: b.maxX,
      minYM: b.minY,
      maxYM: b.maxY,
      label: `Elevated Surface (${(b.zSum / b.area / INCH_TO_M).toFixed(1)}")`,
    });
  }
  return planes.sort((a, b) => a.zM - b.zM);
}
