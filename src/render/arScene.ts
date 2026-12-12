import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  BoardCameraPose,
  BoardPreset,
  CameraIntrinsics,
  ColorSignature,
  PlacedUnit,
  SiteState,
} from '../types/game';
import { ScanVolume } from '../scan/orbitScanner';
import type { HoldSweepPrompt, SyncFocusTarget } from '../pose/syncSweep';
import { computeOrbitViewFromArPose } from '../vision/poseQuality';
import {
  createArPlayAreaGuide,
  createCuttingMatGroup,
  createTerrainObject,
  createUnitObject,
  extractObjectColorSignature,
  OcclusionRenderMode,
  parseGlbToBoardObject,
} from './models';

export type ViewMode = 'orbit' | 'ar';
export type LocalRenderStyle = 'occlude' | 'ghost' | 'solid';

export interface PickedBoardPiece {
  kind: 'unit' | 'terrain';
  id: string;
  siteId: string;
}

export class ArTabletopRenderer {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly orbitCamera: THREE.PerspectiveCamera;
  private readonly arCamera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;

  private readonly matGroup = new THREE.Group();
  private readonly guideGroup = new THREE.Group();
  private readonly terrainGroup = new THREE.Group();
  private readonly unitsGroup = new THREE.Group();
  private readonly scanGuideGroup = new THREE.Group();
  private readonly syncFocusGroup = new THREE.Group();
  private readonly selectionGroup = new THREE.Group();
  private syncFocusSpinRing: THREE.Object3D | null = null;
  private syncFocusTone: HoldSweepPrompt['tone'] | null = null;
  private syncFocusKey = '';

  private readonly glbCache = new Map<string, THREE.Group>();
  private readonly glbColorCache = new Map<string, ColorSignature>();
  private readonly raycaster = new THREE.Raycaster();

  private viewMode: ViewMode = 'orbit';
  private localRenderStyle: LocalRenderStyle = 'ghost';
  private showEngagementRings = false;
  private showCoherencyRings = false;
  private localSiteId: string;
  private arPerspectiveOwnerSiteId: string | null = null;
  private latestSites: SiteState[] = [];
  private selectedPieces: { kind: 'unit' | 'terrain'; id: string }[] = [];
  private activePose: BoardCameraPose | null = null;
  private activeIntrinsics: CameraIntrinsics | null = null;
  private webgpuAvailable = false;

  private rafId = 0;

  constructor(container: HTMLElement, preset: BoardPreset, localSiteId: string) {
    this.container = container;
    this.localSiteId = localSiteId;
    this.webgpuAvailable = typeof navigator !== 'undefined' && 'gpu' in navigator;

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(container.clientWidth || 640, container.clientHeight || 480);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    container.appendChild(this.renderer.domElement);

    // Z-up board coordinate frame for OrbitControls.
    this.orbitCamera = new THREE.PerspectiveCamera(
      48,
      (container.clientWidth || 640) / Math.max(1, container.clientHeight || 480),
      0.01,
      20,
    );
    this.orbitCamera.up.set(0, 0, 1);

    this.arCamera = new THREE.PerspectiveCamera(60, 16 / 9, 0.02, 15);
    this.arCamera.matrixAutoUpdate = false;

    this.controls = new OrbitControls(this.orbitCamera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49;

    this.setupLights();
    this.scene.add(
      this.matGroup,
      this.guideGroup,
      this.terrainGroup,
      this.unitsGroup,
      this.scanGuideGroup,
      this.syncFocusGroup,
      this.selectionGroup,
    );

    this.setBoardPreset(preset);
    this.startLoop();
  }

  get isWebGpuSupported(): boolean {
    return this.webgpuAvailable;
  }

  get domElement(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  private setupLights(): void {
    const hemi = new THREE.HemisphereLight(0xeef5ff, 0x262c38, 0.95);
    hemi.position.set(0, 0, 3);
    this.scene.add(hemi);

    const dir = new THREE.DirectionalLight(0xfff6e5, 1.35);
    dir.position.set(1.2, -0.8, 2.4);
    dir.castShadow = true;
    dir.shadow.mapSize.set(1024, 1024);
    dir.shadow.camera.near = 0.2;
    dir.shadow.camera.far = 6;
    const d = 1.3;
    dir.shadow.camera.left = -d;
    dir.shadow.camera.right = d;
    dir.shadow.camera.top = d;
    dir.shadow.camera.bottom = -d;
    this.scene.add(dir);
  }

  setBoardPreset(preset: BoardPreset): void {
    clearGroup(this.matGroup);
    clearGroup(this.guideGroup);

    this.matGroup.add(createCuttingMatGroup(preset));
    this.guideGroup.add(createArPlayAreaGuide(preset));

    const span = Math.max(preset.matWidthM, preset.matDepthM);
    this.orbitCamera.position.set(0, -span * 0.82, span * 0.68);
    this.controls.target.set(0, 0, 0);
    this.controls.update();

    this.updateVisibilityForMode();
  }

  /** Smoothly frames a freshly scanned mini or terrain piece up close in 3D Table view. */
  focusOnPoint(xM: number, yM: number, zM: number, distanceM: number): void {
    this.orbitCamera.position.set(xM, yM - distanceM * 0.85, zM + distanceM * 0.6);
    this.controls.target.set(xM, yM, zM);
    this.controls.update();
  }

  setViewMode(mode: ViewMode): void {
    this.viewMode = mode;
    this.controls.enabled = mode === 'orbit';
    this.updateVisibilityForMode();
    this.rebuildSceneObjects();
  }

  setLocalRenderStyle(style: LocalRenderStyle): void {
    this.localRenderStyle = style;
    this.rebuildSceneObjects();
  }

  /** Sets which player's physical camera perspective is currently displayed in AR (renders their physical site as ghost/occlude and opponents as solid). */
  setArPerspectiveOwner(siteId: string | null): void {
    const next = siteId && siteId !== this.localSiteId ? siteId : null;
    if (this.arPerspectiveOwnerSiteId === next) return;
    this.arPerspectiveOwnerSiteId = next;
    this.rebuildSceneObjects();
  }

  setRings(engagement: boolean, coherency: boolean): void {
    this.showEngagementRings = engagement;
    this.showCoherencyRings = coherency;
    this.rebuildSceneObjects();
  }

  private updateVisibilityForMode(): void {
    if (this.viewMode === 'ar') {
      this.scene.background = null;
      this.renderer.setClearColor(0x000000, 0);
      this.matGroup.visible = false;
      this.guideGroup.visible = true;
    } else {
      this.scene.background = new THREE.Color(0x0d1117);
      this.renderer.setClearColor(0x0d1117, 1);
      this.matGroup.visible = true;
      this.guideGroup.visible = true;
    }
  }

  async registerGlbBlob(hash: string, buffer: ArrayBuffer, targetHeightM?: number): Promise<void> {
    if (this.glbCache.has(hash)) return;
    const parsed = await parseGlbToBoardObject(buffer, targetHeightM);
    this.glbCache.set(hash, parsed.object);
    const sig = extractObjectColorSignature(parsed.object);
    if (sig) this.glbColorCache.set(hash, sig);
    this.rebuildSceneObjects();
  }

  getRegisteredGlb(hash: string): THREE.Group | null {
    return this.glbCache.get(hash) ?? null;
  }

  getGlbColorSignature(hash: string): ColorSignature | undefined {
    const cached = this.glbColorCache.get(hash);
    if (cached) return cached;
    const grp = this.glbCache.get(hash);
    if (!grp) return undefined;
    const sig = extractObjectColorSignature(grp);
    if (sig) this.glbColorCache.set(hash, sig);
    return sig;
  }

  unregisterGlbBlob(hash: string): void {
    const grp = this.glbCache.get(hash);
    if (!grp) return;
    grp.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.isMesh) m.geometry?.dispose();
    });
    this.glbCache.delete(hash);
    this.glbColorCache.delete(hash);
    this.rebuildSceneObjects();
  }

  updateSites(sites: SiteState[]): void {
    this.latestSites = sites;
    this.rebuildSceneObjects();
  }

  private rebuildSceneObjects(): void {
    clearGroup(this.terrainGroup);
    clearGroup(this.unitsGroup);

    const activeOwnerId = this.arPerspectiveOwnerSiteId ?? this.localSiteId;
    for (const site of this.latestSites) {
      const isActiveOwner = site.siteId === activeOwnerId;
      const mode: OcclusionRenderMode =
        this.viewMode === 'ar' && isActiveOwner ? this.localRenderStyle : 'solid';

      for (const piece of site.terrain) {
        const glb = piece.glbHash ? this.glbCache.get(piece.glbHash) : null;
        this.terrainGroup.add(createTerrainObject(piece, site.colorHex, mode, glb));
      }

      for (const unit of site.units) {
        const glb = unit.glbHash ? this.glbCache.get(unit.glbHash) : null;
        this.unitsGroup.add(
          createUnitObject(unit, mode, this.showEngagementRings, this.showCoherencyRings, glb),
        );
      }
    }
    this.updateSelectionHighlight();
  }

  /**
   * Updates the AR camera extrinsics & exact pinhole projection matrix from a tracked BoardCameraPose.
   * Converts OpenCV camera coordinates (+X right, +Y down, +Z forward) to Three.js (+X right, +Y up, -Z forward).
   */
  setArCameraPose(pose: BoardCameraPose | null, intrinsics: CameraIntrinsics | null): void {
    this.activePose = pose;
    this.activeIntrinsics = intrinsics;
    if (!pose || !intrinsics) return;

    const { R, t } = pose;
    // Camera center in board coordinates: C = -R^T * t
    const cx = -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]);
    const cy = -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]);
    const cz = -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]);

    // R_cam_world = R^T * diag(1, -1, -1)
    // Columns of R^T are rows of R:
    //   col0 = [R0, R1, R2], col1 = [-R3, -R4, -R5], col2 = [-R6, -R7, -R8]
    const camWorld = new THREE.Matrix4().set(
      R[0], -R[3], -R[6], cx,
      R[1], -R[4], -R[7], cy,
      R[2], -R[5], -R[8], cz,
      0, 0, 0, 1,
    );
    this.arCamera.matrix.copy(camWorld);
    this.arCamera.matrixWorld.copy(camWorld);
    this.arCamera.matrixWorldInverse.copy(camWorld).invert();

    // Exact OpenGL pinhole projection matrix from intrinsics K.
    const near = 0.02;
    const far = 15.0;
    const { fx, fy, cx: px, cy: py, width, height } = intrinsics;
    const p00 = (2 * fx) / width;
    const p11 = (2 * fy) / height;
    const p02 = 1 - (2 * px) / width;
    const p12 = (2 * py) / height - 1;
    const p22 = -(far + near) / (far - near);
    const p23 = (-2 * far * near) / (far - near);

    this.arCamera.projectionMatrix.set(
      p00, 0, p02, 0,
      0, p11, p12, 0,
      0, 0, p22, p23,
      0, 0, -1, 0,
    );
    this.arCamera.projectionMatrixInverse.copy(this.arCamera.projectionMatrix).invert();
  }

  /**
   * Aligns the 3D Table OrbitControls camera to match a tracked AR camera pose so switching
   * from AR to Table view preserves the user's current perspective over the battlefield.
   */
  syncOrbitCameraToPose(pose: BoardCameraPose | null | undefined, intrinsics?: CameraIntrinsics | null): boolean {
    const view = computeOrbitViewFromArPose(pose, intrinsics, this.orbitCamera.fov);
    if (!view) return false;

    const wasDamping = this.controls.enableDamping;
    this.controls.enableDamping = false;
    this.orbitCamera.position.set(view.position[0], view.position[1], view.position[2]);
    this.controls.target.set(view.target[0], view.target[1], view.target[2]);
    this.controls.update();
    this.controls.enableDamping = wasDamping;
    return true;
  }

  /**
   * Raycasts a screen click (normalized device coordinates) onto the board floor or terrain surfaces.
   */
  pickBoardPoint(clientX: number, clientY: number): [number, number, number] | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -(((clientY - rect.top) / rect.height) * 2 - 1),
    );
    const cam = this.viewMode === 'ar' && this.activePose ? this.arCamera : this.orbitCamera;
    this.raycaster.far = Infinity;
    this.raycaster.setFromCamera(ndc, cam);

    // Check terrain surfaces first (allows clicking a 2nd-story ruin floor!).
    const terrainHits = this.raycaster.intersectObjects(this.terrainGroup.children, true);
    for (const hit of terrainHits) {
      if (hit.face && hit.face.normal) {
        const worldNormal = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
        if (worldNormal.z > 0.75) {
          return [hit.point.x, hit.point.y, hit.point.z];
        }
      }
    }

    // Fallback to flat board plane Z = 0.
    const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    const pt = new THREE.Vector3();
    const hit = this.raycaster.ray.intersectPlane(plane, pt);
    if (!hit) return null;
    return [pt.x, pt.y, 0];
  }

  /**
   * Raycasts placed units and terrain pieces at screen coordinates so players can select & remove pieces.
   */
  pickBoardPiece(clientX: number, clientY: number): PickedBoardPiece | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -(((clientY - rect.top) / rect.height) * 2 - 1),
    );
    const cam = this.viewMode === 'ar' && this.activePose ? this.arCamera : this.orbitCamera;
    this.raycaster.far = Infinity;
    this.raycaster.setFromCamera(ndc, cam);

    const targets = [...this.unitsGroup.children, ...this.terrainGroup.children];
    const hits = this.raycaster.intersectObjects(targets, true);
    for (const hit of hits) {
      let cur: THREE.Object3D | null = hit.object;
      let ignored = false;
      while (cur) {
        if (cur.userData?.ignorePick) {
          ignored = true;
          break;
        }
        const kind = cur.userData?.kind as 'unit' | 'terrain' | undefined;
        const siteId = cur.userData?.siteId as string | undefined;
        const id = kind === 'unit' ? (cur.userData?.unitId as string | undefined) : (cur.userData?.terrainId as string | undefined);
        if (kind && id && siteId) {
          return { kind, id, siteId };
        }
        cur = cur.parent;
      }
      if (ignored) continue;
    }
    return null;
  }

  /** Highlights one or more currently selected local unit or terrain pieces in amber on the tabletop. */
  setSelectedPieces(selected: { kind: 'unit' | 'terrain'; id: string }[]): void {
    this.selectedPieces = selected.slice();
    this.updateSelectionHighlight();
  }

  private updateSelectionHighlight(): void {
    clearGroup(this.selectionGroup);
    if (this.selectedPieces.length === 0) return;

    for (const item of this.selectedPieces) {
      const searchGroup = item.kind === 'unit' ? this.unitsGroup : this.terrainGroup;
      const idKey = item.kind === 'unit' ? 'unitId' : 'terrainId';
      const target = searchGroup.children.find(
        (c) => c.userData?.siteId === this.localSiteId && c.userData?.[idKey] === item.id,
      );
      if (!target) continue;

      const box = new THREE.Box3().setFromObject(target);
      if (box.isEmpty()) continue;
      box.expandByScalar(0.004);
      this.selectionGroup.add(new THREE.Box3Helper(box, 0xf5b441));

      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      const rInner = Math.max(0.012, Math.max(size.x, size.y) * 0.52);
      const halo = new THREE.Mesh(
        new THREE.RingGeometry(rInner, rInner + 0.004, 40),
        new THREE.MeshBasicMaterial({
          color: 0xf5b441,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.9,
        }),
      );
      halo.position.set(center.x, center.y, Math.max(0.0015, box.min.z + 0.0015));
      this.selectionGroup.add(halo);
    }
  }

  /** Renders a live 3D translucent cylinder cage on the board/coaster showing the active orbit scan volume. */
  setScanVolumeGuide(volume: ScanVolume | null): void {
    clearGroup(this.scanGuideGroup);
    if (!volume) return;

    const r = volume.radiusM;
    const h = volume.heightM;
    const grp = new THREE.Group();
    grp.position.set(volume.centerXM, volume.centerYM, volume.baseZM);

    // Base glowing ring.
    const baseRing = new THREE.Mesh(
      new THREE.RingGeometry(Math.max(0.002, r - 0.003), r, 48),
      new THREE.MeshBasicMaterial({ color: 0xf5b441, side: THREE.DoubleSide, transparent: true, opacity: 0.9 }),
    );
    baseRing.position.z = 0.0012;
    grp.add(baseRing);

    // Top ring + 4 vertical posts forming a clean 3D scan cage.
    const topPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 48; i++) {
      const a = (2 * Math.PI * i) / 48;
      topPts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, h));
    }
    const lineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78 });
    grp.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(topPts), lineMat));

    const postPts: THREE.Vector3[] = [];
    for (let k = 0; k < 4; k++) {
      const a = (Math.PI * 0.5) * k;
      const x = Math.cos(a) * r;
      const y = Math.sin(a) * r;
      postPts.push(new THREE.Vector3(x, y, 0), new THREE.Vector3(x, y, h));
    }
    grp.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(postPts), lineMat));

    this.scanGuideGroup.add(grp);
  }

  /** Highlights the pivot center & circular orbit zone to pan around while holding Sync. */
  setSyncFocusGuide(
    focus: SyncFocusTarget | null,
    tone: HoldSweepPrompt['tone'] = 'need-pan',
  ): void {
    if (!focus) {
      if (this.syncFocusGroup.children.length > 0) {
        clearGroup(this.syncFocusGroup);
      }
      this.syncFocusSpinRing = null;
      this.syncFocusTone = null;
      this.syncFocusKey = '';
      return;
    }
    const key = `${focus.centerXM.toFixed(3)},${focus.centerYM.toFixed(3)},${focus.centerZM.toFixed(3)},${focus.radiusM.toFixed(3)},${tone}`;
    if (key === this.syncFocusKey && this.syncFocusTone === tone) return;
    this.syncFocusKey = key;
    this.syncFocusTone = tone;
    clearGroup(this.syncFocusGroup);

    const ringHex = tone === 'ready' ? 0x4ade80 : tone === 'good-arc' ? 0x38bdf8 : 0xf5b441;
    const grp = new THREE.Group();
    grp.position.set(focus.centerXM, focus.centerYM, focus.centerZM);

    // Center focus bullseye disc + crosshairs on support surface.
    const centerDot = new THREE.Mesh(
      new THREE.CircleGeometry(0.011, 24),
      new THREE.MeshBasicMaterial({ color: ringHex, side: THREE.DoubleSide, transparent: true, opacity: 0.92 }),
    );
    centerDot.position.z = 0.0022;
    grp.add(centerDot);

    const innerRing = new THREE.Mesh(
      new THREE.RingGeometry(0.017, 0.022, 32),
      new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, transparent: true, opacity: 0.95 }),
    );
    innerRing.position.z = 0.0024;
    grp.add(innerRing);

    // Vertical beacon pin at exact focus center so occluded floor targets stay visible above terrain.
    const beaconGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0.002),
      new THREE.Vector3(0, 0, 0.095),
    ]);
    grp.add(new THREE.Line(beaconGeo, new THREE.LineBasicMaterial({ color: ringHex, transparent: true, opacity: 0.85 })));

    // Rotating dashed orbit ring enclosing the target unit(s).
    const orbitPts: THREE.Vector3[] = [];
    const r = focus.radiusM;
    for (let i = 0; i <= 64; i++) {
      const a = (Math.PI * 2 * i) / 64;
      orbitPts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0.002));
    }
    const spinLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(orbitPts),
      new THREE.LineDashedMaterial({ color: ringHex, dashSize: 0.025, gapSize: 0.015, transparent: true, opacity: 0.92 }),
    );
    spinLine.computeLineDistances();
    grp.add(spinLine);
    this.syncFocusSpinRing = spinLine;

    this.syncFocusGroup.add(grp);
  }

  /**
   * Renders offscreen canonical RGBA snapshots of a unit (for DINOv2-ViT-S multi-view template indexing).
   */
  renderAssetTemplateViews(
    unitPreview: PlacedUnit,
    elevationsDeg: number[],
    yawSteps: number,
    sizePx = 160,
  ): { elevationDeg: number; yawRad: number; canvas: HTMLCanvasElement }[] {
    const tmpScene = new THREE.Scene();
    tmpScene.background = new THREE.Color(0x111418);
    tmpScene.add(new THREE.HemisphereLight(0xffffff, 0x22262e, 1.1));
    const dl = new THREE.DirectionalLight(0xffffff, 1.1);
    dl.position.set(0.3, -0.3, 0.5);
    tmpScene.add(dl);

    const glb = unitPreview.glbHash ? this.glbCache.get(unitPreview.glbHash) : null;
    const unitObj = createUnitObject(
      { ...unitPreview, xM: 0, yM: 0, zM: 0, yawRad: 0 },
      'solid',
      false,
      false,
      glb,
    );
    tmpScene.add(unitObj);

    const cam = new THREE.PerspectiveCamera(35, 1, 0.005, 5);
    cam.up.set(0, 0, 1);

    const offRenderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    offRenderer.setSize(sizePx, sizePx);

    const radius = Math.max(unitPreview.heightM, 0.04) * 2.4;
    const targetZ = unitPreview.heightM * 0.45;
    const views: { elevationDeg: number; yawRad: number; canvas: HTMLCanvasElement }[] = [];

    for (const elevDeg of elevationsDeg) {
      const elev = (elevDeg * Math.PI) / 180;
      for (let k = 0; k < yawSteps; k++) {
        const yawRad = (2 * Math.PI * k) / yawSteps;
        cam.position.set(
          Math.cos(yawRad) * Math.cos(elev) * radius,
          Math.sin(yawRad) * Math.cos(elev) * radius,
          targetZ + Math.sin(elev) * radius,
        );
        cam.lookAt(0, 0, targetZ);
        offRenderer.render(tmpScene, cam);

        const copy = document.createElement('canvas');
        copy.width = sizePx;
        copy.height = sizePx;
        const ctx = copy.getContext('2d');
        ctx?.drawImage(offRenderer.domElement, 0, 0);
        views.push({ elevationDeg: elevDeg, yawRad, canvas: copy });
      }
    }

    offRenderer.dispose();
    return views;
  }

  resize(width?: number, height?: number): void {
    const w = Math.max(1, width ?? this.container.clientWidth);
    const h = Math.max(1, height ?? this.container.clientHeight);
    this.renderer.setSize(w, h);
    this.orbitCamera.aspect = w / h;
    this.orbitCamera.updateProjectionMatrix();
  }

  private startLoop(): void {
    const tick = () => {
      this.rafId = requestAnimationFrame(tick);
      if (this.syncFocusSpinRing) {
        this.syncFocusSpinRing.rotation.z += 0.02;
      }
      if (this.viewMode === 'orbit') {
        this.controls.update();
        this.renderer.render(this.scene, this.orbitCamera);
      } else if (this.activePose && this.activeIntrinsics) {
        this.renderer.render(this.scene, this.arCamera);
      } else {
        this.renderer.clear();
      }
    };
    tick();
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

function clearGroup(group: THREE.Group): void {
  while (group.children.length > 0) {
    group.remove(group.children[0]);
  }
}
