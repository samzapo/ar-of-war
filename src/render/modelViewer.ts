import * as THREE from 'three';
import * as THREE_WEBGPU from 'three/webgpu';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { PlacedUnit, TerrainPiece, UnitAssetMeta } from '../types/game';
import { createTerrainObject, createUnitObject } from './models';

/**
 * Lightweight studio turntable 3D inspector for inspecting scanned, imported, or built-in
 * miniature and terrain models (meshes and native Gaussian Splats) up close before deploying,
 * indexing, renaming, or deleting them.
 */
export class ModelPreviewViewer {
  private readonly container: HTMLElement;
  private renderer: THREE_WEBGPU.WebGPURenderer | null = null;
  private rendererReady = false;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(40, 1, 0.004, 10);
  private controls: OrbitControls | null = null;
  private readonly subjectGroup = new THREE.Group();
  private readonly gridGroup = new THREE.Group();
  private rafId = 0;
  private autoRotate = true;

  constructor(container: HTMLElement) {
    this.container = container;
    this.scene.background = new THREE.Color(0x0b111d);
    this.camera.up.set(0, 0, 1);

    const hemi = new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 1.15);
    hemi.position.set(0, 0, 2);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfff7ed, 1.4);
    key.position.set(0.6, -0.7, 1.1);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0x7dd3fc, 0.55);
    rim.position.set(-0.6, 0.8, 0.5);
    this.scene.add(rim);

    // Subtle 10 mm reference grid on Z = 0 floor.
    const grid = new THREE.GridHelper(0.3, 30, 0x38bdf8, 0x1e293b);
    grid.rotation.x = Math.PI / 2;
    this.gridGroup.add(grid);

    this.scene.add(this.gridGroup, this.subjectGroup);
  }

  private ensureRenderer(): void {
    if (this.renderer) return;
    this.renderer = new THREE_WEBGPU.WebGPURenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.container.innerHTML = '';
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.addEventListener('start', () => {
      this.autoRotate = false;
    });

    void this.renderer
      .init()
      .then(() => {
        this.rendererReady = true;
        this.resize();
      })
      .catch(() => {
        this.rendererReady = false;
      });
  }

  showUnitAsset(
    asset: UnitAssetMeta,
    glbScene?: THREE.Object3D | null,
    preserveCamera = false,
  ): [number, number, number] {
    const preview: PlacedUnit = {
      id: 'viewer-unit',
      siteId: 'viewer',
      assetId: asset.id,
      label: asset.name,
      xM: 0,
      yM: 0,
      zM: 0,
      yawRad: 0,
      baseId: asset.baseId,
      baseRotationDeg: asset.baseRotationDeg ?? 0,
      heightM: asset.heightM,
      footprintWidthM: asset.footprintWidthM,
      footprintDepthM: asset.footprintDepthM,
      colorHex: asset.colorHex,
      silhouette: asset.silhouette,
      glbHash: asset.glbHash,
      confidence: 1,
    };
    const obj = createUnitObject(preview, 'solid', false, false, glbScene);
    return this.mountSubject(obj, preserveCamera);
  }

  pauseAutoRotate(): void {
    this.autoRotate = false;
  }

  showTerrainPiece(
    piece: TerrainPiece,
    siteColorHex: string,
    glbScene?: THREE.Object3D | null,
  ): [number, number, number] {
    const centered: TerrainPiece = { ...piece, xM: 0, yM: 0, zM: 0, yawRad: 0 };
    const obj = createTerrainObject(centered, siteColorHex, 'solid', glbScene);
    return this.mountSubject(obj, false);
  }

  private mountSubject(obj: THREE.Object3D, preserveCamera: boolean): [number, number, number] {
    this.ensureRenderer();
    this.resize();
    while (this.subjectGroup.children.length > 0) {
      this.subjectGroup.remove(this.subjectGroup.children[0]);
    }
    this.subjectGroup.add(obj);
    obj.updateMatrixWorld(true);

    const box = new THREE.Box3().setFromObject(obj);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    if (!preserveCamera) {
      const maxDim = Math.max(size.x, size.y, size.z, 0.035);
      const dist = maxDim * 2.4;
      this.camera.position.set(center.x + dist * 0.72, center.y - dist * 0.78, center.z + dist * 0.52);
      this.controls!.target.set(center.x, center.y, Math.max(0.01, center.z));
      this.controls!.update();
      this.autoRotate = true;
    }
    this.startLoop();

    return [size.x, size.y, size.z];
  }

  resize(): void {
    if (!this.renderer) return;
    const w = Math.max(240, this.container.clientWidth || 320);
    const h = Math.max(200, this.container.clientHeight || 260);
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private startLoop(): void {
    cancelAnimationFrame(this.rafId);
    const tick = () => {
      this.rafId = requestAnimationFrame(tick);
      if (this.autoRotate) {
        this.subjectGroup.rotation.z += 0.008;
      }
      this.controls?.update();
      if (this.renderer && this.rendererReady) {
        this.renderer.render(this.scene, this.camera);
      }
    };
    tick();
  }

  stop(): void {
    cancelAnimationFrame(this.rafId);
    this.rafId = 0;
    this.subjectGroup.rotation.z = 0;
  }
}
