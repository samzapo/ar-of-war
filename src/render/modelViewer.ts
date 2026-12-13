import * as THREE from 'three';
import * as THREE_WEBGPU from 'three/webgpu';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { PlacedUnit, TerrainPiece, UnitAssetMeta } from '../types/game';
import { createTerrainObject, createUnitObject, isGaussianSplatNode } from './models';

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
  private active = false;
  private paused = false;
  private dirty = true;
  private readonly boundTick = () => this.tick();
  private readonly onVisibilityChange = () => {
    if (typeof document === 'undefined') return;
    this.setPaused(document.visibilityState === 'hidden');
  };
  private readonly onPageHide = () => {
    this.setPaused(true);
  };
  private readonly onPageShow = () => {
    if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
      this.setPaused(false);
    }
  };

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
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.onVisibilityChange);
      this.paused = document.visibilityState === 'hidden';
    }
    if (typeof window !== 'undefined') {
      window.addEventListener('pagehide', this.onPageHide);
      window.addEventListener('pageshow', this.onPageShow);
    }
  }

  private ensureRenderer(): void {
    if (this.renderer) return;
    const isMobile =
      typeof window !== 'undefined' &&
      (Boolean(window.matchMedia?.('(pointer: coarse)')?.matches) ||
        Math.min(window.screen?.width || 9999, window.screen?.height || 9999) <= 768);
    this.renderer = new THREE_WEBGPU.WebGPURenderer({
      antialias: !isMobile,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isMobile ? 1.5 : 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.container.innerHTML = '';
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.addEventListener('start', () => {
      this.autoRotate = false;
      this.requestRender();
    });
    this.controls.addEventListener('change', () => {
      this.requestRender();
    });

    void this.renderer
      .init()
      .then(() => {
        this.rendererReady = true;
        this.resize();
        this.requestRender();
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
    this.clearSubject();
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
    this.active = true;
    this.requestRender();

    return [size.x, size.y, size.z];
  }

  private clearSubject(): void {
    while (this.subjectGroup.children.length > 0) {
      const child = this.subjectGroup.children[0];
      this.subjectGroup.remove(child);
      child.traverse((node) => {
        if (isGaussianSplatNode(node)) {
          node.geometry?.dispose();
          const mat = node.material;
          if (Array.isArray(mat)) mat.forEach((m) => m?.dispose());
          else mat?.dispose();
          if (node.userData?.__ownsSplatGeometry) {
            node.splatGeometry?.dispose();
          }
        }
      });
    }
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
    if (paused) {
      if (this.rafId !== 0) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
      return;
    }
    if (this.active) {
      this.requestRender();
    }
  }

  requestRender(): void {
    this.dirty = true;
    if (!this.active || this.paused || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) {
      return;
    }
    if (this.rafId === 0) {
      this.rafId = requestAnimationFrame(this.boundTick);
    }
  }

  resize(): void {
    if (!this.renderer) return;
    const w = Math.max(240, this.container.clientWidth || 320);
    const h = Math.max(200, this.container.clientHeight || 260);
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.active) this.requestRender();
  }

  private tick(): void {
    this.rafId = 0;
    if (!this.active || this.paused || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) {
      return;
    }
    if (this.autoRotate) {
      this.subjectGroup.rotation.z += 0.008;
      this.dirty = true;
    }
    const moved = Boolean(this.controls?.update());
    if (this.renderer && this.rendererReady && (moved || this.dirty)) {
      this.dirty = false;
      this.renderer.render(this.scene, this.camera);
    }
    if ((this.autoRotate || moved || this.dirty || !this.rendererReady) && !this.paused && this.rafId === 0) {
      this.rafId = requestAnimationFrame(this.boundTick);
    }
  }

  stop(): void {
    this.active = false;
    if (this.rafId !== 0) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    this.subjectGroup.rotation.z = 0;
  }

  dispose(): void {
    this.stop();
    this.clearSubject();
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.onVisibilityChange);
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('pagehide', this.onPageHide);
      window.removeEventListener('pageshow', this.onPageShow);
    }
    this.controls?.dispose();
    this.renderer?.dispose();
    this.renderer?.domElement.remove();
  }
}
