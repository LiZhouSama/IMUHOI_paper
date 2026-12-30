import * as THREE from 'three';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { getMeshFileUrl } from '../net/api';
import type { ObjectPosSource } from '../types/protocol';

function buildTriadGroup(
  axisLength: number,
  radius: number,
  translucent: boolean,
  overrideColorHex?: number
): THREE.Group {
  const group = new THREE.Group();
  const colors = overrideColorHex
    ? [overrideColorHex, overrideColorHex, overrideColorHex]
    : [0xf43f5e, 0x10b981, 0x38bdf8]; // X=Rose, Y=Emerald, Z=SkyCyan

  const dirs: ReadonlyArray<[number, number, number]> = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  const shaftLen = axisLength * 0.78;
  const headLen = axisLength * 0.22;
  const shaftGeo = new THREE.CylinderGeometry(radius, radius, shaftLen, 12);
  const headGeo = new THREE.ConeGeometry(radius * 2.55, headLen, 14);

  for (let i = 0; i < 3; i++) {
    const mat = translucent
      ? new THREE.MeshBasicMaterial({
          color: colors[i],
          transparent: true,
          opacity: 0.62,
          wireframe: false,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: colors[i],
          emissive: colors[i],
          emissiveIntensity: 0.45,
          roughness: 0.3,
          metalness: 0.45,
        });

    const axisGroup = new THREE.Group();
    const shaft = new THREE.Mesh(shaftGeo, mat);
    shaft.position.y = shaftLen * 0.5;
    const head = new THREE.Mesh(headGeo, mat);
    head.position.y = shaftLen + headLen * 0.5;
    axisGroup.add(shaft, head);

    const dir = new THREE.Vector3(dirs[i][0], dirs[i][1], dirs[i][2]);
    axisGroup.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    group.add(axisGroup);
  }

  return group;
}

export class ObjectView {
  public readonly root = new THREE.Group();

  // Primary measured / calibrated object group
  private readonly primaryGroup = new THREE.Group();
  private readonly noMeshGroup = new THREE.Group();
  private readonly loadedMeshContainer = new THREE.Group();
  private readonly compactTriad: THREE.Group;

  // Verify lockstep overlay: translucent cyan predicted rigid-grasp triad (R_WH @ G0)
  private readonly verifyPredGroup = new THREE.Group();
  private readonly verifyHaloMat: THREE.MeshBasicMaterial;

  // Anchor marker on floor / confirmed anchor ring
  private readonly anchorGroup = new THREE.Group();
  private readonly anchorDropLine: THREE.Line;
  private readonly anchorDropDistances: THREE.Float32BufferAttribute;
  private readonly anchorRingMat: THREE.MeshBasicMaterial;

  // IMUHOI++ AI predicted object + trajectory ribbons (playback & rolling live trail)
  private readonly predObjGroup = new THREE.Group();
  private readonly predMeshContainer = new THREE.Group();
  private readonly predOrb: THREE.Mesh;
  private predTrailLine: THREE.Line | null = null;
  private readonly liveTrailMaxPoints = 120;
  private readonly liveTrailArray = new Float32Array(120 * 3);
  private readonly liveTrailAttr: THREE.BufferAttribute;
  private readonly liveTrailLine: THREE.Line;
  private liveTrailPoints: Array<[number, number, number]> = [];

  private currentMeshPath: string | null = null;
  private currentMeshScale = 1.0;
  private meshCache = new Map<string, THREE.Object3D>();
  private loadingToken = 0;
  private disposed = false;

  private readonly objLoader = new OBJLoader();
  private readonly stlLoader = new STLLoader();
  private readonly gltfLoader = new GLTFLoader();

  private readonly primaryMaterial = new THREE.MeshPhysicalMaterial({
    color: 0xf59e0b,
    emissive: 0x451a03,
    emissiveIntensity: 0.25,
    roughness: 0.36,
    metalness: 0.28,
    clearcoat: 0.35,
  });

  private readonly predMaterial = new THREE.MeshPhysicalMaterial({
    color: 0xa78bfa,
    emissive: 0x7c3aed,
    emissiveIntensity: 0.45,
    roughness: 0.25,
    metalness: 0.15,
    transparent: true,
    opacity: 0.48,
    depthWrite: false,
  });

  constructor() {
    this.root.name = 'ObjectViewRoot';

    // 1. "No Mesh (Point + Triad)" default centerpiece
    const orbMat = new THREE.MeshPhysicalMaterial({
      color: 0xf59e0b,
      emissive: 0xd97706,
      emissiveIntensity: 0.65,
      roughness: 0.22,
      metalness: 0.5,
      clearcoat: 0.6,
    });
    const coreOrb = new THREE.Mesh(new THREE.SphereGeometry(0.032, 24, 24), orbMat);
    const orbitRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.062, 0.0032, 12, 48),
      new THREE.MeshBasicMaterial({
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.55,
      })
    );
    orbitRing.rotation.x = Math.PI * 0.5;
    const largeTriad = buildTriadGroup(0.24, 0.0065, false);
    this.noMeshGroup.add(coreOrb, orbitRing, largeTriad);

    // Subtle triad always shown on loaded meshes too
    this.compactTriad = buildTriadGroup(0.18, 0.0045, false);
    this.compactTriad.visible = false;

    this.primaryGroup.add(this.noMeshGroup, this.loadedMeshContainer, this.compactTriad);
    this.root.add(this.primaryGroup);

    // 2. Verify Lockstep Predicted Rigid-Grasp Triad (translucent cyan + diagnostic ring)
    const predTriad = buildTriadGroup(0.27, 0.0085, true, 0x22d3ee);
    this.verifyHaloMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.65,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const verifyRing = new THREE.Mesh(new THREE.RingGeometry(0.082, 0.098, 40), this.verifyHaloMat);
    verifyRing.rotation.x = Math.PI * 0.5;
    const verifyRing2 = verifyRing.clone();
    verifyRing2.rotation.x = 0;
    this.verifyPredGroup.add(predTriad, verifyRing, verifyRing2);
    this.verifyPredGroup.visible = false;
    this.root.add(this.verifyPredGroup);

    // 3. Anchor indicator (confirmed_init / ghost_anchor)
    this.anchorRingMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.62,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const anchorRing = new THREE.Mesh(new THREE.RingGeometry(0.075, 0.092, 40), this.anchorRingMat);
    anchorRing.rotation.x = -Math.PI * 0.5;
    const anchorCenter = new THREE.Mesh(
      new THREE.SphereGeometry(0.012, 16, 16),
      this.anchorRingMat
    );
    this.anchorGroup.add(anchorRing, anchorCenter);
    this.anchorGroup.visible = false;
    this.root.add(this.anchorGroup);

    const dropGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, 0),
    ]);
    this.anchorDropDistances = new THREE.Float32BufferAttribute(new Float32Array([0, 0]), 1);
    dropGeo.setAttribute('lineDistance', this.anchorDropDistances);
    const dropMat = new THREE.LineDashedMaterial({
      color: 0xf59e0b,
      dashSize: 0.03,
      gapSize: 0.025,
      transparent: true,
      opacity: 0.65,
    });
    this.anchorDropLine = new THREE.Line(dropGeo, dropMat);
    this.anchorDropLine.visible = false;
    this.root.add(this.anchorDropLine);

    // 4. IMUHOI++ Predicted Object (translucent violet mesh/orb + 3D trail)
    this.predOrb = new THREE.Mesh(
      new THREE.SphereGeometry(0.042, 24, 24),
      this.predMaterial
    );
    const predAxis = buildTriadGroup(0.16, 0.004, true, 0xa78bfa);
    this.predObjGroup.add(this.predOrb, this.predMeshContainer, predAxis);
    this.predObjGroup.visible = false;
    this.root.add(this.predObjGroup);

    // Pre-allocated rolling live 3D predicted trajectory trail (120 points, zero per-frame alloc)
    const liveTrailGeo = new THREE.BufferGeometry();
    this.liveTrailAttr = new THREE.BufferAttribute(this.liveTrailArray, 3);
    liveTrailGeo.setAttribute('position', this.liveTrailAttr);
    liveTrailGeo.setDrawRange(0, 0);
    const liveTrailMat = new THREE.LineBasicMaterial({
      color: 0xa78bfa,
      transparent: true,
      opacity: 0.82,
    });
    this.liveTrailLine = new THREE.Line(liveTrailGeo, liveTrailMat);
    this.liveTrailLine.frustumCulled = false;
    this.liveTrailLine.visible = false;
    this.root.add(this.liveTrailLine);
  }

  public setMesh(meshPath: string | null, scale = 1.0): void {
    const normalizedPath = meshPath && meshPath.trim().length > 0 ? meshPath.trim() : null;
    const safeScale = Number.isFinite(scale) && scale > 0 ? scale : 1.0;

    if (normalizedPath === this.currentMeshPath) {
      if (Math.abs(safeScale - this.currentMeshScale) > 1e-5) {
        this.currentMeshScale = safeScale;
        this.loadedMeshContainer.scale.setScalar(safeScale);
        this.predMeshContainer.scale.setScalar(safeScale);
      }
      return;
    }

    this.currentMeshPath = normalizedPath;
    this.currentMeshScale = safeScale;
    this.loadingToken += 1;
    const token = this.loadingToken;

    this.clearMeshContainers();

    if (!normalizedPath) {
      this.noMeshGroup.visible = true;
      this.compactTriad.visible = false;
      this.predOrb.visible = true;
      return;
    }

    const cached = this.meshCache.get(normalizedPath);
    if (cached) {
      this.installLoadedObject(cached, safeScale);
      return;
    }

    // Show Point+Triad while loading asynchronously
    this.noMeshGroup.visible = true;
    this.compactTriad.visible = false;

    const url = getMeshFileUrl(normalizedPath);
    const lower = normalizedPath.toLowerCase();

    const onLoaded = (obj: THREE.Object3D) => {
      if (this.disposed) {
        this.disposeSubtree(obj);
        return;
      }
      if (token !== this.loadingToken) {
        this.meshCache.set(normalizedPath, obj);
        return;
      }
      this.meshCache.set(normalizedPath, obj);
      this.installLoadedObject(obj, this.currentMeshScale);
    };

    const onError = () => {
      if (this.disposed || token !== this.loadingToken) return;
      this.noMeshGroup.visible = true;
      this.compactTriad.visible = false;
      this.predOrb.visible = true;
    };

    if (lower.endsWith('.stl')) {
      this.stlLoader.load(
        url,
        (geo) => {
          geo.computeVertexNormals();
          const mesh = new THREE.Mesh(geo, this.primaryMaterial);
          onLoaded(mesh);
        },
        undefined,
        onError
      );
    } else if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
      this.gltfLoader.load(
        url,
        (gltf) => {
          onLoaded(gltf.scene);
        },
        undefined,
        onError
      );
    } else {
      this.objLoader.load(
        url,
        (obj) => {
          onLoaded(obj);
        },
        undefined,
        onError
      );
    }
  }

  private clearMeshContainers(): void {
    this.loadedMeshContainer.clear();
    this.predMeshContainer.clear();
  }

  private installLoadedObject(source: THREE.Object3D, scale: number): void {
    this.clearMeshContainers();

    const primaryClone = source.clone(true);
    primaryClone.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const m = child as THREE.Mesh;
        if (!m.geometry.attributes.normal) {
          m.geometry.computeVertexNormals();
        }
        m.material = this.primaryMaterial;
        m.castShadow = true;
        m.receiveShadow = true;
      }
    });
    this.loadedMeshContainer.add(primaryClone);
    this.loadedMeshContainer.scale.setScalar(scale);

    const predClone = source.clone(true);
    predClone.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const m = child as THREE.Mesh;
        m.material = this.predMaterial;
        m.castShadow = false;
        m.receiveShadow = false;
      }
    });
    this.predMeshContainer.add(predClone);
    this.predMeshContainer.scale.setScalar(scale);

    this.noMeshGroup.visible = false;
    this.compactTriad.visible = true;
    this.predOrb.visible = false;
  }

  public updatePrimary(params: {
    visible: boolean;
    pos: [number, number, number] | null;
    quatXyzw: [number, number, number, number];
    posSource: ObjectPosSource;
    anchorPos: [number, number, number] | null;
  }): void {
    const { visible, pos, quatXyzw, posSource, anchorPos } = params;

    if (!visible || !pos) {
      this.primaryGroup.visible = false;
      this.anchorGroup.visible = false;
      this.anchorDropLine.visible = false;
      return;
    }

    this.primaryGroup.visible = true;
    this.primaryGroup.position.set(pos[0], pos[1], pos[2]);
    this.primaryGroup.quaternion.set(
      quatXyzw[0],
      quatXyzw[1],
      quatXyzw[2],
      quatXyzw[3]
    ).normalize();

    const showAnchor =
      (posSource === 'confirmed_init' || posSource === 'ghost_anchor') &&
      (anchorPos !== null || pos !== null);

    if (showAnchor) {
      const a = anchorPos ?? pos;
      this.anchorGroup.visible = true;
      this.anchorGroup.position.set(a[0], 0.004, a[2]);
      this.anchorRingMat.color.setHex(
        posSource === 'ghost_anchor' ? 0xf59e0b : 0x10b981
      );

      this.anchorDropLine.visible = true;
      const linePositions = this.anchorDropLine.geometry.attributes
        .position as THREE.BufferAttribute;
      linePositions.setXYZ(0, a[0], a[1], a[2]);
      linePositions.setXYZ(1, a[0], 0.004, a[2]);
      linePositions.needsUpdate = true;
      this.anchorDropDistances.setX(0, 0);
      this.anchorDropDistances.setX(1, Math.abs(a[1] - 0.004));
      this.anchorDropDistances.needsUpdate = true;
    } else {
      this.anchorGroup.visible = false;
      this.anchorDropLine.visible = false;
    }
  }

  public updateVerifyLockstep(params: {
    locked: boolean;
    pos: [number, number, number] | null;
    predQuatXyzw: [number, number, number, number] | null;
    graspErrDeg: number | null;
  }): void {
    const { locked, pos, predQuatXyzw, graspErrDeg } = params;
    if (!locked || !pos || !predQuatXyzw) {
      this.verifyPredGroup.visible = false;
      return;
    }

    this.verifyPredGroup.visible = true;
    this.verifyPredGroup.position.set(pos[0], pos[1], pos[2]);
    this.verifyPredGroup.quaternion
      .set(predQuatXyzw[0], predQuatXyzw[1], predQuatXyzw[2], predQuatXyzw[3])
      .normalize();

    const err = graspErrDeg ?? 0;
    if (err <= 3.0) {
      this.verifyHaloMat.color.setHex(0x10b981);
    } else if (err <= 8.0) {
      this.verifyHaloMat.color.setHex(0xf59e0b);
    } else {
      this.verifyHaloMat.color.setHex(0xf43f5e);
    }
  }

  public setPredTrajectory(points: number[][] | null): void {
    if (this.predTrailLine) {
      this.root.remove(this.predTrailLine);
      this.predTrailLine.geometry.dispose();
      (this.predTrailLine.material as THREE.Material).dispose();
      this.predTrailLine = null;
    }

    if (!points || points.length < 2) return;

    const vecs = points.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    const geo = new THREE.BufferGeometry().setFromPoints(vecs);
    const mat = new THREE.LineBasicMaterial({
      color: 0xa78bfa,
      transparent: true,
      opacity: 0.72,
    });
    this.predTrailLine = new THREE.Line(geo, mat);
    this.root.add(this.predTrailLine);
  }

  public pushLivePredTrailPoint(pos: [number, number, number]): void {
    const pts = this.liveTrailPoints;
    if (pts.length > 0) {
      const last = pts[pts.length - 1];
      const dx = pos[0] - last[0];
      const dy = pos[1] - last[1];
      const dz = pos[2] - last[2];
      if (dx * dx + dy * dy + dz * dz < 1e-6) {
        return;
      }
    }
    if (pts.length >= this.liveTrailMaxPoints) {
      pts.shift();
    }
    pts.push([pos[0], pos[1], pos[2]]);

    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const b = i * 3;
      this.liveTrailArray[b] = p[0];
      this.liveTrailArray[b + 1] = p[1];
      this.liveTrailArray[b + 2] = p[2];
    }
    this.liveTrailAttr.needsUpdate = true;
    this.liveTrailLine.geometry.setDrawRange(0, pts.length);
  }

  public clearLivePredTrail(): void {
    if (this.liveTrailPoints.length === 0 && !this.liveTrailLine.visible) return;
    this.liveTrailPoints = [];
    this.liveTrailLine.geometry.setDrawRange(0, 0);
    this.liveTrailLine.visible = false;
  }

  public updatePredObject(
    visible: boolean,
    pos: [number, number, number] | null,
    quatXyzw: [number, number, number, number] | null,
    useLiveTrail = false
  ): void {
    if (!visible || !pos) {
      this.predObjGroup.visible = false;
      if (this.predTrailLine) this.predTrailLine.visible = false;
      this.liveTrailLine.visible = false;
      return;
    }
    this.predObjGroup.visible = true;
    if (useLiveTrail) {
      if (this.predTrailLine) this.predTrailLine.visible = false;
      this.liveTrailLine.visible = this.liveTrailPoints.length >= 2;
    } else {
      this.liveTrailLine.visible = false;
      if (this.predTrailLine) this.predTrailLine.visible = true;
    }
    this.predObjGroup.position.set(pos[0], pos[1], pos[2]);
    if (quatXyzw) {
      this.predObjGroup.quaternion
        .set(quatXyzw[0], quatXyzw[1], quatXyzw[2], quatXyzw[3])
        .normalize();
    }
  }

  public getPrimaryPosition(): THREE.Vector3 | null {
    if (!this.primaryGroup.visible) return null;
    return this.primaryGroup.position.clone();
  }

  public setVisible(visible: boolean): void {
    this.root.visible = visible;
  }

  private disposeSubtree(obj: THREE.Object3D): void {
    const geos = new Set<THREE.BufferGeometry>();
    const mats = new Set<THREE.Material>();
    obj.traverse((child) => {
      const m = child as THREE.Mesh;
      if (m.geometry) geos.add(m.geometry);
      if (Array.isArray(m.material)) {
        m.material.forEach((mat) => {
          if (mat) mats.add(mat);
        });
      } else if (m.material) {
        mats.add(m.material);
      }
    });
    geos.forEach((g) => g.dispose());
    mats.forEach((mat) => mat.dispose());
  }

  public dispose(): void {
    this.disposed = true;
    this.loadingToken += 1;

    const geos = new Set<THREE.BufferGeometry>();
    const mats = new Set<THREE.Material>([
      this.primaryMaterial,
      this.predMaterial,
      this.verifyHaloMat,
      this.anchorRingMat,
    ]);

    const collect = (obj: THREE.Object3D) => {
      obj.traverse((child) => {
        const m = child as THREE.Mesh;
        if (m.geometry) geos.add(m.geometry);
        if (Array.isArray(m.material)) {
          m.material.forEach((mat) => {
            if (mat) mats.add(mat);
          });
        } else if (m.material) {
          mats.add(m.material);
        }
      });
    };

    collect(this.root);
    this.meshCache.forEach((cachedObj) => collect(cachedObj));
    this.meshCache.clear();
    this.clearMeshContainers();

    if (this.predTrailLine) {
      this.root.remove(this.predTrailLine);
      this.predTrailLine = null;
    }

    geos.forEach((g) => g.dispose());
    mats.forEach((mat) => mat.dispose());
  }
}
