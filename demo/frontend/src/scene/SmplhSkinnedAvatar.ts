import * as THREE from 'three';
import type { SmplhTemplate } from '../types/protocol';

export type AvatarStyle = 'xsens' | 'imuhoi_pred';

// Exact 17 physical Xsens MTw tracker placements matching XSENS_17_TRACKER_IDS:
// [1, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22]
// Limb straps sit cleanly at bone midpoints (parentJoint -> midChildJoint) + anatomical surface offset.
interface Tracker17Spec {
  parentJoint: number;
  midChildJoint?: number;
  offset: [number, number, number];
  isSparse6: boolean;
  sparse6Idx?: number; // maps into imu6 [Pelvis, LShank, RShank, Head, LForearm, RForearm]
}

const TRACKER_17_SPECS: ReadonlyArray<Tracker17Spec> = [
  { parentJoint: 0, offset: [0, 0.02, 0.135], isSparse6: true, sparse6Idx: 0 },                  // 0: Pelvis (1) [SPARSE6] front belt
  { parentJoint: 9, offset: [0, 0.03, 0.135], isSparse6: false },                                // 1: T8 Chest (5) front sternum
  { parentJoint: 15, offset: [0, 0.05, 0.11], isSparse6: true, sparse6Idx: 3 },                  // 2: Head (7) [SPARSE6] forehead band
  { parentJoint: 14, offset: [-0.03, 0.075, 0.04], isSparse6: false },                           // 3: R-Shoulder (8) top-front right shoulder
  { parentJoint: 17, midChildJoint: 19, offset: [0, 0.06, 0.055], isSparse6: false },            // 4: R-UpperArm (9) outer-front bicep
  { parentJoint: 19, midChildJoint: 21, offset: [0, 0.048, 0.048], isSparse6: true, sparse6Idx: 5 }, // 5: R-Forearm (10) [SPARSE6] outer-front forearm
  { parentJoint: 40, offset: [0, 0.032, 0.0], isSparse6: false },                                // 6: R-Hand (11) dorsum of hand
  { parentJoint: 13, offset: [0.03, 0.075, 0.04], isSparse6: false },                            // 7: L-Shoulder (12) top-front left shoulder
  { parentJoint: 16, midChildJoint: 18, offset: [0, 0.06, 0.055], isSparse6: false },            // 8: L-UpperArm (13) outer-front bicep
  { parentJoint: 18, midChildJoint: 20, offset: [0, 0.048, 0.048], isSparse6: true, sparse6Idx: 4 }, // 9: L-Forearm (14) [SPARSE6] outer-front forearm
  { parentJoint: 25, offset: [0, 0.032, 0.0], isSparse6: false },                                // 10: L-Hand (15) dorsum of hand
  { parentJoint: 2, midChildJoint: 5, offset: [-0.065, 0.0, 0.085], isSparse6: false },          // 11: R-UpperLeg (16) outer-front right thigh
  { parentJoint: 5, midChildJoint: 8, offset: [-0.035, 0.0, 0.072], isSparse6: true, sparse6Idx: 2 }, // 12: R-LowerLeg (17) [SPARSE6] front-outer right shin
  { parentJoint: 11, offset: [0, 0.042, 0.02], isSparse6: false },                               // 13: R-Foot (18) top of foot
  { parentJoint: 1, midChildJoint: 4, offset: [0.065, 0.0, 0.085], isSparse6: false },           // 14: L-UpperLeg (20) outer-front left thigh
  { parentJoint: 4, midChildJoint: 7, offset: [0.035, 0.0, 0.072], isSparse6: true, sparse6Idx: 1 }, // 15: L-LowerLeg (21) [SPARSE6] front-outer left shin
  { parentJoint: 10, offset: [0, 0.042, 0.02], isSparse6: false },                               // 16: L-Foot (22) top of foot
];

function flattenVecArray(data: number[][] | number[], stride: number): Float32Array {
  if (data.length === 0) return new Float32Array(0);
  if (typeof data[0] === 'number') {
    return Float32Array.from(data as number[]);
  }
  const nested = data as number[][];
  const out = new Float32Array(nested.length * stride);
  for (let i = 0; i < nested.length; i++) {
    const row = nested[i];
    const base = i * stride;
    for (let k = 0; k < stride; k++) {
      out[base + k] = row[k] ?? 0;
    }
  }
  return out;
}

function flattenIndexArray(data: number[][] | number[], stride: number): Uint32Array {
  if (data.length === 0) return new Uint32Array(0);
  if (typeof data[0] === 'number') {
    return Uint32Array.from(data as number[]);
  }
  const nested = data as number[][];
  const out = new Uint32Array(nested.length * stride);
  for (let i = 0; i < nested.length; i++) {
    const row = nested[i];
    const base = i * stride;
    for (let k = 0; k < stride; k++) {
      out[base + k] = row[k] ?? 0;
    }
  }
  return out;
}

function flattenUint16Array(data: number[][] | number[], stride: number): Uint16Array {
  if (data.length === 0) return new Uint16Array(0);
  if (typeof data[0] === 'number') {
    return Uint16Array.from(data as number[]);
  }
  const nested = data as number[][];
  const out = new Uint16Array(nested.length * stride);
  for (let i = 0; i < nested.length; i++) {
    const row = nested[i];
    const base = i * stride;
    for (let k = 0; k < stride; k++) {
      out[base + k] = row[k] ?? 0;
    }
  }
  return out;
}

function disposeObject3DResources(obj: THREE.Object3D): void {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  obj.traverse((child) => {
    const meshLike = child as THREE.Mesh;
    if (meshLike.geometry) {
      geometries.add(meshLike.geometry);
    }
    const mat = meshLike.material;
    if (Array.isArray(mat)) {
      mat.forEach((m) => {
        if (m) materials.add(m);
      });
    } else if (mat) {
      materials.add(mat);
    }
  });
  geometries.forEach((g) => g.dispose());
  materials.forEach((m) => m.dispose());
}

export class SmplhSkinnedAvatar {
  public readonly root = new THREE.Group();
  private readonly style: AvatarStyle;

  private skinnedMesh: THREE.SkinnedMesh | null = null;
  private wireframeMesh: THREE.SkinnedMesh | null = null;
  private skeletonHelper: THREE.SkeletonHelper | null = null;
  private fallbackGroup: THREE.Group | null = null;

  private bones: THREE.Bone[] = [];
  private restRootPos = new THREE.Vector3(0, 0, 0);
  private restFloorOffsetY = 0;
  private hasLivePose = false;

  private tracker17Nodes: Array<{
    group: THREE.Group;
    core: THREE.Mesh;
    halo: THREE.Mesh | null;
    coreMat: THREE.MeshStandardMaterial;
    haloMat: THREE.MeshBasicMaterial | null;
    isSparse6: boolean;
    sparse6Idx?: number;
  }> = [];

  private palmAnchors: Array<{
    group: THREE.Group;
    ringMat: THREE.MeshBasicMaterial;
  }> = [];

  private showWireframe = false;
  private showSkeleton = false;
  private showImu6 = true;
  private palmIndices: [number, number] = [25, 40];

  constructor(style: AvatarStyle) {
    this.style = style;
    this.root.name = style === 'xsens' ? 'AvatarXsens' : 'AvatarImuhoiPred';
    this.buildFallbackMannequin();
  }

  private buildFallbackMannequin(): void {
    const group = new THREE.Group();
    const isPred = this.style === 'imuhoi_pred';

    const bodyMat = isPred
      ? new THREE.MeshStandardMaterial({
          color: 0x8b5cf6,
          emissive: 0x22d3ee,
          emissiveIntensity: 0.25,
          transparent: true,
          opacity: 0.35,
          roughness: 0.3,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: 0x94a3b8,
          emissive: 0x0f172a,
          emissiveIntensity: 0.15,
          roughness: 0.48,
          metalness: 0.12,
        });

    const addLimb = (
      radiusTop: number,
      radiusBottom: number,
      length: number,
      x: number,
      y: number,
      z: number,
      rz = 0
    ) => {
      const geo = new THREE.CapsuleGeometry((radiusTop + radiusBottom) * 0.5, Math.max(0.02, length - radiusTop - radiusBottom), 8, 16);
      const m = new THREE.Mesh(geo, bodyMat);
      m.position.set(x, y, z);
      m.rotation.z = rz;
      m.castShadow = !isPred;
      m.receiveShadow = !isPred;
      group.add(m);
    };

    // Sculpted neutral T-pose studio placeholder standing on y = 0
    // Head
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.105, 24, 24), bodyMat);
    head.position.set(0, 1.62, 0.01);
    head.scale.set(0.92, 1.08, 0.98);
    head.castShadow = !isPred;
    group.add(head);

    // Neck & Torso & Pelvis
    addLimb(0.05, 0.055, 0.12, 0, 1.48, 0);
    addLimb(0.14, 0.125, 0.42, 0, 1.24, 0);
    addLimb(0.135, 0.12, 0.18, 0, 0.96, 0);

    // Legs
    addLimb(0.072, 0.055, 0.43, 0.095, 0.69, 0);
    addLimb(0.072, 0.055, 0.43, -0.095, 0.69, 0);
    addLimb(0.052, 0.04, 0.43, 0.095, 0.27, 0);
    addLimb(0.052, 0.04, 0.43, -0.095, 0.27, 0);

    // Feet
    const footGeo = new THREE.BoxGeometry(0.085, 0.055, 0.21);
    const lFoot = new THREE.Mesh(footGeo, bodyMat);
    lFoot.position.set(0.095, 0.028, 0.045);
    const rFoot = new THREE.Mesh(footGeo, bodyMat);
    rFoot.position.set(-0.095, 0.028, 0.045);
    group.add(lFoot, rFoot);

    // Arms (relaxed A-pose)
    addLimb(0.048, 0.04, 0.3, 0.26, 1.32, 0, 1.15);
    addLimb(0.048, 0.04, 0.3, -0.26, 1.32, 0, -1.15);
    addLimb(0.038, 0.03, 0.28, 0.47, 1.18, 0, 1.15);
    addLimb(0.038, 0.03, 0.28, -0.47, 1.18, 0, -1.15);

    this.fallbackGroup = group;
    this.root.add(group);
  }

  public loadTemplate(template: SmplhTemplate): void {
    // Clean up existing template meshes/fallback
    if (this.fallbackGroup) {
      this.root.remove(this.fallbackGroup);
      disposeObject3DResources(this.fallbackGroup);
      this.fallbackGroup = null;
    }
    this.disposeTemplateObjects();

    const positions = flattenVecArray(template.vertices, 3);
    const indices = flattenIndexArray(template.faces, 3);
    const skinIndices = flattenUint16Array(template.skin_indices, 4);
    const skinWeights = flattenVecArray(template.skin_weights, 4);

    // Renormalize top-4 skin weights per vertex for exact GPU LBS partition of unity
    const numVerts = positions.length / 3;
    let minY = Infinity;
    for (let i = 0; i < numVerts; i++) {
      const y = positions[i * 3 + 1];
      if (y < minY) minY = y;

      const b = i * 4;
      const sum =
        skinWeights[b] + skinWeights[b + 1] + skinWeights[b + 2] + skinWeights[b + 3];
      if (sum > 1e-6) {
        const inv = 1.0 / sum;
        skinWeights[b] *= inv;
        skinWeights[b + 1] *= inv;
        skinWeights[b + 2] *= inv;
        skinWeights[b + 3] *= inv;
      } else {
        skinWeights[b] = 1.0;
        skinWeights[b + 1] = 0;
        skinWeights[b + 2] = 0;
        skinWeights[b + 3] = 0;
      }
    }
    this.restFloorOffsetY = Number.isFinite(minY) ? -minY : 0;

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
    geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));
    geometry.computeVertexNormals();

    // Build exact 52-bone SMPL-H Skeleton hierarchy
    const jointsRest = template.joints_rest;
    const parents = template.parents;
    const numJoints = jointsRest.length;

    const bones: THREE.Bone[] = new Array(numJoints);
    for (let j = 0; j < numJoints; j++) {
      const bone = new THREE.Bone();
      bone.name = template.joint_names?.[j] ?? `joint_${j}`;
      bones[j] = bone;
    }

    this.restRootPos.set(jointsRest[0][0], jointsRest[0][1], jointsRest[0][2]);
    bones[0].position.copy(this.restRootPos);

    for (let j = 1; j < numJoints; j++) {
      const p = parents[j];
      const parentIdx = p >= 0 && p < numJoints ? p : 0;
      bones[parentIdx].add(bones[j]);
      bones[j].position.set(
        jointsRest[j][0] - jointsRest[parentIdx][0],
        jointsRest[j][1] - jointsRest[parentIdx][1],
        jointsRest[j][2] - jointsRest[parentIdx][2]
      );
    }

    // Bind in identity rest pose so boneInverses[j] = T(-J_rest[j])
    bones[0].updateMatrixWorld(true);
    const skeleton = new THREE.Skeleton(bones);

    const isPred = this.style === 'imuhoi_pred';
    const mainMaterial = isPred
      ? new THREE.MeshStandardMaterial({
          color: 0xa78bfa,
          emissive: 0x38bdf8,
          emissiveIntensity: 0.32,
          roughness: 0.28,
          metalness: 0.1,
          transparent: true,
          opacity: 0.44,
          depthWrite: false,
          side: THREE.DoubleSide,
        })
      : new THREE.MeshStandardMaterial({
          color: 0xcbd5e1,
          emissive: 0x0c1624,
          emissiveIntensity: 0.22,
          roughness: 0.45,
          metalness: 0.1,
        });

    const mesh = new THREE.SkinnedMesh(geometry, mainMaterial);
    mesh.castShadow = !isPred;
    mesh.receiveShadow = !isPred;
    mesh.frustumCulled = false;
    mesh.add(bones[0]);
    mesh.bind(skeleton);

    this.skinnedMesh = mesh;
    this.bones = bones;
    this.root.add(mesh);

    // Optional wireframe overlay sharing the exact same skeleton
    const wireMat = new THREE.MeshBasicMaterial({
      color: isPred ? 0xc4b5fd : 0x22d3ee,
      wireframe: true,
      transparent: true,
      opacity: isPred ? 0.28 : 0.14,
      depthWrite: false,
    });
    const wireMesh = new THREE.SkinnedMesh(geometry, wireMat);
    wireMesh.frustumCulled = false;
    wireMesh.bind(skeleton, mesh.bindMatrix);
    wireMesh.visible = this.showWireframe;
    this.wireframeMesh = wireMesh;
    this.root.add(wireMesh);

    // Optional bone-stick skeleton helper
    const helper = new THREE.SkeletonHelper(bones[0]);
    const helperMat = helper.material as THREE.LineBasicMaterial;
    helperMat.color.setHex(isPred ? 0xa78bfa : 0x22d3ee);
    helperMat.transparent = true;
    helperMat.opacity = 0.72;
    helperMat.depthTest = false;
    helper.visible = this.showSkeleton;
    this.skeletonHelper = helper;
    this.root.add(helper);

    // Attach all 17 physical Xsens MTw beacons + L/R Palm MCP anchors on the primary Xsens avatar
    if (!isPred) {
      this.attachTrackers17();

      this.palmIndices = template.palm_indices?.length === 2
        ? [template.palm_indices[0], template.palm_indices[1]]
        : [25, 40];
      this.attachPalmAnchors(this.palmIndices);
    }

    // Ground neutral rest mannequin cleanly on y = 0 until live frames arrive
    if (!this.hasLivePose) {
      this.resetToNeutralRest();
    }
  }

  private attachTrackers17(): void {
    this.tracker17Nodes = [];
    // Sparse-6 core IMUHOI input nodes: slightly larger beacon + glowing halo ring
    const sparseBoxGeo = new THREE.BoxGeometry(0.038, 0.025, 0.017);
    const sparseHaloGeo = new THREE.RingGeometry(0.025, 0.036, 24);
    // Remaining 11 full-body GT trackers: sleek compact capsule/orb nodes
    const gtCapsuleGeo = new THREE.CapsuleGeometry(0.011, 0.014, 6, 12);

    for (const spec of TRACKER_17_SPECS) {
      const parentBone = this.bones[spec.parentJoint];
      if (!parentBone) continue;

      const group = new THREE.Group();
      const pos = new THREE.Vector3(spec.offset[0], spec.offset[1], spec.offset[2]);
      if (spec.midChildJoint !== undefined) {
        const childBone = this.bones[spec.midChildJoint];
        if (childBone) {
          // Exact anatomical bone midpoint in parentBone local space
          pos.addScaledVector(childBone.position, 0.5);
        }
      }
      group.position.copy(pos);

      if (spec.isSparse6) {
        const coreMat = new THREE.MeshStandardMaterial({
          color: 0xf43f5e,
          emissive: 0xf43f5e,
          emissiveIntensity: 0.9,
          roughness: 0.24,
          metalness: 0.42,
        });
        const core = new THREE.Mesh(sparseBoxGeo, coreMat);
        group.add(core);

        const haloMat = new THREE.MeshBasicMaterial({
          color: 0xf43f5e,
          transparent: true,
          opacity: 0.55,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const halo = new THREE.Mesh(sparseHaloGeo, haloMat);
        halo.position.z = 0.01;
        group.add(halo);

        group.visible = this.showImu6;
        parentBone.add(group);
        this.tracker17Nodes.push({
          group,
          core,
          halo,
          coreMat,
          haloMat,
          isSparse6: true,
          sparse6Idx: spec.sparse6Idx,
        });
      } else {
        const coreMat = new THREE.MeshStandardMaterial({
          color: 0x9f1239,
          emissive: 0x881337,
          emissiveIntensity: 0.55,
          roughness: 0.3,
          metalness: 0.35,
        });
        const core = new THREE.Mesh(gtCapsuleGeo, coreMat);
        group.add(core);

        group.visible = this.showImu6;
        parentBone.add(group);
        this.tracker17Nodes.push({
          group,
          core,
          halo: null,
          coreMat,
          haloMat: null,
          isSparse6: false,
        });
      }
    }
  }

  private attachPalmAnchors(palmIndices: [number, number]): void {
    this.palmAnchors = [];
    const ringGeo = new THREE.TorusGeometry(0.024, 0.0032, 12, 28);
    const dotGeo = new THREE.SphereGeometry(0.008, 12, 12);

    for (const jIdx of palmIndices) {
      const bone = this.bones[jIdx];
      if (!bone) continue;
      const group = new THREE.Group();
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.7,
        depthWrite: false,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = Math.PI * 0.5;
      const dot = new THREE.Mesh(dotGeo, ringMat);
      group.add(ring, dot);
      bone.add(group);
      this.palmAnchors.push({ group, ringMat });
    }
  }

  public resetToNeutralRest(): void {
    this.hasLivePose = false;
    if (this.bones.length === 0) return;
    this.bones[0].position.set(
      this.restRootPos.x,
      this.restRootPos.y + this.restFloorOffsetY,
      this.restRootPos.z
    );
    for (let j = 0; j < this.bones.length; j++) {
      this.bones[j].quaternion.set(0, 0, 0, 1);
    }
    this.bones[0].updateMatrixWorld(true);
  }

  public updatePose(
    rootTrans: number[],
    localQuatsXyzw: number[] | number[][]
  ): void {
    if (this.bones.length === 0) return;
    this.hasLivePose = true;

    // CRITICAL SMPL-H math: root bone world position = J_rest[0] + root_trans (added ONCE!)
    const tx = rootTrans[0] ?? 0;
    const ty = rootTrans[1] ?? 0;
    const tz = rootTrans[2] ?? 0;
    this.bones[0].position.set(
      this.restRootPos.x + tx,
      this.restRootPos.y + ty,
      this.restRootPos.z + tz
    );

    const numBones = this.bones.length;
    if (localQuatsXyzw.length > 0 && typeof localQuatsXyzw[0] === 'number') {
      const flat = localQuatsXyzw as number[];
      const maxJ = Math.min(numBones, Math.floor(flat.length / 4));
      for (let j = 0; j < maxJ; j++) {
        const b = j * 4;
        const x = flat[b];
        const y = flat[b + 1];
        const z = flat[b + 2];
        const w = flat[b + 3];
        const normSq = x * x + y * y + z * z + w * w;
        if (normSq > 1e-8) {
          this.bones[j].quaternion.set(x, y, z, w).normalize();
        } else {
          this.bones[j].quaternion.set(0, 0, 0, 1);
        }
      }
      for (let j = maxJ; j < numBones; j++) {
        this.bones[j].quaternion.set(0, 0, 0, 1);
      }
    } else {
      const nested = localQuatsXyzw as number[][];
      const maxJ = Math.min(numBones, nested.length);
      for (let j = 0; j < maxJ; j++) {
        const q = nested[j];
        if (q && q.length >= 4) {
          const normSq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
          if (normSq > 1e-8) {
            this.bones[j].quaternion.set(q[0], q[1], q[2], q[3]).normalize();
          } else {
            this.bones[j].quaternion.set(0, 0, 0, 1);
          }
        } else {
          this.bones[j].quaternion.set(0, 0, 0, 1);
        }
      }
      for (let j = maxJ; j < numBones; j++) {
        this.bones[j].quaternion.set(0, 0, 0, 1);
      }
    }

    this.bones[0].updateMatrixWorld(true);
  }

  public updateImu6Status(
    presentMask: boolean[],
    accNorms: number[],
    timeSec: number,
    full17Present?: boolean[]
  ): void {
    const pulse = 0.5 + 0.5 * Math.sin(timeSec * 6.0);
    const has17 = Array.isArray(full17Present) && full17Present.length >= 17;

    for (let i = 0; i < this.tracker17Nodes.length; i++) {
      const node = this.tracker17Nodes[i];
      if (node.isSparse6) {
        const sIdx = node.sparse6Idx ?? 0;
        const present = has17 ? Boolean(full17Present![i]) : Boolean(presentMask[sIdx]);
        const acc = accNorms[sIdx] ?? 0;

        if (present) {
          const activity = Math.min(1, acc / 12.0);
          node.coreMat.color.setHex(0x10b981);
          node.coreMat.emissive.setHex(0x10b981);
          node.coreMat.emissiveIntensity = 0.8 + activity * 1.25;
          if (node.haloMat && node.halo) {
            node.haloMat.color.setHex(0x34d399);
            node.haloMat.opacity = 0.45 + activity * 0.45;
            const s = 1.0 + activity * 0.45;
            node.halo.scale.set(s, s, 1);
          }
        } else {
          node.coreMat.color.setHex(0xf43f5e);
          node.coreMat.emissive.setHex(0xf43f5e);
          node.coreMat.emissiveIntensity = 0.65 + pulse * 1.1;
          if (node.haloMat && node.halo) {
            node.haloMat.color.setHex(0xf43f5e);
            node.haloMat.opacity = 0.25 + pulse * 0.65;
            const s = 1.0 + pulse * 0.35;
            node.halo.scale.set(s, s, 1);
          }
        }
      } else {
        // Remaining 11 full-body GT trackers: sleek cyan online vs muted dark-red missing
        const present = has17 ? Boolean(full17Present![i]) : false;
        if (present) {
          node.coreMat.color.setHex(0x22d3ee);
          node.coreMat.emissive.setHex(0x06b6d4);
          node.coreMat.emissiveIntensity = 0.72;
        } else {
          node.coreMat.color.setHex(0x9f1239);
          node.coreMat.emissive.setHex(0x881337);
          node.coreMat.emissiveIntensity = 0.35 + pulse * 0.45;
        }
      }
    }
  }

  public updatePalmHighlight(activeHand: 'left' | 'right' | 'both' | 'none'): void {
    for (let i = 0; i < this.palmAnchors.length; i++) {
      const isLeft = i === 0;
      const highlighted =
        activeHand === 'both' ||
        (activeHand === 'left' && isLeft) ||
        (activeHand === 'right' && !isLeft);
      const anchor = this.palmAnchors[i];
      anchor.ringMat.color.setHex(highlighted ? 0x22d3ee : 0x64748b);
      anchor.ringMat.opacity = highlighted ? 0.92 : 0.42;
      const s = highlighted ? 1.35 : 0.9;
      anchor.group.scale.setScalar(s);
    }
  }

  public getPalmWorldPosition(hand: 'left' | 'right'): THREE.Vector3 | null {
    const jIdx = hand === 'left' ? this.palmIndices[0] : this.palmIndices[1];
    const bone = this.bones[jIdx];
    if (!bone) return null;
    const out = new THREE.Vector3();
    bone.getWorldPosition(out);
    return out;
  }

  public getPelvisWorldPosition(): THREE.Vector3 {
    const out = new THREE.Vector3(0, 0.95, 0);
    if (this.bones[0]) {
      this.bones[0].getWorldPosition(out);
    }
    return out;
  }

  public setVisible(visible: boolean): void {
    this.root.visible = visible;
  }

  public setWireframe(visible: boolean): void {
    this.showWireframe = visible;
    if (this.wireframeMesh) {
      this.wireframeMesh.visible = visible;
    }
  }

  public setSkeletonVisible(visible: boolean): void {
    this.showSkeleton = visible;
    if (this.skeletonHelper) {
      this.skeletonHelper.visible = visible;
    }
  }

  public setImu6Visible(visible: boolean): void {
    this.showImu6 = visible;
    for (const node of this.tracker17Nodes) {
      node.group.visible = visible;
    }
  }

  private disposeTemplateObjects(): void {
    // Dispose attached 17-tracker beacons & palm anchor geometries/materials first
    const sharedGeos = new Set<THREE.BufferGeometry>();
    const sharedMats = new Set<THREE.Material>();
    for (const node of this.tracker17Nodes) {
      node.group.parent?.remove(node.group);
      sharedGeos.add(node.core.geometry);
      sharedMats.add(node.coreMat);
      if (node.halo) sharedGeos.add(node.halo.geometry);
      if (node.haloMat) sharedMats.add(node.haloMat);
    }
    for (const anchor of this.palmAnchors) {
      anchor.group.parent?.remove(anchor.group);
      disposeObject3DResources(anchor.group);
    }
    sharedGeos.forEach((g) => g.dispose());
    sharedMats.forEach((m) => m.dispose());

    if (this.wireframeMesh) {
      this.root.remove(this.wireframeMesh);
      (this.wireframeMesh.material as THREE.Material).dispose();
      this.wireframeMesh = null;
    }
    if (this.skeletonHelper) {
      this.root.remove(this.skeletonHelper);
      this.skeletonHelper.dispose();
      this.skeletonHelper = null;
    }
    if (this.skinnedMesh) {
      this.root.remove(this.skinnedMesh);
      this.skinnedMesh.skeleton?.dispose();
      this.skinnedMesh.geometry.dispose();
      (this.skinnedMesh.material as THREE.Material).dispose();
      this.skinnedMesh = null;
    }
    this.bones = [];
    this.tracker17Nodes = [];
    this.palmAnchors = [];
  }

  public dispose(): void {
    if (this.fallbackGroup) {
      this.root.remove(this.fallbackGroup);
      disposeObject3DResources(this.fallbackGroup);
      this.fallbackGroup = null;
    }
    this.disposeTemplateObjects();
  }
}
