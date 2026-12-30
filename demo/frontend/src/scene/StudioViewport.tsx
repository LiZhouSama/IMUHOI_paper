import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  Check,
  ChevronDown,
  Compass,
  Layers,
  Sparkles,
  Video,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import type {
  AppMode,
  CalJobStatus,
  CameraPreset,
  LiveFrame,
  ObjectPosSource,
  PlaybackBundle,
  SmplhTemplate,
  ViewportLayers,
} from '../types/protocol';
import { SmplhSkinnedAvatar } from './SmplhSkinnedAvatar';
import { ObjectView } from './ObjectView';

export interface PrepCountdownState {
  active: boolean;
  remaining: number;
  total: number;
  title: string;
  hint: string;
}

export interface StudioViewportProps {
  template: SmplhTemplate | null;
  liveFrameRef: React.MutableRefObject<LiveFrame | null>;
  mode: AppMode;
  playbackBundle: PlaybackBundle | null;
  playbackFrameRef: React.MutableRefObject<number>;
  layers: ViewportLayers;
  onToggleLayer: (key: keyof ViewportLayers) => void;
  calJob: CalJobStatus;
  prepCountdown: PrepCountdownState | null;
  audioMuted: boolean;
  onToggleAudioMuted: () => void;
  onCancelPrepCountdown: () => void;
  liveInferActive: boolean;
  liveInferHasObjPred: boolean;
  alignGtDelayed: boolean;
  posSource: ObjectPosSource;
  objectTelemetry: {
    present: boolean;
    gravityG: number | null;
    accWorld: [number, number, number];
    omegaWorld: [number, number, number];
    accNormOverride?: number | null;
    omegaNormOverride?: number | null;
    quatXyzw: [number, number, number, number];
    verifyLocked: boolean;
    verifyHand: string;
    graspErrDeg: number | null;
  };
  playbackLabel?: string | null;
  activeMeshPath: string | null;
  activeMeshScale: number;
}

const POS_SOURCE_META: Record<
  ObjectPosSource,
  { label: string; dotClass: string; badgeClass: string }
> = {
  unknown: {
    label: '物体位置：未初始化',
    dotClass: 'bg-slate-400',
    badgeClass: 'border-slate-500/35 bg-slate-900/85 text-slate-200',
  },
  rigid_grip: {
    label: '物体位置：刚体跟随',
    dotClass: 'bg-cyan-400 shadow-[0_0_8px_#22D3EE]',
    badgeClass: 'border-cyan-400/45 bg-cyan-950/75 text-cyan-200',
  },
  confirmed_init: {
    label: '物体位置：已确认锚点',
    dotClass: 'bg-emerald-400 shadow-[0_0_8px_#10B981]',
    badgeClass: 'border-emerald-500/45 bg-emerald-950/75 text-emerald-200',
  },
  ghost_anchor: {
    label: '物体位置：锚点残影',
    dotClass: 'bg-amber-400 shadow-[0_0_8px_#F59E0B]',
    badgeClass: 'border-amber-500/45 bg-amber-950/75 text-amber-200',
  },
  imuhoi_pred: {
    label: '物体位置：AI 预测轨迹',
    dotClass: 'bg-violet-400 shadow-[0_0_8px_#A78BFA]',
    badgeClass: 'border-violet-400/45 bg-violet-950/75 text-violet-200',
  },
};

const CAMERA_PRESETS: ReadonlyArray<{ id: CameraPreset; label: string }> = [
  { id: 'studio34', label: '3/4 视角' },
  { id: 'front', label: '正面视角' },
  { id: 'side', label: '侧面视角' },
  { id: 'top', label: '俯视视角' },
  { id: 'focus_object', label: '聚焦物体' },
  { id: 'reset', label: '重置视角' },
];

const LAYER_OPTIONS: ReadonlyArray<{
  key: keyof ViewportLayers;
  label: string;
  subtitle?: string;
}> = [
  { key: 'xsensHuman', label: 'Xsens 人体' },
  { key: 'imuhoiPred', label: 'AI 预测叠加' },
  {
    key: 'imu6Nodes',
    label: '17 颗 Xsens 节点',
    subtitle: '大环=6输入 · 小点=11真值',
  },
  { key: 'objectMesh', label: '物体模型' },
  { key: 'wireframe', label: '模型线框' },
  { key: 'skeleton', label: '骨骼骨架' },
  { key: 'floorGrid', label: '地面网格' },
];

function buildStudioFloor(): THREE.Group {
  const group = new THREE.Group();
  group.name = 'StudioFloor';

  const discGeo = new THREE.CircleGeometry(7.5, 96);
  const discMat = new THREE.MeshStandardMaterial({
    color: 0x0b1018,
    roughness: 0.92,
    metalness: 0.08,
  });
  const disc = new THREE.Mesh(discGeo, discMat);
  disc.rotation.x = -Math.PI * 0.5;
  disc.position.y = -0.002;
  disc.receiveShadow = true;
  group.add(disc);

  const grid = new THREE.GridHelper(8, 16, 0x1e2d42, 0x131d2c);
  grid.position.y = 0.0005;
  const gridMats = Array.isArray(grid.material) ? grid.material : [grid.material];
  for (const m of gridMats) {
    m.transparent = true;
    m.opacity = 0.55;
  }
  group.add(grid);

  const radii = [0.5, 1.0, 1.5, 2.5, 4.0];
  radii.forEach((r, idx) => {
    const ringGeo = new THREE.RingGeometry(r - 0.004, r + 0.004, 96);
    const ringMat = new THREE.MeshBasicMaterial({
      color: idx === 1 ? 0x22d3ee : 0x334155,
      transparent: true,
      opacity: idx === 1 ? 0.36 : 0.24 - idx * 0.03,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI * 0.5;
    ring.position.y = 0.0015;
    group.add(ring);
  });

  const zLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.002, 0),
      new THREE.Vector3(0, 0.002, 1.35),
    ]),
    new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.6 })
  );
  const xLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.002, 0),
      new THREE.Vector3(1.1, 0.002, 0),
    ]),
    new THREE.LineBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.45 })
  );
  const chevron = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-0.08, 0.0025, 1.23),
      new THREE.Vector3(0, 0.0025, 1.35),
      new THREE.Vector3(0.08, 0.0025, 1.23),
    ]),
    new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.72 })
  );
  group.add(zLine, xLine, chevron);

  return group;
}

function buildOrientationInsetScene(): {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  triadPivot: THREE.Group;
  gravityArrow: THREE.ArrowHelper;
} {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 20);
  camera.position.set(1.75, 1.25, 2.05);
  camera.lookAt(0, 0, 0);

  scene.add(new THREE.AmbientLight(0xffffff, 0.8));
  const dir = new THREE.DirectionalLight(0xe2e8f0, 1.2);
  dir.position.set(2, 3, 2);
  scene.add(dir);

  const refRing = new THREE.Mesh(
    new THREE.RingGeometry(0.68, 0.71, 48),
    new THREE.MeshBasicMaterial({
      color: 0x334155,
      transparent: true,
      opacity: 0.65,
      side: THREE.DoubleSide,
    })
  );
  refRing.rotation.x = -Math.PI * 0.5;
  scene.add(refRing);

  const refGrid = new THREE.PolarGridHelper(0.68, 4, 2, 32, 0x1e293b, 0x1e293b);
  refGrid.position.y = -0.005;
  scene.add(refGrid);

  const triadPivot = new THREE.Group();
  const hub = new THREE.Mesh(
    new THREE.SphereGeometry(0.085, 18, 18),
    new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0xd97706,
      emissiveIntensity: 0.55,
      roughness: 0.25,
      metalness: 0.5,
    })
  );
  triadPivot.add(hub);

  const axisDefs: ReadonlyArray<{ dir: [number, number, number]; color: number }> = [
    { dir: [1, 0, 0], color: 0xf43f5e },
    { dir: [0, 1, 0], color: 0x10b981 },
    { dir: [0, 0, 1], color: 0x38bdf8 },
  ];
  const shaftGeo = new THREE.CylinderGeometry(0.024, 0.024, 0.46, 12);
  const coneGeo = new THREE.ConeGeometry(0.062, 0.16, 14);
  for (const a of axisDefs) {
    const mat = new THREE.MeshStandardMaterial({
      color: a.color,
      emissive: a.color,
      emissiveIntensity: 0.45,
      roughness: 0.3,
      metalness: 0.4,
    });
    const g = new THREE.Group();
    const s = new THREE.Mesh(shaftGeo, mat);
    s.position.y = 0.23;
    const c = new THREE.Mesh(coneGeo, mat);
    c.position.y = 0.54;
    g.add(s, c);
    g.quaternion.setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      new THREE.Vector3(a.dir[0], a.dir[1], a.dir[2])
    );
    triadPivot.add(g);
  }
  scene.add(triadPivot);

  const gravityArrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, -1, 0),
    new THREE.Vector3(0, 0, 0),
    0.58,
    0xf59e0b,
    0.14,
    0.08
  );
  scene.add(gravityArrow);

  return { scene, camera, triadPivot, gravityArrow };
}

function mapPlaybackPosSource(
  rawSource: string | undefined,
  showingPred: boolean
): ObjectPosSource {
  if (showingPred) return 'imuhoi_pred';
  switch (rawSource) {
    case 'imuhoi_pred':
      return 'imuhoi_pred';
    case 'rigid_grip':
    case 'palm_proxy':
      return 'rigid_grip';
    case 'ghost_anchor':
      return 'ghost_anchor';
    case 'unknown':
    case 'none':
      return 'unknown';
    case 'confirmed_init':
    case 'static_init':
    default:
      return 'confirmed_init';
  }
}

function getPlaybackImu6Mask(meta: Record<string, unknown> | undefined): boolean[] {
  const raw = meta?.imu6_valid_mask ?? meta?.imu6_present_mask;
  if (Array.isArray(raw) && raw.length >= 6) {
    return raw.slice(0, 6).map(Boolean);
  }
  if (meta?.human_imu_source === 'synth') {
    return [false, false, false, false, false, false];
  }
  return [true, true, true, true, true, true];
}

function quatToEulerDeg(q: [number, number, number, number]): [number, number, number] {
  const quat = new THREE.Quaternion(q[0], q[1], q[2], q[3]).normalize();
  const euler = new THREE.Euler().setFromQuaternion(quat, 'YXZ');
  const rad2deg = 180 / Math.PI;
  return [euler.x * rad2deg, euler.y * rad2deg, euler.z * rad2deg];
}

export const StudioViewport: React.FC<StudioViewportProps> = ({
  template,
  liveFrameRef,
  mode,
  playbackBundle,
  playbackFrameRef,
  layers,
  onToggleLayer,
  calJob,
  prepCountdown,
  audioMuted,
  onToggleAudioMuted,
  onCancelPrepCountdown,
  liveInferActive,
  liveInferHasObjPred,
  alignGtDelayed,
  posSource,
  objectTelemetry,
  playbackLabel,
  activeMeshPath,
  activeMeshScale,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const menuContainerRef = useRef<HTMLDivElement | null>(null);
  const [fpsDisplay, setFpsDisplay] = useState(60);
  const [openMenu, setOpenMenu] = useState<'camera' | 'layers' | null>(null);
  const [insetCollapsed, setInsetCollapsed] = useState(false);

  const showInset = objectTelemetry.present && !insetCollapsed;

  // Refs synced into the 60 FPS animation loop without re-initializing WebGL
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const playbackBundleRef = useRef(playbackBundle);
  playbackBundleRef.current = playbackBundle;
  const layersRef = useRef(layers);
  layersRef.current = layers;
  const activeMeshRef = useRef({ path: activeMeshPath, scale: activeMeshScale });
  activeMeshRef.current = { path: activeMeshPath, scale: activeMeshScale };
  const showInsetRef = useRef(showInset);
  showInsetRef.current = showInset;
  const alignGtDelayedRef = useRef(alignGtDelayed);
  alignGtDelayedRef.current = alignGtDelayed;

  const xsensAvatarRef = useRef<SmplhSkinnedAvatar | null>(null);
  const predAvatarRef = useRef<SmplhSkinnedAvatar | null>(null);
  const objectViewRef = useRef<ObjectView | null>(null);
  const floorRef = useRef<THREE.Group | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);

  const camAnimRef = useRef<{
    active: boolean;
    startPos: THREE.Vector3;
    endPos: THREE.Vector3;
    startTarget: THREE.Vector3;
    endTarget: THREE.Vector3;
    startTime: number;
    durationMs: number;
  } | null>(null);

  // Close top-right dropdowns on outside click
  useEffect(() => {
    if (!openMenu) return;
    const onMouseDown = (e: MouseEvent) => {
      if (
        menuContainerRef.current &&
        !menuContainerRef.current.contains(e.target as Node)
      ) {
        setOpenMenu(null);
      }
    };
    window.addEventListener('mousedown', onMouseDown);
    return () => window.removeEventListener('mousedown', onMouseDown);
  }, [openMenu]);

  // Initialize Three.js WebGL Studio Scene once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setClearColor(0x090c11, 1);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.autoClear = false;
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x090c11);
    scene.fog = new THREE.FogExp2(0x090c11, 0.085);

    const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 50);
    camera.position.set(1.85, 1.55, 2.65);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.92, 0);
    controls.enableDamping = true;
    controls.dampingFactor = 0.075;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.minDistance = 0.45;
    controls.maxDistance = 12;
    controls.update();
    controlsRef.current = controls;

    // 3-Point Studio Lighting
    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 0.72);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xf8fafc, 1.35);
    keyLight.position.set(2.8, 4.8, 3.2);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(512, 512);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 14;
    keyLight.shadow.camera.left = -2.8;
    keyLight.shadow.camera.right = 2.8;
    keyLight.shadow.camera.top = 2.8;
    keyLight.shadow.camera.bottom = -2.8;
    keyLight.shadow.bias = -0.0008;
    scene.add(keyLight);

    const rimCyan = new THREE.DirectionalLight(0x22d3ee, 0.72);
    rimCyan.position.set(-3.2, 2.4, -2.6);
    scene.add(rimCyan);

    const warmFill = new THREE.DirectionalLight(0xf59e0b, 0.34);
    warmFill.position.set(2.4, 1.4, -2.8);
    scene.add(warmFill);

    const floor = buildStudioFloor();
    floorRef.current = floor;
    scene.add(floor);

    const xsensAvatar = new SmplhSkinnedAvatar('xsens');
    const predAvatar = new SmplhSkinnedAvatar('imuhoi_pred');
    predAvatar.setVisible(false);
    const objectView = new ObjectView();

    xsensAvatarRef.current = xsensAvatar;
    predAvatarRef.current = predAvatar;
    objectViewRef.current = objectView;

    scene.add(xsensAvatar.root, predAvatar.root, objectView.root);

    const inset = buildOrientationInsetScene();

    const resize = () => {
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    };
    resize();

    const ro = new ResizeObserver(resize);
    ro.observe(container);

    let rafId = 0;
    let frameCount = 0;
    let lastFpsTs = performance.now();
    let lastLiveInferEmitted = -1;
    let lastLiveXsensKey = '';
    let lastLivePredKey = '';

    const animate = (nowMs: number) => {
      rafId = requestAnimationFrame(animate);
      const nowSec = nowMs * 0.001;

      frameCount += 1;
      if (nowMs - lastFpsTs >= 1000) {
        setFpsDisplay(Math.round((frameCount * 1000) / (nowMs - lastFpsTs)));
        frameCount = 0;
        lastFpsTs = nowMs;
      }

      const anim = camAnimRef.current;
      if (anim && anim.active) {
        const t = Math.min(1, (nowMs - anim.startTime) / anim.durationMs);
        const eased = 1 - Math.pow(1 - t, 3);
        camera.position.lerpVectors(anim.startPos, anim.endPos, eased);
        controls.target.lerpVectors(anim.startTarget, anim.endTarget, eased);
        if (t >= 1) anim.active = false;
      }
      controls.update();

      const ly = layersRef.current;
      floor.visible = ly.floorGrid;
      xsensAvatar.setWireframe(ly.wireframe);
      xsensAvatar.setSkeletonVisible(ly.skeleton);
      xsensAvatar.setImu6Visible(ly.imu6Nodes);
      objectView.setVisible(ly.objectMesh);

      let insetQuat: [number, number, number, number] = [0, 0, 0, 1];
      let insetGravityG = 1.0;

      if (modeRef.current === 'playback' && playbackBundleRef.current) {
        lastLiveXsensKey = '';
        lastLivePredKey = '';
        objectView.clearLivePredTrail();
        lastLiveInferEmitted = -1;
        const pb = playbackBundleRef.current;
        const maxIdx = Math.max(0, pb.num_frames - 1);
        const idx = Math.max(0, Math.min(maxIdx, Math.floor(playbackFrameRef.current)));

        xsensAvatar.setVisible(ly.xsensHuman);
        if (pb.root_trans?.[idx] && pb.local_quats_xyzw?.[idx]) {
          xsensAvatar.updatePose(pb.root_trans[idx], pb.local_quats_xyzw[idx]);
        }
        const pbImuMask = getPlaybackImu6Mask(pb.meta);
        const pbImuNorm = pb.waveforms?.imu6_norm?.[idx] ?? 0;
        const pbFull17 = Array.from({ length: 17 }, () => true);
        pbFull17[0] = pbImuMask[0];
        pbFull17[15] = pbImuMask[1];
        pbFull17[12] = pbImuMask[2];
        pbFull17[2] = pbImuMask[3];
        pbFull17[9] = pbImuMask[4];
        pbFull17[5] = pbImuMask[5];
        xsensAvatar.updateImu6Status(
          pbImuMask,
          [pbImuNorm, pbImuNorm, pbImuNorm, pbImuNorm, pbImuNorm, pbImuNorm],
          nowSec,
          pbFull17
        );
        xsensAvatar.updatePalmHighlight('none');

        const meshToUse = pb.obj_mesh_path !== undefined ? pb.obj_mesh_path : null;
        const scaleToUse = pb.obj_mesh_scale ?? 1.0;
        objectView.setMesh(meshToUse, scaleToUse);

        const oPos = pb.obj_trans?.[idx]
          ? ([pb.obj_trans[idx][0], pb.obj_trans[idx][1], pb.obj_trans[idx][2]] as [
              number,
              number,
              number,
            ])
          : null;
        const oQuat = pb.obj_rot_xyzw?.[idx]
          ? ([
              pb.obj_rot_xyzw[idx][0],
              pb.obj_rot_xyzw[idx][1],
              pb.obj_rot_xyzw[idx][2],
              pb.obj_rot_xyzw[idx][3],
            ] as [number, number, number, number])
          : ([0, 0, 0, 1] as [number, number, number, number]);

        const playbackPosSource = mapPlaybackPosSource(
          pb.obj_trans_source,
          Boolean(ly.imuhoiPred && pb.pred_obj_trans)
        );

        insetQuat = oQuat;
        objectView.updatePrimary({
          visible: ly.objectMesh && oPos !== null && playbackPosSource !== 'unknown',
          pos: oPos,
          quatXyzw: oQuat,
          posSource: playbackPosSource,
          anchorPos: pb.obj_trans?.[0]
            ? [pb.obj_trans[0][0], pb.obj_trans[0][1], pb.obj_trans[0][2]]
            : null,
        });
        objectView.updateVerifyLockstep({
          locked: false,
          pos: null,
          predQuatXyzw: null,
          graspErrDeg: null,
        });

        const hasPredHuman = Boolean(
          pb.pred_human?.root_trans?.[idx] && pb.pred_human?.local_quats_xyzw?.[idx]
        );
        predAvatar.setVisible(ly.imuhoiPred && hasPredHuman);
        if (ly.imuhoiPred && hasPredHuman && pb.pred_human) {
          predAvatar.updatePose(
            pb.pred_human.root_trans[idx],
            pb.pred_human.local_quats_xyzw[idx]
          );
        }

        const predObjPos = pb.pred_obj_trans?.[idx]
          ? ([
              pb.pred_obj_trans[idx][0],
              pb.pred_obj_trans[idx][1],
              pb.pred_obj_trans[idx][2],
            ] as [number, number, number])
          : null;
        objectView.updatePredObject(
          ly.imuhoiPred && ly.objectMesh && predObjPos !== null,
          predObjPos,
          oQuat,
          false
        );
      } else {
        // LIVE STREAM MODE (with optional real-time 10-frame lookahead IMUHOI++ overlay)
        xsensAvatar.setVisible(ly.xsensHuman);

        const frame = liveFrameRef.current;
        const li = frame?.live_infer;
        const liActive = Boolean(frame?.recording?.active && li?.active);
        const useDelayedGt = Boolean(
          liActive &&
            alignGtDelayedRef.current &&
            li?.gt_human_delayed?.local_quats_xyzw?.length
        );
        const xsensKey = useDelayedGt
          ? `d|${li?.frames_emitted ?? -1}`
          : `l|${frame?.ts ?? 'none'}`;

        // Xsens GT Human: only recompute 52-bone matrices when a fresh pose arrives
        if (xsensKey !== lastLiveXsensKey) {
          lastLiveXsensKey = xsensKey;
          if (useDelayedGt && li?.gt_human_delayed) {
            xsensAvatar.updatePose(
              li.gt_human_delayed.root_trans,
              li.gt_human_delayed.local_quats_xyzw
            );
          } else if (frame?.human?.present && frame.human.local_quats_xyzw?.length) {
            xsensAvatar.updatePose(frame.human.root_trans, frame.human.local_quats_xyzw);
          } else {
            xsensAvatar.resetToNeutralRest();
          }
        }

        // Real-time IMUHOI++ Predicted Human Hologram: decouple 52-bone updates to AI emit cadence
        const hasLivePredHuman = Boolean(
          liActive && li?.pred_human?.local_quats_xyzw?.length
        );
        const showPredHuman = Boolean(ly.imuhoiPred && hasLivePredHuman);
        predAvatar.setVisible(showPredHuman);
        const predKey = showPredHuman ? `${li?.frames_emitted ?? -1}` : 'off';
        if (predKey !== lastLivePredKey) {
          lastLivePredKey = predKey;
          if (showPredHuman && li?.pred_human) {
            predAvatar.updatePose(
              li.pred_human.root_trans,
              li.pred_human.local_quats_xyzw
            );
          }
        }

        if (frame?.imu6) {
          const liveFull17 =
            frame.imu6.full17_present ?? frame.health?.xsens_trackers?.full17_present;
          xsensAvatar.updateImu6Status(
            frame.imu6.present_mask,
            frame.imu6.acc_norms,
            nowSec,
            liveFull17
          );
        } else {
          xsensAvatar.updateImu6Status(
            [false, false, false, false, false, false],
            [0, 0, 0, 0, 0, 0],
            nowSec,
            Array.from({ length: 17 }, () => false)
          );
        }

        if (frame?.verify?.locked) {
          xsensAvatar.updatePalmHighlight(
            frame.verify.hand === 'left' ? 'left' : 'right'
          );
        } else {
          xsensAvatar.updatePalmHighlight('both');
        }

        const liveObj = frame?.object;
        const meshPath = liveObj?.mesh_path ?? activeMeshRef.current.path;
        const meshScale = liveObj?.mesh_scale ?? activeMeshRef.current.scale;
        objectView.setMesh(meshPath, meshScale);

        if (liveObj?.present) {
          insetQuat = liveObj.quat_xyzw;
          insetGravityG = liveObj.gravity_g ?? 1.0;

          let displayPos = liveObj.pos;
          if (!displayPos && frame?.verify?.locked) {
            const palmPos = xsensAvatar.getPalmWorldPosition(
              frame.verify.hand === 'left' ? 'left' : 'right'
            );
            if (palmPos) {
              displayPos = [palmPos.x, palmPos.y, palmPos.z];
            }
          }

          objectView.updatePrimary({
            visible: ly.objectMesh && displayPos !== null,
            pos: displayPos,
            quatXyzw: liveObj.quat_xyzw,
            posSource: liveObj.pos_source,
            anchorPos: liveObj.anchor_pos,
          });

          objectView.updateVerifyLockstep({
            locked: Boolean(frame?.verify?.locked),
            pos: displayPos,
            predQuatXyzw: frame?.verify?.pred_quat_xyzw ?? null,
            graspErrDeg: frame?.verify?.grasp_err_deg ?? null,
          });
        } else {
          objectView.updatePrimary({
            visible: false,
            pos: null,
            quatXyzw: [0, 0, 0, 1],
            posSource: 'unknown',
            anchorPos: null,
          });
          objectView.updateVerifyLockstep({
            locked: false,
            pos: null,
            predQuatXyzw: null,
            graspErrDeg: null,
          });
        }

        // Real-time IMUHOI++ Predicted Object + Rolling 120-Point 3D Trail
        if (!liActive) {
          objectView.clearLivePredTrail();
          lastLiveInferEmitted = -1;
          objectView.updatePredObject(false, null, null, true);
        } else {
          const emitted = li?.frames_emitted ?? 0;
          if (emitted < lastLiveInferEmitted) {
            objectView.clearLivePredTrail();
          }
          if (li?.pred_obj_pos) {
            if (emitted !== lastLiveInferEmitted) {
              objectView.pushLivePredTrailPoint(li.pred_obj_pos);
              lastLiveInferEmitted = emitted;
            }
            const predObjQuat =
              li.pred_obj_quat_xyzw ?? liveObj?.quat_xyzw ?? ([0, 0, 0, 1] as [number, number, number, number]);
            objectView.updatePredObject(
              ly.imuhoiPred && ly.objectMesh,
              li.pred_obj_pos,
              predObjQuat,
              true
            );
          } else {
            lastLiveInferEmitted = emitted;
            objectView.updatePredObject(false, null, null, true);
          }
        }
      }

      const w = container.clientWidth;
      const h = container.clientHeight;
      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, w, h);
      renderer.clear(true, true, true);
      renderer.render(scene, camera);

      // Render bottom-right 3D Orientation Inspector Inset ONLY when visible & TB100 present
      const insetSize = 136;
      const padRight = 22;
      const padBottom = 60;
      if (showInsetRef.current && w > insetSize + 80 && h > insetSize + 100) {
        inset.triadPivot.quaternion
          .set(insetQuat[0], insetQuat[1], insetQuat[2], insetQuat[3])
          .normalize();
        const gLen = Math.max(0.25, Math.min(0.75, insetGravityG * 0.54));
        inset.gravityArrow.setLength(gLen, 0.13, 0.075);

        renderer.setScissorTest(true);
        renderer.setViewport(w - insetSize - padRight, padBottom, insetSize, insetSize);
        renderer.setScissor(w - insetSize - padRight, padBottom, insetSize, insetSize);
        renderer.clearDepth();
        renderer.render(inset.scene, inset.camera);
        renderer.setScissorTest(false);
      }
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.dispose();
      xsensAvatar.dispose();
      predAvatar.dispose();
      objectView.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [liveFrameRef, playbackFrameRef]);

  useEffect(() => {
    if (!template) return;
    xsensAvatarRef.current?.loadTemplate(template);
    predAvatarRef.current?.loadTemplate(template);
  }, [template]);

  useEffect(() => {
    objectViewRef.current?.setPredTrajectory(
      mode === 'playback' ? playbackBundle?.pred_obj_trans ?? null : null
    );
  }, [mode, playbackBundle]);

  const applyCameraPreset = (preset: CameraPreset) => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;

    const pelvis =
      xsensAvatarRef.current?.getPelvisWorldPosition() ?? new THREE.Vector3(0, 0.92, 0);
    const objPos = objectViewRef.current?.getPrimaryPosition();

    let endTarget = pelvis.clone();
    let endPos = new THREE.Vector3(pelvis.x + 1.85, pelvis.y + 0.65, pelvis.z + 2.55);

    switch (preset) {
      case 'studio34':
      case 'reset':
        endTarget = new THREE.Vector3(pelvis.x, Math.max(0.85, pelvis.y), pelvis.z);
        endPos = new THREE.Vector3(pelvis.x + 1.85, 1.55, pelvis.z + 2.65);
        break;
      case 'front':
        endTarget = new THREE.Vector3(pelvis.x, Math.max(0.88, pelvis.y), pelvis.z);
        endPos = new THREE.Vector3(pelvis.x, 1.25, pelvis.z + 2.95);
        break;
      case 'side':
        endTarget = new THREE.Vector3(pelvis.x, Math.max(0.88, pelvis.y), pelvis.z);
        endPos = new THREE.Vector3(pelvis.x + 3.0, 1.25, pelvis.z);
        break;
      case 'top':
        endTarget = new THREE.Vector3(pelvis.x, 0.2, pelvis.z);
        endPos = new THREE.Vector3(pelvis.x, 4.2, pelvis.z + 0.15);
        break;
      case 'focus_object':
        if (objPos) {
          endTarget = objPos.clone();
          endPos = objPos.clone().add(new THREE.Vector3(0.75, 0.5, 0.95));
        } else {
          endTarget = pelvis.clone();
          endPos = pelvis.clone().add(new THREE.Vector3(0.95, 0.45, 1.25));
        }
        break;
    }

    camAnimRef.current = {
      active: true,
      startPos: cam.position.clone(),
      endPos,
      startTarget: ctrl.target.clone(),
      endTarget,
      startTime: performance.now(),
      durationMs: 420,
    };
  };

  const effectivePosSource: ObjectPosSource =
    mode === 'playback'
      ? mapPlaybackPosSource(
          playbackBundle?.obj_trans_source,
          Boolean(layers.imuhoiPred && playbackBundle?.pred_obj_trans)
        )
      : liveInferActive && liveInferHasObjPred && layers.imuhoiPred
      ? 'imuhoi_pred'
      : posSource;
  const posMeta =
    mode === 'live' && liveInferActive && liveInferHasObjPred && layers.imuhoiPred
      ? {
          ...POS_SOURCE_META.imuhoi_pred,
          label: '物体位置：实时 AI 预测 (10帧延迟)',
        }
      : POS_SOURCE_META[effectivePosSource] ?? POS_SOURCE_META.unknown;

  const eulerDeg = useMemo(
    () => quatToEulerDeg(objectTelemetry.quatXyzw),
    [objectTelemetry.quatXyzw]
  );
  const accNorm =
    objectTelemetry.accNormOverride !== undefined && objectTelemetry.accNormOverride !== null
      ? objectTelemetry.accNormOverride
      : Math.hypot(
          objectTelemetry.accWorld[0],
          objectTelemetry.accWorld[1],
          objectTelemetry.accWorld[2]
        );
  const omegaNorm =
    objectTelemetry.omegaNormOverride !== undefined
      ? objectTelemetry.omegaNormOverride
      : Math.hypot(
          objectTelemetry.omegaWorld[0],
          objectTelemetry.omegaWorld[1],
          objectTelemetry.omegaWorld[2]
        );

  return (
    <div className="relative h-full w-full select-none overflow-hidden bg-[#090C11]">
      {/* 3D WebGL Canvas Mount */}
      <div ref={containerRef} className="h-full w-full" />

      {/* Clean Decluttered Top HUD: 1 pill left + ONLY 2 dropdowns right */}
      <div className="pointer-events-none absolute inset-x-3.5 top-3.5 z-10 flex items-start justify-between gap-3">
        {/* Top-Left: Single Honest Object Position Provenance Pill */}
        <div className="flex flex-col items-start gap-1.5">
          <div
            className={`pointer-events-auto inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold backdrop-blur-md shadow-glass ${posMeta.badgeClass}`}
          >
            <span className={`h-2 w-2 shrink-0 rounded-full ${posMeta.dotClass}`} />
            <span className="whitespace-nowrap">{posMeta.label}</span>
          </div>

          {mode === 'live' && objectTelemetry.verifyLocked && (
            <div className="pointer-events-auto inline-flex items-center gap-2 rounded-full border border-cyan-400/45 bg-slate-950/85 px-3 py-1 text-xs backdrop-blur-md">
              <Sparkles className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <span className="whitespace-nowrap text-slate-300">
                同步锁存（{objectTelemetry.verifyHand === 'left' ? '左手' : '右手'}）
              </span>
              <span
                className={`font-mono font-bold tabular-nums ${
                  (objectTelemetry.graspErrDeg ?? 0) <= 3
                    ? 'text-emerald-400'
                    : (objectTelemetry.graspErrDeg ?? 0) <= 8
                    ? 'text-amber-400'
                    : 'text-rose-400'
                }`}
              >
                {objectTelemetry.graspErrDeg !== null
                  ? `${objectTelemetry.graspErrDeg.toFixed(1)}°`
                  : '—'}
              </span>
            </div>
          )}
        </div>

        {/* Top-Right: ONLY 2 clean compact dropdown buttons ("视角" & "显示图层") */}
        <div
          ref={menuContainerRef}
          className="pointer-events-auto relative flex items-center gap-1.5"
        >
          {/* 视角 Dropdown */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setOpenMenu((m) => (m === 'camera' ? null : 'camera'))}
              className={`glass-pill flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                openMenu === 'camera'
                  ? 'border-cyan-400/45 text-cyan-200'
                  : 'text-slate-200 hover:border-white/20 hover:text-cyan-200'
              }`}
            >
              <Video className="h-3.5 w-3.5 text-cyan-400" />
              <span>视角</span>
              <ChevronDown
                className={`h-3 w-3 transition-transform ${
                  openMenu === 'camera' ? 'rotate-180' : ''
                }`}
              />
            </button>

            {openMenu === 'camera' && (
              <div className="absolute right-0 top-10 z-30 w-36 rounded-xl border border-white/15 bg-[#0D121B]/96 p-1.5 shadow-2xl backdrop-blur-xl">
                {CAMERA_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      applyCameraPreset(p.id);
                      setOpenMenu(null);
                    }}
                    className="flex w-full items-center rounded-lg px-2.5 py-1.5 text-left text-xs text-slate-200 transition hover:bg-white/10 hover:text-cyan-200"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* 显示图层 Dropdown */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setOpenMenu((m) => (m === 'layers' ? null : 'layers'))}
              className={`glass-pill flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                openMenu === 'layers'
                  ? 'border-cyan-400/45 text-cyan-200'
                  : 'text-slate-200 hover:border-white/20 hover:text-cyan-200'
              }`}
            >
              <Layers className="h-3.5 w-3.5 text-cyan-400" />
              <span>显示图层</span>
              <ChevronDown
                className={`h-3 w-3 transition-transform ${
                  openMenu === 'layers' ? 'rotate-180' : ''
                }`}
              />
            </button>

            {openMenu === 'layers' && (
              <div className="absolute right-0 top-10 z-30 w-56 rounded-xl border border-white/15 bg-[#0D121B]/96 p-1.5 shadow-2xl backdrop-blur-xl">
                {LAYER_OPTIONS.map((item) => {
                  const checked = layers[item.key];
                  return (
                    <button
                      key={item.key}
                      type="button"
                      onClick={() => onToggleLayer(item.key)}
                      className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs text-slate-200 transition hover:bg-white/10"
                    >
                      <div className="min-w-0">
                        <div>{item.label}</div>
                        {item.subtitle && (
                          <div className="mt-0.5 text-[10px] text-slate-400">
                            {item.subtitle}
                          </div>
                        )}
                      </div>
                      <span
                        className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                          checked
                            ? 'border-cyan-400 bg-cyan-400/25 text-cyan-200'
                            : 'border-white/20 bg-transparent'
                        }`}
                      >
                        {checked && <Check className="h-3 w-3 stroke-[3]" />}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Giant Room-Readable Solo-Operator Preparation Countdown Overlay */}
      {prepCountdown?.active && (
        <div className="absolute inset-0 z-30 flex items-center justify-center bg-[#090C11]/60 backdrop-blur-[3px]">
          <div className="w-[348px] max-w-[92%] rounded-3xl border border-cyan-400/45 bg-[#0D121B]/95 p-6 text-center shadow-[0_24px_80px_rgba(0,0,0,0.8)] ring-1 ring-white/10">
            <div className="flex items-center justify-between">
              <span className="rounded-full border border-cyan-400/35 bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-cyan-200">
                准备倒计时 · {prepCountdown.title}
              </span>
              <button
                type="button"
                onClick={onToggleAudioMuted}
                title={audioMuted ? '取消静音（开启提示音）' : '静音提示音'}
                className="rounded-lg border border-white/10 bg-white/5 p-1.5 text-slate-300 transition hover:bg-white/10 hover:text-cyan-200"
              >
                {audioMuted ? (
                  <VolumeX className="h-4 w-4 text-rose-400" />
                ) : (
                  <Volume2 className="h-4 w-4 text-cyan-300" />
                )}
              </button>
            </div>

            {/* Giant 84px Countdown Numeral inside Progress Ring */}
            <div className="relative mx-auto my-4 flex h-[176px] w-[176px] items-center justify-center">
              <svg className="absolute inset-0 h-full w-full -rotate-90" viewBox="0 0 160 160">
                <circle
                  cx="80"
                  cy="80"
                  r="70"
                  fill="none"
                  stroke="rgba(148,163,184,0.16)"
                  strokeWidth="7"
                />
                <circle
                  cx="80"
                  cy="80"
                  r="70"
                  fill="none"
                  stroke={prepCountdown.remaining <= 1 ? '#10B981' : '#22D3EE'}
                  strokeWidth="7"
                  strokeLinecap="round"
                  strokeDasharray={439.82}
                  strokeDashoffset={
                    439.82 *
                    (1 -
                      Math.max(
                        0,
                        Math.min(
                          1,
                          prepCountdown.remaining / Math.max(1, prepCountdown.total)
                        )
                      ))
                  }
                  className="transition-all duration-300"
                />
              </svg>
              <span
                className={`font-mono text-[84px] font-bold leading-none tabular-nums drop-shadow-[0_0_24px_rgba(34,211,238,0.45)] ${
                  prepCountdown.remaining <= 1 ? 'text-emerald-300' : 'text-cyan-300'
                }`}
              >
                {prepCountdown.remaining}
              </span>
            </div>

            <p className="text-sm font-semibold text-slate-100 leading-relaxed">
              {prepCountdown.hint}
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              {audioMuted ? '提示音已静音' : '听到高音「滴」声后即刻开始'}
            </p>

            <button
              type="button"
              onClick={onCancelPrepCountdown}
              className="mt-4 w-full rounded-xl border border-rose-500/45 bg-rose-500/15 py-2 text-xs font-bold text-rose-200 transition hover:bg-rose-500/25"
            >
              取消 (Esc)
            </button>
          </div>
        </div>
      )}

      {/* Live Calibration Countdown Overlay */}
      {calJob.active && (
        <div className="pointer-events-none absolute left-1/2 top-16 z-20 -translate-x-1/2">
          <div className="glass-panel flex items-center gap-3.5 rounded-2xl border-cyan-400/45 px-4 py-2.5 shadow-glowCyan">
            <div className="relative h-10 w-10 shrink-0">
              <svg className="h-10 w-10 -rotate-90" viewBox="0 0 40 40">
                <circle
                  cx="20"
                  cy="20"
                  r="16"
                  fill="none"
                  stroke="rgba(148,163,184,0.2)"
                  strokeWidth="3.5"
                />
                <circle
                  cx="20"
                  cy="20"
                  r="16"
                  fill="none"
                  stroke="#22D3EE"
                  strokeWidth="3.5"
                  strokeLinecap="round"
                  strokeDasharray={100.53}
                  strokeDashoffset={
                    100.53 * (1 - Math.max(0, Math.min(1, calJob.progress)))
                  }
                />
              </svg>
              <span className="absolute inset-0 flex items-center justify-center font-mono text-[10px] font-semibold text-cyan-300 tabular-nums">
                {Math.round(Math.max(0, Math.min(1, calJob.progress)) * 100)}%
              </span>
            </div>
            <div>
              <div className="text-[11px] font-bold text-cyan-300">正在采集校准数据</div>
              <div className="text-xs text-slate-100">
                {calJob.message || '请按引导保持姿态或旋转物体...'}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Bottom-Left: Minimal Mode & FPS Badge */}
      <div className="pointer-events-none absolute bottom-3.5 left-3.5 z-10 flex items-center gap-2">
        <div className="glass-pill flex items-center gap-2 rounded-lg px-2.5 py-1 text-[11px]">
          <span
            className={`h-2 w-2 rounded-full ${
              mode === 'playback'
                ? 'bg-violet-400 shadow-[0_0_8px_#A78BFA]'
                : 'bg-cyan-400 shadow-[0_0_8px_#22D3EE]'
            }`}
          />
          <span className="font-semibold text-slate-200">
            {mode === 'playback' ? '回放模式' : '实时预览'}
          </span>
          {mode === 'playback' && playbackLabel && (
            <span className="max-w-[180px] truncate font-mono text-violet-300">
              {playbackLabel}
            </span>
          )}
          <span className="text-slate-600">·</span>
          <span className="font-mono text-slate-400 tabular-nums">{fpsDisplay} FPS</span>
        </div>
      </div>

      {/* Bottom-Right: TB100 Orientation Inset (ONLY shown when TB100 present / mock active, collapsible) */}
      {objectTelemetry.present &&
        (insetCollapsed ? (
          <button
            type="button"
            onClick={() => setInsetCollapsed(false)}
            className="glass-pill absolute bottom-3.5 right-3.5 z-10 flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-medium text-amber-200 transition hover:border-amber-400/40"
          >
            <Compass className="h-3.5 w-3.5 text-amber-400" />
            <span>显示朝向小窗</span>
          </button>
        ) : (
          <div className="pointer-events-none absolute bottom-3 right-3 z-10 w-[156px] overflow-hidden rounded-xl border border-white/10 bg-[#0b1018]/55 shadow-glass">
            <div className="flex items-center justify-between border-b border-white/10 bg-slate-950/75 px-2 py-1">
              <div className="flex items-center gap-1 text-[10px] font-semibold text-amber-300">
                <Compass className="h-3 w-3" />
                <span>TB100 朝向</span>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="font-mono text-[10px] text-emerald-400 tabular-nums">
                  {objectTelemetry.gravityG !== null
                    ? `${objectTelemetry.gravityG.toFixed(2)}g`
                    : '回放'}
                </span>
                <button
                  type="button"
                  onClick={() => setInsetCollapsed(true)}
                  title="收起朝向小窗"
                  className="pointer-events-auto rounded p-0.5 text-slate-400 hover:bg-white/10 hover:text-slate-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            </div>

            {/* Transparent window exposing scissor-rendered 3D inset */}
            <div className="h-[136px] w-full" />

            <div className="h-[46px] box-border border-t border-white/10 bg-slate-950/88 px-2 py-1.5 font-mono text-[10px] tabular-nums flex flex-col justify-center">
              <div className="flex items-center justify-between text-slate-300">
                <span className="text-slate-500">RPY°</span>
                <span>
                  {eulerDeg[0].toFixed(0)} / {eulerDeg[1].toFixed(0)} / {eulerDeg[2].toFixed(0)}
                </span>
              </div>
              <div className="mt-0.5 flex items-center justify-between text-slate-400">
                <span>|a| {accNorm.toFixed(2)}</span>
                <span>|ω| {omegaNorm !== null ? omegaNorm.toFixed(1) : '—'}</span>
              </div>
            </div>
          </div>
        ))}
    </div>
  );
};
