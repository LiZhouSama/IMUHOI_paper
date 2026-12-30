export type WorkflowStage = 'connect' | 'calibrate' | 'verify' | 'record';
export type AppMode = 'live' | 'playback';
export type CameraPreset = 'studio34' | 'front' | 'side' | 'top' | 'focus_object' | 'reset';

export type ObjectPosSource =
  | 'unknown'
  | 'rigid_grip'
  | 'confirmed_init'
  | 'ghost_anchor'
  | 'imuhoi_pred';

export interface ViewportLayers {
  xsensHuman: boolean;
  wireframe: boolean;
  skeleton: boolean;
  imuhoiPred: boolean;
  imu6Nodes: boolean;
  objectMesh: boolean;
  floorGrid: boolean;
}

export interface SmplhTemplate {
  vertices: number[][] | number[];
  faces: number[][] | number[];
  joints_rest: number[][];
  parents: number[];
  skin_indices: number[][] | number[];
  skin_weights: number[][] | number[];
  palm_indices: [number, number];
  sensor_joint_indices: number[];
  joint_names: string[];
}

export interface AlertItem {
  id: string;
  severity: 'error' | 'warning' | 'info';
  title: string;
  detail: string;
}

export interface XsensPoseHealth {
  connected: boolean;
  hz: number;
  age_ms: number;
  packets: number;
  drops: number;
  source: string;
  error: string | null;
}

export interface XsensTrackersHealth {
  connected: boolean;
  hz: number;
  age_ms: number;
  packets: number;
  total_trackers: number;
  imu6_present: boolean[];
  imu6_names: string[];
  imu6_missing: string[];
  hand_trackers: {
    right: boolean;
    left: boolean;
  };
  full17_ids?: number[];
  full17_names?: string[];
  full17_present?: boolean[];
  full17_missing?: string[];
  full17_count?: number;
  full17_sparse6_mask?: boolean[];
}

export interface Tb100Health {
  connected: boolean;
  hz: number;
  age_ms: number;
  packets: number;
  crc_errors: number;
  qos: number;
  temp_c: number | null;
  drift_ppm: number | null;
  source: string;
  error: string | null;
}

export interface RelayHealth {
  connected: boolean;
  clients: number;
  port: number;
  last_seen_age_ms: number | null;
}

export interface WebSerialHealth {
  connected: boolean;
  rtt_ms: number | null;
  clock_offset_s: number | null;
}

export interface MockHealth {
  enabled: boolean;
  scenario: string;
  active_action: string;
}

export interface SensorHealth {
  overall: 'ok' | 'degraded' | 'disconnected' | 'mock';
  xsens_pose: XsensPoseHealth;
  xsens_trackers: XsensTrackersHealth;
  tb100: Tb100Health;
  relay: RelayHealth;
  web_serial: WebSerialHealth;
  mock: MockHealth;
  alerts: AlertItem[];
}

export interface RecordingStatus {
  active: boolean;
  take_id: string | null;
  seq_name: string | null;
  elapsed_s: number;
  mxtp02_frames: number;
  mxtp23_frames: number;
  tb100_frames: number;
  drops: number;
}

export interface CalJobStatus {
  active: boolean;
  kind: string | null;
  progress: number;
  message: string;
}

export interface LiveHumanState {
  present: boolean;
  root_trans: [number, number, number];
  local_quats_xyzw: number[] | number[][];
  joints_24?: number[][];
  hand_quats_xyzw?: {
    left: [number, number, number, number];
    right: [number, number, number, number];
  };
}

export interface LiveObjectState {
  present: boolean;
  pos_source: ObjectPosSource;
  pos: [number, number, number] | null;
  quat_xyzw: [number, number, number, number];
  anchor_pos: [number, number, number] | null;
  anchor_quat_xyzw: [number, number, number, number] | null;
  acc_world: [number, number, number];
  omega_world: [number, number, number];
  gravity_g: number;
  mesh_path: string | null;
  mesh_scale: number;
}

export interface VerifyCheck {
  id: string;
  label: string;
  status: 'pass' | 'warn' | 'fail';
  value: string | number;
  threshold: string | number;
}

export interface LiveVerifyState {
  locked: boolean;
  hand: 'right' | 'left' | string;
  pred_quat_xyzw: [number, number, number, number] | null;
  grasp_err_deg: number | null;
  gravity_err_mps2: number | null;
  human_static_rms: number | null;
  checks: VerifyCheck[];
  all_pass: boolean;
}

export interface LiveImu6State {
  present_mask: boolean[];
  acc_norms: number[];
  static_rms: number | null;
  full17_present?: boolean[];
}

export type LiveInferStatus = 'idle' | 'loading' | 'armed' | 'warming_up' | 'running' | 'error';

export interface LiveInferState {
  active: boolean;
  status: LiveInferStatus;
  error: string | null;
  lookahead_frames: number;
  warmup_frames: number;
  warmup_target: number;
  frames_emitted: number;
  step_ms: number | null;
  device: string | null;
  human_imu_source: 'real' | 'synth' | string;
  pred_human: {
    root_trans: [number, number, number];
    local_quats_xyzw: number[] | number[][];
  } | null;
  pred_obj_pos: [number, number, number] | null;
  pred_obj_quat_xyzw: [number, number, number, number] | null;
  pred_contact: [number, number, number] | null;
  gt_human_delayed: {
    root_trans: [number, number, number];
    local_quats_xyzw: number[] | number[][];
  } | null;
}

export interface LiveFrame {
  type: 'live_frame';
  ts: number;
  health: SensorHealth;
  recording: RecordingStatus;
  cal_job: CalJobStatus;
  human: LiveHumanState;
  object: LiveObjectState;
  verify: LiveVerifyState;
  imu6: LiveImu6State;
  live_infer?: LiveInferState;
}

export interface MeshInfo {
  id?: string;
  name: string;
  path: string;
  rel_path?: string;
  category?: string;
  source?: string;
  ext?: string;
  size_bytes?: number;
}

export interface ObjectProfile {
  profile_id: string;
  name: string;
  mesh_path?: string | null;
  mesh_scale?: number;
  R_sensor_from_obj?: number[][];
  euler_deg?: [number, number, number];
  lever_arm_sensor_m?: [number, number, number];
  default_touch_offset_obj_m?: [number, number, number];
  notes?: string;
}

export interface CalibrationState {
  human_calibrated?: boolean;
  human_mode?: string;
  human_errors_deg?: number[];
  floor_shift_y?: number;

  world_calibrated?: boolean;
  world_method?: string;
  world_yaw_rad?: number;
  world_yaw_deg?: number;
  sync_dt_tb_to_xsens_s?: number;
  sync_dt_ms?: number;
  gyro_corr?: number;
  gyro_corr_mean?: number;
  wahba_tilt_deg?: number;
  residual_tilt_deg?: number;

  obj_extrinsic_calibrated?: boolean;
  profile_id?: string | null;
  mesh_path?: string | null;
  mesh_scale?: number;
  R_sensor_from_obj?: number[][];
  euler_deg?: [number, number, number];
  lever_arm_sensor_m?: [number, number, number];
  default_touch_offset_obj_m?: [number, number, number];

  dock_pos?: [number, number, number] | null;
  dock_position?: [number, number, number] | null;

  obj_init_confirmed?: boolean;
  obj_init_mode?: string | null;
  obj_trans_init?: [number, number, number] | null;
  contact_init?: [number, number, number];

  verify_approved?: boolean;
  approved?: boolean;
  [key: string]: unknown;
}

export interface StatusResponse {
  ok?: boolean;
  wsl_eth0_ip?: string;
  http_port?: number;
  ws_port?: number;
  udp_port?: number;
  relay_port?: number;
  health?: SensorHealth;
  recording?: RecordingStatus;
  calibration?: CalibrationState;
  inference?: {
    available: boolean;
    gpu_name?: string;
    free_vram_gb?: number;
    reason?: string;
  };
  [key: string]: unknown;
}

export interface ExportFileEntry {
  filename: string;
  path?: string;
  rel_path?: string;
  is_crop?: boolean;
  num_frames?: number;
  duration_s?: number;
  infer_file?: string | null;
  has_infer?: boolean;
  inference_ready?: boolean;
  inference_warning?: string | null;
  created_at?: string;
  human_imu_source?: string;
  acc_filter_mode?: string;
}

export interface TakeSession {
  take_id: string;
  seq_name: string;
  created_at?: string;
  duration_s?: number;
  num_frames?: number;
  mxtp02_frames?: number;
  mxtp23_frames?: number;
  tb100_frames?: number;
  has_raw?: boolean;
  mesh_path?: string | null;
  exports: ExportFileEntry[];
  infer_files?: string[];
  [key: string]: unknown;
}

export interface PlaybackBundle {
  take_id?: string;
  pt_file?: string;
  infer_file?: string | null;
  inference_ready?: boolean;
  inference_warning?: string | null;
  meta: Record<string, unknown>;
  fps: number;
  num_frames: number;
  local_quats_xyzw: number[][][]; // [T][52][4]
  root_trans: number[][]; // [T][3]
  joints_24?: number[][][]; // [T][24][3]
  obj_rot_xyzw: number[][]; // [T][4]
  obj_trans: number[][]; // [T][3]
  obj_trans_source: string;
  obj_mesh_path: string | null;
  obj_mesh_scale?: number;
  pred_human: {
    local_quats_xyzw: number[][][];
    root_trans: number[][];
  } | null;
  pred_obj_trans: number[][] | null;
  pred_contact: number[][] | null;
  waveforms: {
    hand_speed: number[];
    obj_acc: number[];
    imu6_norm?: number[];
    drop_frames: number[];
  };
}

export interface CropCheckResult {
  is_stationary: boolean;
  hand_speed_mps: number;
  root_speed_mps: number;
  obj_acc_mps2: number;
  warning: string | null;
}

export interface InferJobStatus {
  job_id: string;
  take_id?: string;
  pt_file?: string;
  status: 'queued' | 'loading' | 'running' | 'done' | 'error';
  progress: number;
  message: string;
  infer_file?: string | null;
  error?: string | null;
}

export interface ToastItem {
  id: string;
  severity: 'success' | 'info' | 'warning' | 'error';
  title: string;
  detail?: string;
  copyText?: string;
}

export const IMU6_SLOT_LABELS = [
  '骨盆',
  '左小腿',
  '右小腿',
  '头部',
  '左小臂',
  '右小臂',
] as const;

export const XSENS_17_TRACKER_IDS = [
  1, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22,
] as const;

export const XSENS_17_TRACKER_NAMES = [
  'Pelvis',
  'T8',
  'Head',
  'RightShoulder',
  'RightUpperArm',
  'RightForearm',
  'RightHand',
  'LeftShoulder',
  'LeftUpperArm',
  'LeftForearm',
  'LeftHand',
  'RightUpperLeg',
  'RightLowerLeg',
  'RightFoot',
  'LeftUpperLeg',
  'LeftLowerLeg',
  'LeftFoot',
] as const;

export const XSENS_17_LABELS_ZH = [
  '骨盆',
  '胸椎T8',
  '头部',
  '右肩',
  '右大臂',
  '右小臂',
  '右手',
  '左肩',
  '左大臂',
  '左小臂',
  '左手',
  '右大腿',
  '右小腿',
  '右脚',
  '左大腿',
  '左小腿',
  '左脚',
] as const;

export const XSENS_17_SPARSE6_MASK = [
  true,  // 0: Pelvis (1)
  false, // 1: T8 (5)
  true,  // 2: Head (7)
  false, // 3: R-Shoulder (8)
  false, // 4: R-UpperArm (9)
  true,  // 5: R-Forearm (10)
  false, // 6: R-Hand (11)
  false, // 7: L-Shoulder (12)
  false, // 8: L-UpperArm (13)
  true,  // 9: L-Forearm (14)
  false, // 10: L-Hand (15)
  false, // 11: R-UpperLeg (16)
  true,  // 12: R-LowerLeg (17)
  false, // 13: R-Foot (18)
  false, // 14: L-UpperLeg (20)
  true,  // 15: L-LowerLeg (21)
  false, // 16: L-Foot (22)
] as const;

const FALSE_17: boolean[] = Array.from({ length: 17 }, () => false);

export const DEFAULT_HEALTH: SensorHealth = {
  overall: 'disconnected',
  xsens_pose: {
    connected: false,
    hz: 0,
    age_ms: 9999,
    packets: 0,
    drops: 0,
    source: 'none',
    error: null,
  },
  xsens_trackers: {
    connected: false,
    hz: 0,
    age_ms: 9999,
    packets: 0,
    total_trackers: 0,
    imu6_present: [false, false, false, false, false, false],
    imu6_names: ['Pelvis', 'LeftLowerLeg', 'RightLowerLeg', 'Head', 'LeftForearm', 'RightForearm'],
    imu6_missing: ['Pelvis', 'LeftLowerLeg', 'RightLowerLeg', 'Head', 'LeftForearm', 'RightForearm'],
    hand_trackers: { right: false, left: false },
    full17_ids: [...XSENS_17_TRACKER_IDS],
    full17_names: [...XSENS_17_TRACKER_NAMES],
    full17_present: [...FALSE_17],
    full17_missing: [...XSENS_17_TRACKER_NAMES],
    full17_count: 0,
    full17_sparse6_mask: [...XSENS_17_SPARSE6_MASK],
  },
  tb100: {
    connected: false,
    hz: 0,
    age_ms: 9999,
    packets: 0,
    crc_errors: 0,
    qos: 0,
    temp_c: null,
    drift_ppm: null,
    source: 'none',
    error: null,
  },
  relay: {
    connected: false,
    clients: 0,
    port: 17900,
    last_seen_age_ms: null,
  },
  web_serial: {
    connected: false,
    rtt_ms: null,
    clock_offset_s: null,
  },
  mock: {
    enabled: false,
    scenario: 'studio_demo',
    active_action: 'idle',
  },
  alerts: [],
};

export const DEFAULT_RECORDING: RecordingStatus = {
  active: false,
  take_id: null,
  seq_name: null,
  elapsed_s: 0,
  mxtp02_frames: 0,
  mxtp23_frames: 0,
  tb100_frames: 0,
  drops: 0,
};

export const DEFAULT_CAL_JOB: CalJobStatus = {
  active: false,
  kind: null,
  progress: 0,
  message: '',
};

export const DEFAULT_VERIFY: LiveVerifyState = {
  locked: false,
  hand: 'right',
  pred_quat_xyzw: null,
  grasp_err_deg: null,
  gravity_err_mps2: null,
  human_static_rms: null,
  checks: [],
  all_pass: false,
};

export const DEFAULT_IMU6: LiveImu6State = {
  present_mask: [false, false, false, false, false, false],
  acc_norms: [0, 0, 0, 0, 0, 0],
  static_rms: null,
  full17_present: [...FALSE_17],
};

export const DEFAULT_OBJECT: LiveObjectState = {
  present: false,
  pos_source: 'unknown',
  pos: null,
  quat_xyzw: [0, 0, 0, 1],
  anchor_pos: null,
  anchor_quat_xyzw: null,
  acc_world: [0, 0, 0],
  omega_world: [0, 0, 0],
  gravity_g: 1.0,
  mesh_path: null,
  mesh_scale: 1.0,
};

export const DEFAULT_LIVE_INFER: LiveInferState = {
  active: false,
  status: 'idle',
  error: null,
  lookahead_frames: 10,
  warmup_frames: 0,
  warmup_target: 11,
  frames_emitted: 0,
  step_ms: null,
  device: null,
  human_imu_source: 'real',
  pred_human: null,
  pred_obj_pos: null,
  pred_obj_quat_xyzw: null,
  pred_contact: null,
  gt_human_delayed: null,
};
