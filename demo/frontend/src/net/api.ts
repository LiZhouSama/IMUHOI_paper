import type {
  CalibrationState,
  CropCheckResult,
  InferJobStatus,
  LiveInferState,
  MeshInfo,
  ObjectProfile,
  PlaybackBundle,
  SmplhTemplate,
  StatusResponse,
  TakeSession,
} from '../types/protocol';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body && !(init.body instanceof FormData)
        ? { 'Content-Type': 'application/json' }
        : {}),
      ...(init?.headers ?? {}),
    },
  });

  const text = await res.text();
  let parsed: unknown = {};
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}: ${text.slice(0, 180)}`);
      }
      throw new Error(`Invalid JSON from ${url}`);
    }
  }

  if (!res.ok) {
    const errObj = parsed as { error?: string; message?: string; detail?: string };
    throw new Error(errObj.error || errObj.message || errObj.detail || `HTTP ${res.status} on ${url}`);
  }

  return parsed as T;
}

function postJson<T>(url: string, body?: Record<string, unknown>): Promise<T> {
  return requestJson<T>(url, {
    method: 'POST',
    body: JSON.stringify(body ?? {}),
  });
}

// --- Core Status & SMPL-H Template ---

export function getStatus(): Promise<StatusResponse> {
  return requestJson<StatusResponse>('/api/status');
}

export function getSmplhTemplate(): Promise<SmplhTemplate> {
  return requestJson<SmplhTemplate>('/api/smplh_template');
}

// --- Meshes & Profiles ---

export async function getMeshes(): Promise<MeshInfo[]> {
  const data = await requestJson<MeshInfo[] | { meshes?: MeshInfo[] }>('/api/meshes');
  return Array.isArray(data) ? data : data.meshes ?? [];
}

export function getMeshFileUrl(meshPath: string): string {
  return `/api/meshes/file?path=${encodeURIComponent(meshPath)}`;
}

export function uploadMesh(file: File): Promise<{ ok?: boolean; mesh?: MeshInfo; path?: string; name?: string }> {
  const fd = new FormData();
  fd.append('file', file);
  return requestJson('/api/meshes/upload', {
    method: 'POST',
    body: fd,
  });
}

export async function getProfiles(): Promise<ObjectProfile[]> {
  const data = await requestJson<ObjectProfile[] | { profiles?: ObjectProfile[] }>('/api/profiles');
  return Array.isArray(data) ? data : data.profiles ?? [];
}

export function saveProfile(profile: Partial<ObjectProfile>): Promise<{ ok?: boolean; profile?: ObjectProfile }> {
  return postJson('/api/profiles', profile as Record<string, unknown>);
}

export function deleteProfile(profileId: string): Promise<{ ok?: boolean }> {
  return requestJson(`/api/profiles/${encodeURIComponent(profileId)}`, {
    method: 'DELETE',
  });
}

// --- Calibration ---

export async function getCalibration(): Promise<CalibrationState> {
  const data = await requestJson<Record<string, unknown>>('/api/calibration');
  if (data && typeof data === 'object' && 'calibration' in data && data.calibration) {
    return data.calibration as CalibrationState;
  }
  return data as CalibrationState;
}

export function resetCalibration(): Promise<{ ok?: boolean; calibration?: CalibrationState }> {
  return postJson('/api/calibration/reset');
}

export function calibrateHuman(params: {
  duration_s: number;
  mode: string;
}): Promise<Record<string, unknown>> {
  return postJson('/api/calibration/human', params);
}

export function calibrateWorldGyro(params: {
  duration_s: number;
  hand: 'auto' | 'right' | 'left';
}): Promise<Record<string, unknown>> {
  return postJson('/api/calibration/world_gyro', params);
}

export function calibrateWorldStatic(params: {
  desired_facing: string;
}): Promise<Record<string, unknown>> {
  return postJson('/api/calibration/world_static', params);
}

export function calibrateObject2Pose(params: {
  step: 'pose1' | 'pose2' | 'solve';
  duration_s?: number;
  axis1?: string;
  axis2?: string;
}): Promise<Record<string, unknown>> {
  return postJson('/api/calibration/object_2pose', params);
}

export function calibrateObjectLevel(params: {
  duration_s: number;
}): Promise<Record<string, unknown>> {
  return postJson('/api/calibration/object_level', params);
}

export function updateObjectExtrinsic(params: {
  profile_id?: string | null;
  mesh_path?: string | null;
  mesh_scale?: number;
  euler_deg?: [number, number, number];
  R_sensor_from_obj?: number[][];
  lever_arm_sensor_m?: [number, number, number];
  default_touch_offset_obj_m?: [number, number, number];
}): Promise<Record<string, unknown>> {
  return postJson('/api/calibration/object_extrinsic', params);
}

export function probeDock(params: {
  anchor_joint: string;
  hand_offset_m: [number, number, number];
}): Promise<Record<string, unknown>> {
  return postJson('/api/calibration/dock_probe', params);
}

export function confirmObjectInit(params: {
  mode: 'dock' | 'palm_touch' | 'bimanual_clamp' | 'manual';
  anchor_joint?: string;
  hand_offset_m?: [number, number, number];
  obj_offset_m?: [number, number, number];
  snap_plane_y?: number | null;
  manual_pos?: [number, number, number] | null;
  contact_init?: [number, number, number];
}): Promise<Record<string, unknown>> {
  return postJson('/api/calibration/object_init', params);
}

// --- Verify Gate ---

export function lockVerifyGrasp(hand: 'right' | 'left'): Promise<Record<string, unknown>> {
  return postJson('/api/verify/lock_grasp', { hand });
}

export function resetVerifyGrasp(): Promise<Record<string, unknown>> {
  return postJson('/api/verify/reset_grasp');
}

export function approveVerify(approved: boolean): Promise<Record<string, unknown>> {
  return postJson('/api/verify/approve', { approved });
}

// --- Sensors & Mock ---

export function setMockMode(params: {
  enabled?: boolean;
  scenario?: string;
  action?: string;
}): Promise<Record<string, unknown>> {
  return postJson('/api/sensors/mock', params);
}

export function controlDirectSerial(params: {
  action: 'connect' | 'disconnect';
  port?: string;
  baud?: number;
}): Promise<Record<string, unknown>> {
  return postJson('/api/sensors/serial', params);
}

// --- Recording ---

export function startRecording(params: {
  seq_name: string;
  human_imu_source: 'real' | 'synth';
  acc_filter_mode: 'imuhoi_7_5hz' | 'standard_12hz' | 'raw';
  apply_lever_arm: boolean;
  enable_live_infer?: boolean;
}): Promise<Record<string, unknown>> {
  return postJson('/api/record/start', params);
}

export function stopRecording(): Promise<Record<string, unknown>> {
  return postJson('/api/record/stop');
}

// --- Sessions, Playback, Crop & Inference ---

export async function getSessions(): Promise<TakeSession[]> {
  const data = await requestJson<TakeSession[] | { sessions?: TakeSession[]; takes?: TakeSession[] }>(
    '/api/sessions'
  );
  if (Array.isArray(data)) return data;
  return data.sessions ?? data.takes ?? [];
}

export function getPlaybackBundle(
  takeId: string,
  ptFile?: string | null,
  inferFile?: string | null
): Promise<PlaybackBundle> {
  const params = new URLSearchParams();
  if (ptFile) params.set('pt', ptFile);
  if (inferFile) params.set('infer', inferFile);
  const qs = params.toString();
  return requestJson<PlaybackBundle>(
    `/api/sessions/${encodeURIComponent(takeId)}/playback${qs ? `?${qs}` : ''}`
  );
}

export function checkCropStart(
  takeId: string,
  ptFile: string,
  startFrame: number
): Promise<CropCheckResult> {
  const params = new URLSearchParams({
    pt: ptFile,
    start: String(Math.max(0, Math.round(startFrame))),
  });
  return requestJson<CropCheckResult>(
    `/api/sessions/${encodeURIComponent(takeId)}/crop_check?${params.toString()}`
  );
}

export function cropSession(
  takeId: string,
  params: {
    source_pt: string;
    start_frame: number;
    end_frame: number;
    reanchor_mode?: string;
    obj_trans_init_override?: [number, number, number] | null;
    contact_init_override?: [number, number, number] | null;
  }
): Promise<Record<string, unknown>> {
  return postJson(`/api/sessions/${encodeURIComponent(takeId)}/crop`, params);
}

export function reexportSession(
  takeId: string,
  params: {
    human_imu_source: 'real' | 'synth';
    acc_filter_mode: 'imuhoi_7_5hz' | 'standard_12hz' | 'raw';
    apply_lever_arm: boolean;
  }
): Promise<Record<string, unknown>> {
  return postJson(`/api/sessions/${encodeURIComponent(takeId)}/export`, params);
}

export function startInference(
  takeId: string,
  ptFile: string
): Promise<{ job_id: string; status?: string }> {
  return postJson(`/api/sessions/${encodeURIComponent(takeId)}/infer`, {
    pt_file: ptFile,
  });
}

export function getJobStatus(jobId: string): Promise<InferJobStatus> {
  return requestJson<InferJobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

// --- Session & Export Delete ---

export function deleteSession(
  takeId: string
): Promise<{ ok?: boolean; deleted_take_id?: string }> {
  return requestJson(`/api/sessions/${encodeURIComponent(takeId)}`, {
    method: 'DELETE',
  });
}

export function deleteSessionExport(
  takeId: string,
  filename: string
): Promise<{ ok?: boolean; deleted_file?: string; deleted_infer?: string | null }> {
  return requestJson(
    `/api/sessions/${encodeURIComponent(takeId)}/exports/${encodeURIComponent(filename)}`,
    {
      method: 'DELETE',
    }
  );
}

// --- Real-Time Streaming IMUHOI++ Inference ---

export function preloadLiveInfer(): Promise<{ ok?: boolean; live_infer?: LiveInferState }> {
  return postJson('/api/live_infer/preload');
}

export function startLiveInfer(params?: {
  human_imu_source?: 'real' | 'synth';
  use_object?: boolean;
  reset_from_current?: boolean;
}): Promise<{ ok?: boolean; live_infer?: LiveInferState }> {
  return postJson('/api/live_infer/start', params as Record<string, unknown> | undefined);
}

export function stopLiveInfer(): Promise<{ ok?: boolean; live_infer?: LiveInferState }> {
  return postJson('/api/live_infer/stop');
}

export function resetLiveInfer(): Promise<{ ok?: boolean; live_infer?: LiveInferState }> {
  return postJson('/api/live_infer/reset');
}

export function getLiveInferStatus(): Promise<{ ok?: boolean; live_infer?: LiveInferState }> {
  return requestJson('/api/live_infer/status');
}

// --- Server Lifecycle ---

export function shutdownServer(
  force = false
): Promise<{ ok: boolean; shutting_down?: boolean; message?: string }> {
  return postJson('/api/server/shutdown', { force });
}
