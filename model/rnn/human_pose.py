"""
HumanPoseModule: 预测人体姿态和根节点位移
Stage 1 - 可独立训练
支持noTrans模式：不预测根节点位移，使用GT位移
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from human_body_prior.body_model.body_model import BodyModel
from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_rotation_6d

from utils.capture_geometry import matrix_to_axis_angle, rigid_transform_joints
from utils.human_pose import (
    SMPL_PARENTS,
    WRIST_JOINT_INDICES,
    build_smpl24_joint_positions,
    load_body_models_from_cfg,
    normalize_body_model_type,
    forward_body_model_joints,
    select_hand_anchor_positions,
    select_wrist_positions,
)

from .base import RNN, RNNWithInit, SubPoser
from .online import (
    append_stream_data,
    infer_batch_seq,
    normalize_inference_mode,
    resolve_online_lookahead,
    resolve_online_window,
    slice_time_dict,
    TimeDictAccumulator,
    _history_tensor,
    update_data_inits_from_history,
)
from configs import (
    FRAME_RATE,
    _SENSOR_NAMES,
    _SENSOR_VEL_NAMES,
    _REDUCED_POSE_NAMES,
    _REDUCED_INDICES,
    _IGNORED_INDICES,
    _SENSOR_ROT_INDICES,
    _VEL_SELECTION_INDICES,
)


class HumanPoseModule(nn.Module):
    """
    人体姿态预测模块
    
    Args:
        cfg: 配置对象
        device: 设备
        no_trans: 是否禁用根节点位移预测（使用GT位移）
    """
    def __init__(self, cfg, device, no_trans=False):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.no_trans = no_trans
        self.num_human_imus = getattr(cfg, "num_human_imus", len(_SENSOR_NAMES))
        self.imu_dim = getattr(cfg, "imu_dim", 9)
        n_hidden = getattr(cfg, "human_pose_hidden", 200)
        num_layer = getattr(cfg, "human_pose_layers", 2)
        dropout = getattr(cfg, "human_pose_dropout", 0.2)
        self.fps = float(getattr(cfg, "frame_rate", FRAME_RATE))
        # Output smoothing (no retraining).  The hand jitter has two white-noise
        # sources: the posers' per-frame regression noise and -- larger -- the
        # orientation noise of the root/forearm sensors, which enters FK directly.
        # A centred Savitzky-Golay filter (half-width in frames, local polynomial
        # order) is applied to the predicted pose, to the sensor orientations used
        # for FK (the network inputs stay raw) and to the root velocity.  Online,
        # the published frame sits `online_lookahead` frames before the window end,
        # so any half-width <= lookahead is a zero-lag filter there.
        self.smoothing_half_width = max(0, int(getattr(cfg, "human_pose_smoothing_half_width", 0) or 0))
        self.smoothing_polyorder = max(0, int(getattr(cfg, "human_pose_smoothing_polyorder", 2)))
        self.sensor_names = list(_SENSOR_NAMES)
        self.v_names = list(_SENSOR_VEL_NAMES)
        self.p_names = list(_REDUCED_POSE_NAMES)
        self._foot_joint_indices = (7, 8)
        n_glb = 6

        # 姿态预测器配置
        self.posers_config = [
            {
                "sensor": ["Root", "LeftLowerLeg", "RightLowerLeg", "Head"],
                "velocity": ["Root", "LeftFoot", "RightFoot", "Head"],
                "pose": ["LeftHip", "RightHip"],
            },
            {
                "sensor": ["Root", "Head"],
                "velocity": ["Root", "Head"],
                "pose": ["Spine1", "Spine2", "Spine3", "Neck"],
            },
            {
                "sensor": ["Root", "LeftForeArm", "RightForeArm"],
                "velocity": ["LeftHand", "RightHand"],
                "pose": ["LeftCollar", "RightCollar", "LeftShoulder", "RightShoulder"],
            },
        ]

        # 构建子姿态预测器
        self.posers = nn.ModuleList()
        for config in self.posers_config:
            n_sensor = len(config["sensor"])
            n_input = n_sensor * self.imu_dim + n_glb
            v_output = len(config["velocity"]) * 3
            p_output = len(config["pose"]) * 6
            self.posers.append(
                SubPoser(
                    n_input=n_input,
                    v_output=v_output,
                    p_output=p_output,
                    n_hidden=n_hidden,
                    num_layer=num_layer,
                    dropout=dropout,
                    extra_dim=n_glb,
                )
            )

        # 全局特征网络
        human_feature_dim = self.num_human_imus * self.imu_dim
        self.glb = RNN(
            n_input=human_feature_dim,
            n_output=n_glb,
            n_hidden=36,
            n_rnn_layer=1,
            dropout=dropout,
        )

        # 根节点位移预测网络（仅在非noTrans模式下使用）
        if not no_trans:
            n_feet_vel = 6
            n_feet_imu = 2 * self.imu_dim
            n_torso_vel = 18
            n_torso_imu = 2 * self.imu_dim

            self.tran_b1 = RNN(
                n_input=n_feet_vel + n_feet_imu + n_glb,
                n_output=2,
                n_hidden=64,
                n_rnn_layer=2,
                bidirectional=True,
                dropout=dropout,
            )
            self.tran_b2 = RNN(
                n_input=n_torso_vel + n_torso_imu + n_glb,
                n_output=3,
                n_hidden=128,
                n_rnn_layer=2,
                bidirectional=False,
                dropout=dropout,
            )
            self.register_buffer(
                "torso_joints", torch.tensor([0, 3, 6, 9, 12, 15], dtype=torch.long), persistent=False
            )
            self.prob_threshold = (0.5, 0.9)
            # Small downward bias on the contact branch: paired with the floor
            # clamp below it pulls the root back down whenever foot integration
            # drifts it upward. 0.018 is metres per second here (0.6 mm/frame at
            # 30 fps), the rate this pipeline used before the m/s unit fix.
            # Reading it as a per-frame displacement instead sinks the root ~1 m
            # per 60-frame window, which leaves the clamp — not the network —
            # deciding the root height on almost every frame.
            self.register_buffer(
                "gravity_velocity", torch.tensor([0.0, -0.018, 0.0], dtype=torch.float32), persistent=False
            )
            # The floor clamp compares against joints 7/8, which are ankles, not
            # soles, so clamping them at y=0 would sink the root by the ankle's
            # own height on every supported frame.  Under the canonical neutral
            # zero-betas skeleton every dataset is grounded on the lowest foot
            # joint (7/8/10/11) instead of the mesh sole, and the per-sequence
            # minimum of min(y7, y8) is then 0.024/0.039/0.011/0.000/0.000 m at
            # worst over OMOMO/PAHOI/BEHAVE/IMHD/HODome.  Because the correction
            # is a cummax -- once lifted, never released -- a threshold above
            # those minima injects a permanent root lift on ground-truth motion:
            # the old 0.0765 calibration (measured on shaped, gendered GT) costs
            # 1.6-2.2 cm on ~90% of the SMPL-H sequences.  0.03 keeps the clamp
            # useful while firing on <7% of OMOMO/PAHOI/BEHAVE/IMHD sequences
            # for <0.05 cm; HODome still fires on 14% of its sequences (0.41 cm)
            # because some of its poses legitimately rest an ankle on the floor.
            self.floor_height = 0.03
            self.prevent_floor_penetration = True

        # SMPL相关
        # Public host metadata (also used by eval); never move this tensor with .to().
        self.smpl_parents = torch.tensor(SMPL_PARENTS, device="cpu", dtype=torch.long)
        self.body_model = None
        self.body_model_device = None
        try:
            # A config may declare one `body_model_path` or a `body_model_paths`
            # map.  Holding every declared family lets FK run in the same
            # skeleton that produced each sample's ground truth; OMOMO/PAHOI are
            # SMPL-X while AMASS/BEHAVE/HODome/IMHD are SMPL-H.
            models, default_type = load_body_models_from_cfg(cfg, num_betas=16)
            self.body_models = nn.ModuleDict(models)
            self.default_body_model_type = default_type
            self.body_model = self.body_models[default_type]
            self.body_model_device = torch.device("cpu")
        except Exception as exc:
            print(f"加载Body Model失败: {exc}")
            exit()

        if isinstance(_VEL_SELECTION_INDICES, torch.Tensor):
            self.vel_indices = _VEL_SELECTION_INDICES.tolist()
        else:
            self.vel_indices = list(_VEL_SELECTION_INDICES)

        self._generate_indices_list()
        self.hand_joint_indices = tuple(WRIST_JOINT_INDICES)

        if str(getattr(cfg, "recurrent_core", "lstm")).lower() != "lstm":
            from model.mamba2 import apply_recurrent_core
            apply_recurrent_core(self, cfg)

    def _joint_index(self, indices, device):
        """Reuse device indices; e.g. x[:, [0, 3]] otherwise copies a host list every call."""
        cache = self.__dict__.setdefault("_joint_index_cache", {})
        key = (tuple(indices), device)
        index = cache.get(key)
        if index is None:
            # Training may follow an inference-mode warmup on the same module.
            # Autograd needs to save these indices for a gather/scatter backward.
            with torch.inference_mode(False):
                index = torch.tensor(key[0], dtype=torch.long, device=device)
            cache[key] = index
        return index

    def graph_dependencies(self):
        """Strong references for a captured forward; keep the tuple with the graph until disposal."""
        return tuple(
            tensor
            for name in ("_smoothing_matrix_cache", "_smpl24_rest_cache", "_joint_index_cache")
            for tensor in self.__dict__.get(name, {}).values()
        )

    def _chain_parents(self):
        parents = getattr(self, "_parent_ids", None)
        if parents is None:  # Partially constructed modules may only have the host table.
            parents = tuple(self.smpl_parents.tolist())
            self._parent_ids = parents
        return parents

    def _find_indices(self, names, pool):
        return [pool.index(name) for name in names]

    def _v_init_to_name_table(self, v_init):
        """Map a published-layout velocity initializer to the ``v_names`` table.

        Online windows rebuild ``v_init`` from the published ``v_pred``, which concatenates the
        SubPoser outputs in poser order: [Root, LeftFoot, RightFoot, Head | Root, Head | LeftHand,
        RightHand].  Training and offline inference pass the ``v_names`` layout [Root, LeftFoot,
        RightFoot, Head, LeftHand, RightHand], and every SubPoser indexes ``v_init`` by that table.
        Without this mapping the upper-limb SubPoser read the trunk poser's Root/Head velocities
        instead of the wrists.  A duplicated name takes its first occurrence (lower-body poser).
        """
        pred_names = [name for config in self.posers_config for name in config["velocity"]]
        if v_init.dim() != 3 or v_init.shape[1] != len(pred_names) or len(pred_names) == len(self.v_names):
            return v_init
        slots = self._joint_index([pred_names.index(name) for name in self.v_names], v_init.device)
        return v_init[:, slots, :]

    def _generate_indices_list(self):
        self.indices = []
        for config in self.posers_config:
            self.indices.append({
                "sensor_indices": self._find_indices(config["sensor"], self.sensor_names),
                "v_indices": self._find_indices(config["velocity"], self.v_names),
                "p_indices": self._find_indices(config["pose"], self.p_names),
            })

    def _prob_to_weight(self, p):
        p_clamped = p.clamp(self.prob_threshold[0], self.prob_threshold[1])
        return (p_clamped - self.prob_threshold[0]) / (self.prob_threshold[1] - self.prob_threshold[0] + 1e-8)

    def _global2local(self, global_rotmats, parents):
        batch_size, num_joints, _, _ = global_rotmats.shape
        local_rotmats = torch.zeros_like(global_rotmats)
        local_rotmats[:, 0] = global_rotmats[:, 0]
        for i in range(1, num_joints):
            parent_idx = parents[i]
            R_parent = global_rotmats[:, parent_idx]
            R_parent_inv = R_parent.transpose(-1, -2)
            local_rotmats[:, i] = torch.matmul(R_parent_inv, global_rotmats[:, i])
        ignored = self._joint_index(_IGNORED_INDICES, global_rotmats.device)
        local_rotmats[:, ignored] = torch.eye(
            3, device=global_rotmats.device, dtype=global_rotmats.dtype
        ).view(1, 1, 3, 3).repeat(batch_size, len(_IGNORED_INDICES), 1, 1)
        return local_rotmats

    def _reduced_glb_6d_to_full_glb_mat(self, glb_reduced_pose, orientation):
        root_rotation = orientation[:, 0]
        reduced_rot = rotation_6d_to_matrix(glb_reduced_pose.reshape(-1, 6)).reshape(
            glb_reduced_pose.shape[0], len(_REDUCED_POSE_NAMES), 3, 3
        )
        reduced_rot_global = torch.matmul(root_rotation.unsqueeze(1), reduced_rot)
        orientation_global = orientation.clone()
        orientation_global[:, 1:] = torch.matmul(root_rotation.unsqueeze(1), orientation[:, 1:])
        dtype = glb_reduced_pose.dtype
        device = glb_reduced_pose.device
        full_pose = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3).repeat(
            glb_reduced_pose.shape[0], 24, 1, 1
        )
        full_pose[:, self._joint_index(_REDUCED_INDICES, device)] = reduced_rot_global
        full_pose[:, self._joint_index(_SENSOR_ROT_INDICES, device)] = orientation_global
        parents = self._chain_parents()
        ignored_parents = self._joint_index(tuple(parents[i] for i in _IGNORED_INDICES), device)
        # One simultaneous assignment: ignored children read their parent's *old* rotation.
        ignored = self._joint_index(_IGNORED_INDICES, device)
        full_pose[:, ignored] = full_pose[:, ignored_parents]
        return full_pose

    def _resolve_batch_body_model_types(self, body_model_type, batch_size: int):
        """Normalise a batch's declared family into one entry per sample.

        Accepts what the collate produces: a single string, or a list of strings
        of length ``batch_size``.  Families this module did not load fall back to
        the default so an unexpected value degrades instead of crashing.
        """
        if body_model_type is None:
            return [self.default_body_model_type] * batch_size
        if isinstance(body_model_type, str):
            body_model_type = [body_model_type] * batch_size
        resolved = []
        for value in list(body_model_type)[:batch_size]:
            name = normalize_body_model_type(value)
            resolved.append(name if name in self.body_models else self.default_body_model_type)
        while len(resolved) < batch_size:
            resolved.append(self.default_body_model_type)
        return resolved

    def _smpl24_rest_joints(self, family: str, device, dtype) -> torch.Tensor:
        """Zero-betas SMPL-24 rest joints for one family, cached per device.

        Only 24 of the body model's 52/55 joints are ever used, and with zero
        betas the rest pose is constant, so it is computed once instead of being
        re-derived from the shaped template on every call.
        """
        cache = self.__dict__.setdefault("_smpl24_rest_cache", {})
        key = (family, str(device), str(dtype))
        cached = cache.get(key)
        if cached is None:
            joints = forward_body_model_joints(
                self.body_models[family], fallback_to_full=False
            )
            cached = build_smpl24_joint_positions(joints)[0].to(device=device, dtype=dtype)
            cache[key] = cached
        return cached

    def _fk_from_smpl24_rest(self, pose_aa: torch.Tensor, families) -> torch.Tensor:
        """Rigid-transform 24 joints directly from per-sample rest offsets.

        Equivalent to running each family's full body model and then selecting
        body-22 plus the palms: joints 0..21 share a kinematic tree across
        families, and the palms inherit the wrist transform because their local
        rotation is identity.  Doing it over 24 joints instead of 52/55 makes a
        mixed-family batch cost the same as a single-family one.
        """
        from human_body_prior.body_model.lbs import batch_rodrigues

        batch_size, seq_len = pose_aa.shape[:2]
        device, dtype = pose_aa.device, pose_aa.dtype
        rot_mats = batch_rodrigues(pose_aa.reshape(-1, 3), dtype=dtype).reshape(
            batch_size * seq_len, 24, 3, 3
        )
        rest = torch.stack(
            [self._smpl24_rest_joints(family, device, dtype) for family in families]
        )
        rest = rest.unsqueeze(1).expand(batch_size, seq_len, 24, 3).reshape(
            batch_size * seq_len, 24, 3
        )
        parents = self._chain_parents()
        joints = rigid_transform_joints(rot_mats, rest, parents, self._joint_index(parents[1:], device))
        return joints.reshape(batch_size, seq_len, 24, 3)

    def _compute_fk_joints_batched(
        self,
        glb_p_out_tensor: torch.Tensor,
        orientation: torch.Tensor,
        body_model_type=None,
    ):
        if self.body_model is None:
            return None

        batch_size, seq_len, _ = glb_p_out_tensor.shape
        device = glb_p_out_tensor.device
        BT = batch_size * seq_len

        with torch.cuda.amp.autocast(enabled=False):
            glb_pose = glb_p_out_tensor.float().reshape(
                BT, len(_REDUCED_POSE_NAMES), 6
            )
            orientation = orientation.float()[:, :, : len(_SENSOR_ROT_INDICES)].reshape(
                BT, len(_SENSOR_ROT_INDICES), 3, 3
            )
            full_glb = self._reduced_glb_6d_to_full_glb_mat(glb_pose, orientation)
            local_pose = self._global2local(full_glb, self._chain_parents())
            pose_aa = matrix_to_axis_angle(local_pose.reshape(-1, 3, 3)).reshape(
                batch_size, seq_len, 24, 3
            )

        families = self._resolve_batch_body_model_types(body_model_type, batch_size)
        try:
            with torch.no_grad():
                joints = self._fk_from_smpl24_rest(pose_aa, families)
            return joints
        except Exception as exc:
            print(f"FK计算失败: {exc}")
            return None

    def _compute_torso_velocity_batched(self, joints_pos: torch.Tensor):
        if joints_pos is None:
            return None
        batch_size, seq_len, _, _ = joints_pos.shape
        device = joints_pos.device

        if isinstance(self.torso_joints, torch.Tensor):
            torso_idx = self.torso_joints.to(device=device, dtype=torch.long)
        else:
            torso_idx = self._joint_index(self.torso_joints, device)
        torso_pos = torch.index_select(joints_pos, dim=2, index=torso_idx).contiguous()

        torso_vel = torch.zeros_like(torso_pos)
        if seq_len > 1:
            torso_vel[:, 1:] = (torso_pos[:, 1:] - torso_pos[:, :-1]) * self.fps
            torso_vel[:, 0] = torso_vel[:, 1]
        return torso_vel.view(batch_size, seq_len, -1)

    def _compute_root_velocity_from_trans(self, trans: torch.Tensor):
        if trans is None:
            return None
        if trans.dim() == 2:
            trans = trans.unsqueeze(1)
        vel = torch.zeros_like(trans)
        if trans.size(1) > 1:
            vel[:, 1:] = (trans[:, 1:] - trans[:, :-1]) * self.fps
            vel[:, 0] = vel[:, 1]
        return vel

    def _apply_ground_correction(
        self,
        root_trans: torch.Tensor,
        joints_pos: torch.Tensor,
        preserve_first_frame: bool = True,
    ):
        """Lift the root so the lower foot never penetrates the ground plane.

        The correction is upward-only and monotonically non-decreasing over the
        window, matching TransPose's floor clamp.  A foot is never pulled *down*
        onto the plane: the contact head is supervised with a pure speed
        threshold (``compute_foot_contact_labels``), so "in contact" means
        "stationary", not "at floor height", and joints 7/8 are ankles, which
        stay ~0.08 m above the ground while standing.

        The ground plane is the fixed world-space plane y=0, so root_trans_y
        must be added to the translation-free FK joints before comparing.
        """
        batch_size, seq_len, _ = root_trans.shape
        zero_correction = root_trans.new_zeros(batch_size, seq_len)
        if joints_pos is None or not getattr(self, "prevent_floor_penetration", False):
            return root_trans, zero_correction

        if joints_pos.size(2) <= max(self._foot_joint_indices):
            return root_trans, zero_correction

        foot_indices = self._joint_index(self._foot_joint_indices, joints_pos.device)
        foot_local_y = torch.index_select(
            joints_pos[..., 1], dim=2, index=foot_indices
        ).to(device=root_trans.device, dtype=root_trans.dtype)
        foot_world_y = foot_local_y + root_trans[..., 1:2]
        penetration = F.relu(self.floor_height - foot_world_y.amin(dim=-1))
        if preserve_first_frame:
            penetration = torch.cat(
                (torch.zeros_like(penetration[:, :1]), penetration[:, 1:]), dim=1
            )

        # Lift by the deepest penetration seen so far, so a frame that clears
        # the floor never drags the root back down.  Applied incrementally on
        # the already-corrected trajectory (online), this recursion reproduces
        # the same offsets frame by frame.
        correction = torch.cummax(penetration, dim=1).values
        corrected = torch.stack(
            (
                root_trans[..., 0],
                root_trans[..., 1] + correction,
                root_trans[..., 2],
            ),
            dim=-1,
        )
        return corrected, correction

    def _integrate_root_velocity(self, root_velocities: torch.Tensor):
        displacement = torch.zeros_like(root_velocities)
        if root_velocities.size(1) > 1:
            displacement[:, 1:] = torch.cumsum(
                root_velocities[:, 1:], dim=1
            ) / self.fps
        return displacement

    def _root_velocity_from_translation(
        self,
        root_trans: torch.Tensor,
        first_velocity: torch.Tensor = None,
    ):
        velocity = torch.zeros_like(root_trans)
        if first_velocity is not None:
            velocity[:, 0] = first_velocity[:, 0]
        if root_trans.size(1) > 1:
            velocity[:, 1:] = (
                root_trans[:, 1:] - root_trans[:, :-1]
            ) * self.fps
        return velocity

    @staticmethod
    def _savgol_center_kernel(half_width: int, polyorder: int) -> torch.Tensor:
        """Savitzky-Golay smoothing weights for the centre sample of a 2h+1 window."""
        offsets = torch.arange(-half_width, half_width + 1, dtype=torch.float64)
        order = min(int(polyorder), 2 * half_width)
        design = torch.stack([offsets ** power for power in range(order + 1)], dim=-1)
        return torch.linalg.pinv(design)[0].to(torch.float32)

    def _smoothing_matrix(self, seq_len: int, device) -> torch.Tensor:
        """``[T, T]`` filter: row t holds the centre-sample kernel of the widest symmetric support at t."""
        cache = self.__dict__.setdefault("_smoothing_matrix_cache", {})
        key = (int(seq_len), str(device), self.smoothing_half_width, self.smoothing_polyorder)
        matrix = cache.get(key)
        if matrix is None:
            # This constant also participates in matmul backward if the same module
            # goes back to training after an inference-mode cache fill.
            with torch.inference_mode(False):
                matrix = torch.zeros(seq_len, seq_len, dtype=torch.float32)
                kernels = {}
                for frame in range(seq_len):
                    half = min(self.smoothing_half_width, frame, seq_len - 1 - frame)
                    if half not in kernels:
                        kernels[half] = self._savgol_center_kernel(half, self.smoothing_polyorder)
                    matrix[frame, frame - half:frame + half + 1] = kernels[half]
                matrix = matrix.to(device)
            if len(cache) > 16:
                cache.clear()
            cache[key] = matrix
        return matrix

    def _temporal_smooth(self, x: torch.Tensor) -> torch.Tensor:
        """Centred Savitzky-Golay smoothing over time of ``[B, T, ...]``.

        The support stays symmetric and shrinks towards the window edges, so the
        filter never lags; polynomial motion up to the configured order is
        reproduced exactly (order 0 is a plain moving average).  Runs in fp32
        outside autocast: half precision would put its own noise on the result.
        """
        seq_len = x.shape[1]
        if self.smoothing_half_width <= 0 or seq_len < 3:
            return x
        with torch.autocast(device_type=x.device.type, enabled=False):
            value = x.float().reshape(x.shape[0], seq_len, -1)
            out = torch.matmul(self._smoothing_matrix(seq_len, x.device), value)
        return out.reshape(x.shape).to(x.dtype)

    def fk_orientation_6d(self, human_imu: torch.Tensor) -> torch.Tensor:
        """Sensor orientations ``[B, T, S, 6]`` as used for FK (smoothed when enabled)."""
        orientation_6d = human_imu[..., -6:]
        if self.smoothing_half_width > 0:
            orientation_6d = self._smooth_rotation_6d(orientation_6d)
        return orientation_6d

    def smooth_history_init(self, history_value: torch.Tensor, index: int, is_rotation: bool) -> torch.Tensor:
        """Published ``[B, T, D]`` value at ``index``, smoothed over the published frames around it."""
        length = history_value.shape[1]
        center = index if index >= 0 else length + index
        if self.smoothing_half_width <= 0:
            return history_value[:, center].detach()
        lo = max(0, center - self.smoothing_half_width)
        hi = min(length, center + self.smoothing_half_width + 1)
        window = history_value[:, lo:hi].detach()
        if is_rotation:
            window = window.reshape(window.shape[0], window.shape[1], -1, 6)
            smoothed = self._smooth_rotation_6d(window)
        else:
            smoothed = self._temporal_smooth(window)
        return smoothed[:, center - lo].reshape(history_value.shape[0], -1)

    def _smooth_rotation_6d(self, rot6d: torch.Tensor) -> torch.Tensor:
        """Smooth 6D rotations over time and project back onto valid rotations."""
        with torch.autocast(device_type=rot6d.device.type, enabled=False):
            smoothed = self._temporal_smooth(rot6d.float())
            projected = matrix_to_rotation_6d(rotation_6d_to_matrix(smoothed.reshape(-1, 6)))
        return projected.reshape(rot6d.shape).to(rot6d.dtype)

    def _fuse_velocities_batched(
        self,
        root_vel_local: torch.Tensor,
        contact_logits: torch.Tensor,
        joints_pos: torch.Tensor,
        root_rotation: torch.Tensor,
        previous_foot_pos: torch.Tensor = None,
    ):
        device = root_vel_local.device
        batch_size, seq_len, _ = root_vel_local.shape
        tran_b2_vel = torch.matmul(root_rotation, root_vel_local.unsqueeze(-1)).squeeze(-1)

        lfoot_pos = joints_pos[:, :, 7, :]
        rfoot_pos = joints_pos[:, :, 8, :]
        lfoot_vel = torch.zeros_like(lfoot_pos)
        rfoot_vel = torch.zeros_like(rfoot_pos)
        if previous_foot_pos is not None:
            previous_foot_pos = previous_foot_pos.to(
                device=device, dtype=joints_pos.dtype
            ).reshape(batch_size, 2, 3)
            lfoot_vel[:, 0] = previous_foot_pos[:, 0] - lfoot_pos[:, 0]
            rfoot_vel[:, 0] = previous_foot_pos[:, 1] - rfoot_pos[:, 0]
        if seq_len > 1:
            lfoot_vel[:, 1:] = lfoot_pos[:, :-1] - lfoot_pos[:, 1:]
            rfoot_vel[:, 1:] = rfoot_pos[:, :-1] - rfoot_pos[:, 1:]

        contact_idx = contact_logits.argmax(dim=-1)
        left_mask = (contact_idx == 0).unsqueeze(-1)
        tran_b1_vel = torch.where(left_mask, lfoot_vel, rfoot_vel) * self.fps
        gravity = self.gravity_velocity.to(device=device, dtype=root_vel_local.dtype).view(1, 1, 3)
        tran_b1_vel = tran_b1_vel + gravity

        contact_sigmoid = torch.sigmoid(contact_logits)
        contact_max = contact_sigmoid.max(dim=-1).values
        weight = self._prob_to_weight(contact_max).unsqueeze(-1)

        return (1.0 - weight) * tran_b2_vel + weight * tran_b1_vel

    def forward(self, data_dict: dict):
        """
        前向传播
        
        Args:
            data_dict: 包含以下键的字典:
                - human_imu: [B, T, num_imu, imu_dim] 人体IMU数据
                - v_init: [B, num_vel, 3] 初始速度
                - p_init: [B, num_pose, 6] 初始姿态
                - trans_init: [B, 3] 初始根节点位置 (仅非noTrans模式)
                - trans_gt: [B, T, 3] GT根节点位置 (仅noTrans模式)
        
        Returns:
            dict: 包含预测的姿态、速度和手部位置
        """
        human_imu = data_dict['human_imu']
        v_init = self._v_init_to_name_table(data_dict['v_init'])
        p_init = data_dict['p_init']
        trans_init = data_dict.get('trans_init')
        trans_gt = data_dict.get('trans_gt')
        previous_foot_pos = data_dict.get('prev_foot_pos')
        if human_imu.dim() != 4:
            raise ValueError(f"human_imu must be [B, T, num_imu, imu_dim], got {human_imu.shape}")
        batch_size, seq_len, _, _ = human_imu.shape
        device = human_imu.device

        if self.body_model is not None and (self.body_model_device != device):
            self.body_models = self.body_models.to(device)
            self.body_model = self.body_models[self.default_body_model_type]
            self.body_model_device = device

        human_flat = human_imu.reshape(batch_size, seq_len, -1)
        s_glb = self.glb(human_flat)

        v_components = []
        p_components = []
        v_lower = None

        for poser_idx, poser in enumerate(self.posers):
            indices = self.indices[poser_idx]
            sensor_idx = self._joint_index(indices["sensor_indices"], device)
            sensor_feat = human_imu[:, :, sensor_idx, :].reshape(batch_size, seq_len, -1)
            poser_input = torch.cat((sensor_feat, s_glb), dim=-1)
            v_init_sub = v_init[:, self._joint_index(indices["v_indices"], device), :].reshape(batch_size, -1)
            p_init_sub = p_init[:, self._joint_index(indices["p_indices"], device), :].reshape(batch_size, -1)

            v_i, p_i = poser(poser_input, v_init_sub, p_init_sub)
            v_components.append(v_i)
            p_components.append(p_i)

            if poser_idx == 0:
                v_lower = v_i

        v_pred = torch.cat(v_components, dim=-1)
        p_pred = torch.cat(p_components, dim=-1)
        if self.smoothing_half_width > 0:
            p_pred = self._smooth_rotation_6d(
                p_pred.reshape(batch_size, seq_len, -1, 6)
            ).reshape(p_pred.shape)
        # Only the orientations that drive FK and the root frame are smoothed;
        # the posers above already consumed the raw readings.
        orientation_6d = self.fk_orientation_6d(human_imu)
        orientation_mat = rotation_6d_to_matrix(orientation_6d.reshape(-1, 6)).reshape(
            batch_size, seq_len, self.num_human_imus, 3, 3
        )
        root_R = orientation_mat[:, :, 0]

        joints_pos = None
        full_glb_rotmats = None
        full_glb_rot6d = None
        if self.body_model is not None:
            joints_pos = self._compute_fk_joints_batched(
                p_pred, orientation_mat.clone(), data_dict.get('body_model_type')
            )
            try:
                with torch.cuda.amp.autocast(enabled=False):
                    BT = batch_size * seq_len
                    glb_pose_flat = p_pred.float().reshape(
                        BT, len(_REDUCED_POSE_NAMES), 6
                    )
                    orientation_flat = orientation_mat.float()[:, :, : len(_SENSOR_ROT_INDICES)].reshape(
                        BT, len(_SENSOR_ROT_INDICES), 3, 3
                    )
                    full_glb_rotmats_flat = self._reduced_glb_6d_to_full_glb_mat(
                        glb_pose_flat, orientation_flat
                    )
                    full_glb_rotmats = full_glb_rotmats_flat.reshape(
                        batch_size, seq_len, 24, 3, 3
                    )
                    full_glb_rot6d = matrix_to_rotation_6d(
                        full_glb_rotmats_flat.reshape(-1, 3, 3)
                    ).reshape(batch_size, seq_len, 24, 6)
            except Exception as exc:
                print(f"Failed to compute full pose rotations: {exc}")
                full_glb_rotmats = None
                full_glb_rot6d = None

        results = {
            "v_pred": v_pred,
            "p_pred": p_pred,
        }
        if joints_pos is not None:
            results["pred_foot_pos"] = joints_pos[:, :, self._joint_index(self._foot_joint_indices, device), :]

        if self.no_trans:
            # noTrans模式：使用GT位移
            if trans_gt is None:
                trans_gt = torch.zeros(batch_size, seq_len, 3, device=device, dtype=human_imu.dtype)
            else:
                trans_gt = trans_gt.to(device=device, dtype=human_imu.dtype)
                if trans_gt.dim() == 2:
                    trans_gt = trans_gt.unsqueeze(1).expand(batch_size, seq_len, 3)

            if joints_pos is not None:
                joints_global = joints_pos + trans_gt.unsqueeze(2)
                pred_hand_glb_pos = select_wrist_positions(joints_global)
                pred_palm_glb_pos = select_hand_anchor_positions(joints_global)
            else:
                pred_hand_glb_pos = torch.zeros(batch_size, seq_len, 2, 3, device=device, dtype=human_imu.dtype)
                pred_palm_glb_pos = torch.zeros_like(pred_hand_glb_pos)

            root_vel_pred = self._compute_root_velocity_from_trans(trans_gt)
            if root_vel_pred is None:
                root_vel_pred = torch.zeros(batch_size, seq_len, 3, device=device, dtype=human_imu.dtype)

            results.update({
                "pred_hand_glb_pos": pred_hand_glb_pos,
                "pred_palm_glb_pos": pred_palm_glb_pos,
                "root_vel_pred": root_vel_pred,
                "root_trans_pred": trans_gt,
            })
        else:
            # 普通模式：预测根节点位移
            if joints_pos is not None:
                torso_vel = self._compute_torso_velocity_batched(joints_pos)
            else:
                torso_vel = torch.zeros(batch_size, seq_len, 18, device=device, dtype=human_imu.dtype)

            feet_vel = v_lower[:, :, 3:9]
            feet_imu = human_imu[:, :, self._joint_index((1, 2), device), :].reshape(batch_size, seq_len, -1)
            torso_imu = human_imu[:, :, self._joint_index((0, 3), device), :].reshape(batch_size, seq_len, -1)

            contact_pred = self.tran_b1(torch.cat((feet_vel, feet_imu, s_glb), dim=-1))
            root_vel_local_pred = self.tran_b2(torch.cat((torso_vel, torso_imu, s_glb), dim=-1))

            if joints_pos is not None:
                root_vel_unadjusted_pred = self._fuse_velocities_batched(
                    root_vel_local_pred,
                    contact_pred,
                    joints_pos,
                    root_R,
                    previous_foot_pos=previous_foot_pos,
                )
            else:
                root_vel_unadjusted_pred = (
                    torch.matmul(root_R, root_vel_local_pred.unsqueeze(-1)).squeeze(-1)
                )
            root_vel_unadjusted_pred = self._temporal_smooth(root_vel_unadjusted_pred)

            if trans_init is None:
                trans_init = torch.zeros(batch_size, 3, device=device, dtype=human_imu.dtype)
            else:
                trans_init = trans_init.to(device=device, dtype=human_imu.dtype)
            root_trans_unadjusted_pred = (
                self._integrate_root_velocity(root_vel_unadjusted_pred)
                + trans_init.unsqueeze(1)
            )
            root_trans_pred, ground_correction_pred = self._apply_ground_correction(
                root_trans_unadjusted_pred,
                joints_pos,
                preserve_first_frame=True,
            )
            root_vel_pred = self._root_velocity_from_translation(
                root_trans_pred,
                first_velocity=root_vel_unadjusted_pred,
            )

            if joints_pos is not None:
                joints_global = joints_pos + root_trans_pred.unsqueeze(2)
                pred_hand_glb_pos = select_wrist_positions(joints_global)
                pred_palm_glb_pos = select_hand_anchor_positions(joints_global)
            else:
                pred_hand_glb_pos = torch.zeros(batch_size, seq_len, 2, 3, device=device, dtype=human_imu.dtype)
                pred_palm_glb_pos = torch.zeros_like(pred_hand_glb_pos)

            results.update({
                "contact_pred": contact_pred,
                "root_vel_local_pred": root_vel_local_pred,
                "root_vel_unadjusted_pred": root_vel_unadjusted_pred,
                "root_vel_pred": root_vel_pred,
                "root_trans_unadjusted_pred": root_trans_unadjusted_pred,
                "root_trans_pred": root_trans_pred,
                "ground_correction_pred": ground_correction_pred,
                "pred_hand_glb_pos": pred_hand_glb_pos,
                "pred_palm_glb_pos": pred_palm_glb_pos,
            })

        if joints_pos is not None:
            results["pred_joints_local"] = joints_pos
            if "root_trans_pred" in results:
                results["pred_joints_global"] = joints_pos + results["root_trans_pred"].unsqueeze(2)
        else:
            results["pred_joints_local"] = torch.zeros(batch_size, seq_len, 24, 3, device=device, dtype=human_imu.dtype)
            if "root_trans_pred" in results:
                results["pred_joints_global"] = torch.zeros(batch_size, seq_len, 24, 3, device=device, dtype=human_imu.dtype)

        if full_glb_rotmats is not None:
            results["pred_full_pose_rotmat"] = full_glb_rotmats
            results["pred_full_pose_6d"] = full_glb_rot6d
        else:
            results["pred_full_pose_rotmat"] = torch.zeros(batch_size, seq_len, 24, 3, 3, device=device, dtype=human_imu.dtype)
            results["pred_full_pose_6d"] = torch.zeros(batch_size, seq_len, 24, 6, device=device, dtype=human_imu.dtype)

        return results

    def finalize_online_frame(self, frame: dict, history: dict):
        """Advance and ground-correct one published frame from prior history."""
        if self.no_trans or not history or "root_vel_unadjusted_pred" not in frame:
            return frame

        previous_trans = _history_tensor(history, "root_trans_pred", -1)
        if previous_trans is None:
            return frame

        updated = dict(frame)
        raw_velocity = frame["root_vel_unadjusted_pred"]
        joints_local = frame.get("pred_joints_local")
        root_trans_unadjusted = previous_trans.unsqueeze(1) + raw_velocity / self.fps
        root_trans, ground_correction = self._apply_ground_correction(
            root_trans_unadjusted,
            joints_local,
            preserve_first_frame=False,
        )
        root_velocity = (root_trans - previous_trans.unsqueeze(1)) * self.fps

        updated["root_vel_pred"] = root_velocity
        updated["root_trans_unadjusted_pred"] = root_trans_unadjusted
        updated["root_trans_pred"] = root_trans
        updated["ground_correction_pred"] = ground_correction
        if isinstance(joints_local, torch.Tensor):
            joints_global = joints_local + root_trans.unsqueeze(2)
            updated["pred_joints_global"] = joints_global
            updated["pred_hand_glb_pos"] = select_wrist_positions(joints_global)
            updated["pred_palm_glb_pos"] = select_hand_anchor_positions(joints_global)
        return updated

    def _inference_online_sequence(
        self,
        data_dict: dict,
        online_window: int,
        online_lookahead: int,
    ):
        batch_size, seq_len = infer_batch_seq(data_dict)
        window = int(online_window)
        lookahead = int(online_lookahead)
        publish_len = max(seq_len - lookahead, 0)
        if publish_len == 0:
            template = self.forward(data_dict)
            return slice_time_dict(template, 0, 0, batch_size, seq_len)

        # Preserve the original online warmup: publish the first base window
        # together, while appending lookahead frames only as future context.
        # With lookahead=0 this is exactly the legacy online algorithm.
        warmup_publish_len = min(window, publish_len)
        warmup_input_len = warmup_publish_len + lookahead
        warmup_data = slice_time_dict(
            data_dict, 0, warmup_input_len, batch_size, seq_len
        )
        warmup_raw = self.forward(warmup_data)
        history = slice_time_dict(
            warmup_raw,
            0,
            warmup_publish_len,
            batch_size,
            warmup_input_len,
        )
        history_acc = TimeDictAccumulator(history, publish_len)
        history = history_acc.current()

        for target in range(warmup_publish_len, publish_len):
            start = target - window + 1
            end = target + lookahead + 1
            window_data = slice_time_dict(data_dict, start, end, batch_size, seq_len)
            window_data = update_data_inits_from_history(
                window_data,
                history,
                index=start - 1,
                trans_index=start,
            )
            window_out = self.forward(window_data)
            target_local = target - start
            frame = slice_time_dict(
                window_out,
                target_local,
                target_local + 1,
                batch_size,
                end - start,
            )
            frame = self.finalize_online_frame(frame, history)
            history = history_acc.append(frame)

        return history_acc.current()

    def inference(
        self,
        data_dict: dict,
        inference_mode: str = "offline",
        online_window: int = None,
        online_lookahead: int = None,
        online_state: dict = None,
        return_online_state: bool = False,
        **_,
    ):
        mode = normalize_inference_mode(inference_mode)
        if mode == "offline":
            output = self.forward(data_dict)
            if return_online_state:
                return output, online_state or {}
            return output

        window = resolve_online_window(self.cfg, online_window)
        lookahead = resolve_online_lookahead(self.cfg, online_lookahead)
        previous_output_len = 0
        if isinstance(online_state, dict):
            previous_output_len = int(online_state.get("emitted_len", 0))
        run_data, _ = append_stream_data(
            online_state.get("data_dict") if isinstance(online_state, dict) else None,
            data_dict,
        )
        output = self._inference_online_sequence(run_data, window, lookahead)
        _, output_len = infer_batch_seq(output, key="p_pred")
        state = {"data_dict": run_data, "outputs": output, "emitted_len": output_len}
        if return_online_state:
            if previous_output_len > 0:
                batch_size, _ = infer_batch_seq(run_data)
                output = slice_time_dict(
                    output,
                    previous_output_len,
                    output_len,
                    batch_size,
                    output_len,
                )
            return output, state
        return output

    @staticmethod
    def empty_output(batch_size: int, seq_len: int, device: torch.device, no_trans: bool = False):
        """返回空输出"""
        results = {
            "v_pred": torch.zeros(batch_size, seq_len, len(_SENSOR_VEL_NAMES) * 3, device=device),
            "p_pred": torch.zeros(batch_size, seq_len, len(_REDUCED_POSE_NAMES) * 6, device=device),
            "pred_hand_glb_pos": torch.zeros(batch_size, seq_len, 2, 3, device=device),
            "pred_palm_glb_pos": torch.zeros(batch_size, seq_len, 2, 3, device=device),
            "root_vel_pred": torch.zeros(batch_size, seq_len, 3, device=device),
            "root_trans_pred": torch.zeros(batch_size, seq_len, 3, device=device),
            "pred_joints_local": torch.zeros(batch_size, seq_len, 24, 3, device=device),
            "pred_joints_global": torch.zeros(batch_size, seq_len, 24, 3, device=device),
            "pred_full_pose_rotmat": torch.zeros(batch_size, seq_len, 24, 3, 3, device=device),
            "pred_full_pose_6d": torch.zeros(batch_size, seq_len, 24, 6, device=device),
        }
        if not no_trans:
            results.update({
                "contact_pred": torch.zeros(batch_size, seq_len, 2, device=device),
                "root_vel_local_pred": torch.zeros(batch_size, seq_len, 3, device=device),
                "root_vel_unadjusted_pred": torch.zeros(batch_size, seq_len, 3, device=device),
                "root_vel_pred": torch.zeros(batch_size, seq_len, 3, device=device),
                "root_trans_unadjusted_pred": torch.zeros(batch_size, seq_len, 3, device=device),
                "root_trans_pred": torch.zeros(batch_size, seq_len, 3, device=device),
                "ground_correction_pred": torch.zeros(batch_size, seq_len, device=device),
            })
        return results
