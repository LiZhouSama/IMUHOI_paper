import glob
import os
import gc
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import random # Import random for shuffling sequence info in debug mode
from utils.rotation_conversions import matrix_to_axis_angle, matrix_to_rotation_6d, rotation_6d_to_matrix

from configs import (
    FRAME_RATE, _SENSOR_POS_INDICES, _SENSOR_ROT_INDICES, _VEL_SELECTION_INDICES,
    _REDUCED_INDICES, _IGNORED_INDICES, _SENSOR_NAMES, _SENSOR_VEL_NAMES, _REDUCED_POSE_NAMES
)
from process.imu_noise import apply_imu_noise, merge_noise_cfg, NOITOM_IMU_NOISE_CFG
from utils.human_pose import (
    select_hand_anchor_positions,
)
from utils.utils import (
    _central_diff,
    _make_noise_generator,
    _smooth_acceleration,
    _stable_sequence_seed,
    sequence_noise_key,
)

_VEL_SELECTION_INDEX_LIST = (
    _VEL_SELECTION_INDICES.tolist()
    if isinstance(_VEL_SELECTION_INDICES, torch.Tensor)
    else list(_VEL_SELECTION_INDICES)
)

# --- IMU 计算函数（公共） ---

def _build_human_imu_root(position_global: torch.Tensor,
                     rotation_global: torch.Tensor,
                     imu_joints_pos,
                     imu_joints_rot,
                     fps: float) -> torch.Tensor:
    """利用关节位置和姿态构建 DynaIP 风格的 IMU 特征。"""
    dt = 1.0 / fps
    pos = position_global[:, imu_joints_pos, :]
    rot = rotation_global[:, imu_joints_rot, :, :]
    vel = _central_diff(pos, dt)
    # 使用平滑加速度函数代替二次差分
    acc = _smooth_acceleration(pos, fps, smooth_n=4)
    root_imu_ori = rot[:, 0]
    imu_acc_norm = torch.cat((acc[:, :1], acc[:, 1:] - acc[:, :1]), dim=1).bmm(root_imu_ori)
    imu_ori_norm = torch.cat((rot[:, :1], rot[:, :1].transpose(2, 3).matmul(rot[:, 1:])), dim=1)
    imu_ori_norm_6d = matrix_to_rotation_6d(imu_ori_norm)
    imu = torch.cat((imu_acc_norm, imu_ori_norm_6d), dim=-1)
    return imu  # [T, 6, 9]

def _compute_joint_velocity_root(rotation_global: torch.Tensor,
                                 position_global: torch.Tensor,
                                 fps: float):
    """计算根坐标系下的关节速度和位置。"""
    pos = position_global.clone()
    root_pos = position_global[:, :1, :].clone()
    pos[:, :, 0] = pos[:, :, 0] - root_pos[:, :, 0]
    pos[:, :, 2] = pos[:, :, 2] - root_pos[:, :, 2]

    vel_world = _central_diff(pos, 1.0 / fps)
    root_vel = vel_world[:, :1]
    rel_vel = torch.cat((root_vel, vel_world[:, 1:] - root_vel), dim=1)

    root_R = rotation_global[:, 0]
    vel_root = rel_vel.bmm(root_R)
    return vel_root

def _build_object_imu(obj_rot: torch.Tensor, obj_pos: torch.Tensor, fps: float) -> torch.Tensor:
    """计算物体的 IMU 特征（姿态 + 加速度）。"""
    if obj_rot.shape[-1] != 6:
        ori_obj_6d = matrix_to_rotation_6d(obj_rot.reshape(-1, 3, 3))
    else:
        ori_obj_6d = obj_rot
    vel_obj = _central_diff(obj_pos, 1.0 / fps)
    # 使用平滑加速度函数代替二次差分
    acc_obj = _smooth_acceleration(obj_pos, fps, smooth_n=4)
    return torch.cat([acc_obj, ori_obj_6d], dim=-1)   # [T, 9]

# --- 结束 IMU 计算函数 ---

def find_contact_segments(contact_mask):
    """找到连续的接触段"""
    segments = []
    contact_indices = torch.where(contact_mask)[0]
    
    if len(contact_indices) == 0:
        return segments
    
    start = contact_indices[0].item()
    end = start
    
    for i in range(1, len(contact_indices)):
        if contact_indices[i] == contact_indices[i-1] + 1:
            end = contact_indices[i].item()
        else:
            segments.append((start, end))
            start = contact_indices[i].item()
            end = start
    
    segments.append((start, end))
    return segments

def suppress_bimanual_contact_by_bone_variation(
    lhand_contact: torch.Tensor,
    rhand_contact: torch.Tensor,
    lhand_bone_length: torch.Tensor,
    rhand_bone_length: torch.Tensor,
    eps: float = 1e-6,
):
    """Drop the less stable hand label inside simultaneous hand-contact segments."""
    lhand_contact = lhand_contact.clone().bool()
    rhand_contact = rhand_contact.clone().bool()
    both_contact = lhand_contact & rhand_contact
    if not bool(both_contact.any()):
        return lhand_contact, rhand_contact

    def _variation(values: torch.Tensor) -> float:
        finite_values = values[torch.isfinite(values)]
        if finite_values.numel() < 2:
            return 0.0
        return float(finite_values.max() - finite_values.min())

    for seg_start, seg_end in find_contact_segments(both_contact):
        seg_slice = slice(seg_start, seg_end + 1)
        l_var = _variation(lhand_bone_length[seg_slice])
        r_var = _variation(rhand_bone_length[seg_slice])
        if l_var > r_var + eps:
            lhand_contact[seg_slice] = False
        elif r_var > l_var + eps:
            rhand_contact[seg_slice] = False

    return lhand_contact, rhand_contact

def gaussian_label_from_indices(indices, length, sigma=2.0, device=None, dtype=None):
    """根据接触起止帧生成高斯平滑标签"""
    if device is None:
        device = torch.device("cpu")
    if dtype is None:
        dtype = torch.float32
    if isinstance(indices, torch.Tensor):
        idx_list = indices.tolist()
    else:
        idx_list = list(indices)
    if len(idx_list) == 0:
        return torch.zeros(length, device=device, dtype=dtype)
    t = torch.arange(length, device=device, dtype=dtype)
    labels = torch.zeros(length, device=device, dtype=dtype)
    for idx in idx_list:
        labels = torch.maximum(labels, torch.exp(-0.5 * ((t - float(idx)) / sigma) ** 2))
    return labels


# 接触段端点通道顺序: (lhand_start, lhand_end, rhand_start, rhand_end, obj_start, obj_end)
CONTACT_ENDPOINT_CHANNEL_NAMES = ("lhand", "rhand", "obj")


def build_contact_endpoint_labels(
    lhand_contact,
    rhand_contact,
    obj_contact,
    prev_contact=(False, False, False),
    next_contact=(False, False, False),
    sigma=2.0,
    device=None,
    dtype=None,
):
    """构建接触段端点标签，6通道: (l_start, l_end, r_start, r_end, obj_start, obj_end)。

    窗口切片会截断跨窗口的接触段：若某段起点落在窗口首帧且窗口前一帧仍在接触
    （prev_contact 为 True），说明真实起点在窗口外，此时不打 start 标签；
    段终点落在窗口末帧且窗口后一帧仍在接触（next_contact 为 True）时同理不打
    end 标签，避免网络把窗口边界学成端点。

    Args:
        lhand_contact / rhand_contact / obj_contact: [T] 接触标签
        prev_contact: 三通道在窗口前一帧（原始序列 start_idx-1）的接触状态
        next_contact: 三通道在窗口后一帧（原始序列 end_idx）的接触状态
    Returns:
        hard: [T, 6] 端点脉冲标签
        gauss: [T, 6] 高斯平滑标签
    """
    if device is None:
        device = torch.device("cpu")
    if dtype is None:
        dtype = torch.float32
    channels = (lhand_contact, rhand_contact, obj_contact)
    length = int(channels[0].shape[0])
    hard = torch.zeros(length, 6, device=device, dtype=dtype)
    gauss = torch.zeros(length, 6, device=device, dtype=dtype)
    for channel_index, contact in enumerate(channels):
        contact = contact.bool()
        if int(contact.shape[0]) != length:
            raise ValueError("contact label channels must share the same length")
        start_indices = []
        end_indices = []
        for seg_start, seg_end in find_contact_segments(contact):
            if not (seg_start == 0 and bool(prev_contact[channel_index])):
                start_indices.append(seg_start)
            if not (seg_end == length - 1 and bool(next_contact[channel_index])):
                end_indices.append(seg_end)
        start_channel = 2 * channel_index
        end_channel = start_channel + 1
        for index in start_indices:
            hard[index, start_channel] = 1.0
        for index in end_indices:
            hard[index, end_channel] = 1.0
        gauss[:, start_channel] = gaussian_label_from_indices(
            start_indices, length, sigma=sigma, device=device, dtype=dtype
        )
        gauss[:, end_channel] = gaussian_label_from_indices(
            end_indices, length, sigma=sigma, device=device, dtype=dtype
        )
    return hard, gauss

def compute_obj_direction_supervision(position_global, obj_trans, obj_rot, 
                                    lhand_contact, rhand_contact):
    """
    计算物体坐标系下的方向向量监督标签
    Returns:
        dict: 包含物体坐标系下的方向向量
    """
    device = position_global.device
    seq_len = obj_trans.shape[0]
    
    # 将6D旋转表示转换为旋转矩阵
    obj_rot_mat = rotation_6d_to_matrix(obj_rot)  # [seq, 3, 3]
    
    # 初始化结果
    result = {
        "lhand_obj_direction": torch.zeros(seq_len, 3, device=device),
        "rhand_obj_direction": torch.zeros(seq_len, 3, device=device),
    }
    
    # 使用虚拟掌根位置作为手-物几何锚点。
    hand_anchor_pos = select_hand_anchor_positions(position_global)
    hand_pos = {
        'left': hand_anchor_pos[:, 0, :],
        'right': hand_anchor_pos[:, 1, :],
    }
    
    contacts = {'left': lhand_contact, 'right': rhand_contact}
    
    for hand_name in ['left', 'right']:
        contact_mask = contacts[hand_name]
        
        if not contact_mask.any():
            continue
        
        # 找到接触段
        contact_segments = find_contact_segments(contact_mask)
        
        for seg_start, seg_end in contact_segments:
            # 获取接触段的索引
            seg_indices = torch.arange(seg_start, seg_end + 1, device=obj_trans.device)
            
            # 批量获取接触段的数据
            hand_pos_seg = hand_pos[hand_name][seg_indices]  # [seg_len, 3]
            obj_trans_seg = obj_trans[seg_indices]  # [seg_len, 3]
            obj_rot_mat_seg = obj_rot_mat[seg_indices]  # [seg_len, 3, 3]

            # 1. 计算世界坐标系下掌根指向物体的向量
            v_HO_world = obj_trans_seg - hand_pos_seg  # [seg_len, 3]
            
            # 2. 归一化得到世界坐标系下的单位向量
            v_HO_world_unit = v_HO_world / (torch.norm(v_HO_world, dim=1, keepdim=True) + 1e-8)  # [seg_len, 3]
            
            # 3. 转换到物体坐标系：^Ov_{HO} = ^WR_O^T * ^Wv_{HO}
            obj_rot_mat_inv_seg = obj_rot_mat_seg.transpose(-1, -2)  # [seg_len, 3, 3]
            v_HO_obj = torch.bmm(obj_rot_mat_inv_seg, v_HO_world_unit.unsqueeze(-1)).squeeze(-1)  # [seg_len, 3]
            
            # 4. 存储结果
            if hand_name == 'left':
                result["lhand_obj_direction"][seg_indices] = v_HO_obj
            else:
                result["rhand_obj_direction"][seg_indices] = v_HO_obj
    
    return result

def _compact_tensor_storage(value, memo=None):
    """Copy oversized tensor views without dropping fields or changing values."""
    memo = {} if memo is None else memo
    if isinstance(value, torch.Tensor):
        identity = id(value)
        if identity not in memo:
            oversized = value.layout == torch.strided and value.storage().size() > value.numel()
            memo[identity] = value.clone() if oversized else value
        return memo[identity]
    if isinstance(value, dict):
        return {key: _compact_tensor_storage(child, memo) for key, child in value.items()}
    if isinstance(value, list):
        return [_compact_tensor_storage(child, memo) for child in value]
    if isinstance(value, tuple):
        return tuple(_compact_tensor_storage(child, memo) for child in value)
    return value


class CanonicalSkeletonMismatchError(ValueError):
    """Raised when a neutral canonical run is pointed at legacy shaped data."""

class IMUDataset(Dataset):
    def __init__(
        self,
        data_dir,
        window_size=60,
        debug=False,
        min_obj_contact_frames=0,
        full_sequence=False,
        imu_noise_cfg=None,
        simulate_imu_noise=False,
        simulate_imu_noise_seed=42,
        sequence_paths=None,
        obj_points_sample_count=256,
        resolve_bimanual_contact_conflicts=False,
        random_window=True,
        require_canonical_skeleton=False,
        test_window_tile_frames=None,
    ):
        """
        IMU数据集 - 每个epoch为每个序列随机采样一个窗口
        Args:
            data_dir: 数据目录，可以是字符串（单个目录）或列表（多个目录）
            window_size: 窗口大小
            debug: 是否在调试模式
            min_obj_contact_frames: 序列中至少需要的物体接触帧数，少于此值的序列将被过滤掉
            full_sequence: 是否使用整段模式
            imu_noise_cfg: 可选，IMU 噪声配置（None 使用 Noitom 风格默认值）
            simulate_imu_noise: 是否对合成 IMU 施加真实感噪声模型
            simulate_imu_noise_seed: 基础种子；结合序列路径生成序列级固定噪声
            resolve_bimanual_contact_conflicts: 是否后处理双手同时接触段，清掉骨长变化更大的手部接触标签
            random_window: 窗口模式下是否随机选起点；验证集可关闭以获得可重复曲线
            require_canonical_skeleton: 是否拒绝非 neutral/zero-betas canonical 数据
        """
        # 支持单个目录或多个目录
        if isinstance(data_dir, str):
            self.data_dirs = [data_dir]
        elif isinstance(data_dir, list):
            self.data_dirs = data_dir
        else:
            raise ValueError("data_dir must be a string or a list of strings")
        
        self.window_size = window_size
        self.debug = debug
        self.min_obj_contact_frames = min_obj_contact_frames
        self.full_sequence = full_sequence
        self.simulate_imu_noise = simulate_imu_noise
        self.simulate_imu_noise_seed = simulate_imu_noise_seed
        self._noise_key_reported = False
        self.imu_noise_cfg = merge_noise_cfg(imu_noise_cfg)
        self.obj_points_sample_count = int(max(1, obj_points_sample_count))
        self.resolve_bimanual_contact_conflicts = bool(resolve_bimanual_contact_conflicts)
        self.random_window = bool(random_window)
        self._window_tiles = None
        if test_window_tile_frames is not None:
            if self.full_sequence or int(test_window_tile_frames) < 1 or self.window_size < 1:
                raise ValueError("Validation tiling requires windowed data and positive tile/window sizes")
        self.require_canonical_skeleton = bool(require_canonical_skeleton)

        # 查找所有目录中的序列文件，或使用显式传入的序列文件列表
        self.sequence_files = []
        if sequence_paths is not None:
            if isinstance(sequence_paths, str):
                sequence_paths = [sequence_paths]
            for seq_path in sequence_paths:
                seq_path_abs = os.path.abspath(os.path.normpath(seq_path))
                if os.path.isfile(seq_path_abs) and seq_path_abs.lower().endswith(".pt"):
                    self.sequence_files.append(seq_path_abs)
                else:
                    print(f"警告: 无效的序列文件路径，已跳过: {seq_path}")
            print(f"使用显式序列列表，共 {len(self.sequence_files)} 个文件")
        else:
            for data_dir_path in self.data_dirs:
                if os.path.exists(data_dir_path):
                    dir_files = glob.glob(os.path.join(data_dir_path, "*.pt"))
                    self.sequence_files.extend(dir_files)
                    print(f"从目录 {data_dir_path} 找到 {len(dir_files)} 个序列文件")
                else:
                    print(f"警告: 目录 {data_dir_path} 不存在，跳过")
        
        print(f"总共找到 {len(self.sequence_files)} 个序列文件")

        # 初始化用于存储预加载数据和序列信息的容器
        self.loaded_data = {}
        self.sequence_info = [] # Store sequence metadata: {'file_path': ..., 'seq_name': ..., 'seq_len': ...}
        self.has_human_real_imu = False
        self.has_obj_real_imu = False

        # 执行加载、共享和序列信息收集
        self._load_share_and_collect_info()
        print(f"真实IMU使用情况：人体={'存在' if self.has_human_real_imu else '生成'}，物体={'存在' if self.has_obj_real_imu else '生成'}")
        print(f"预加载并收集信息完成，共找到{len(self.sequence_info)}个有效序列")
        if self.full_sequence:
            print(f"过滤条件：整段模式启用，序列长度 >= 1，手部接触帧数(左右手任一) >= {self.min_obj_contact_frames}")
        else:
            print(f"过滤条件：序列长度 >= {self.window_size + 1}，手部接触帧数(左右手任一) >= {self.min_obj_contact_frames}")

        # 调试模式下只使用一小部分序列
        if debug and len(self.sequence_info) > 100:
            # 只缩减 sequence_info 列表
            random.shuffle(self.sequence_info) # Shuffle before taking a subset
            self.sequence_info = self.sequence_info[:100]
            print(f"调试模式：使用{len(self.sequence_info)}个序列")
        elif len(self.sequence_info) == 0:
             print("警告：没有找到有效的序列，数据集为空。请检查数据和窗口参数。")

        if test_window_tile_frames is not None:
            # Index by the filtered sequence list, without repeating preloaded data.
            k = int(test_window_tile_frames)
            self._window_tiles = []
            for seq_idx, info in enumerate(self.sequence_info):
                usable = info["seq_len"] - 1  # frame zero has no previous initialization frame
                n_tiles = min(k, usable) // self.window_size
                span = k if usable >= k else n_tiles * self.window_size
                first = 1 + (usable - span) // 2
                self._window_tiles.extend(
                    (seq_idx, first + i * self.window_size) for i in range(n_tiles)
                )

    def _load_share_and_collect_info(self):
        """加载序列数据，按需共享 Tensor，并收集序列信息。"""
        print("开始预加载、共享内存处理和序列信息收集...")
        # Preloaded tensors are read-only and workers inherit them through
        # Linux fork.  Calling ``share_memory_`` for every storage consumes a
        # file descriptor per tensor (or requires a Docker-compatible shm
        # filesystem), so it is opt-in for environments that explicitly need
        # it rather than a correctness requirement.
        share_memory_enabled = os.environ.get("IMUHOI_ENABLE_SHARED_MEMORY", "0") == "1"
        compact_storage = os.environ.get("IMUHOI_COMPACT_PRELOAD", "0") == "1"
        strict_loading = os.environ.get("IMUHOI_STRICT_LOADING", "0") == "1"
        print(
            "共享内存策略: "
            + ("enabled (IMUHOI_ENABLE_SHARED_MEMORY=1)" if share_memory_enabled else "disabled（只读预加载，避免fd/shm耗尽）")
        )
        for file_path in tqdm(self.sequence_files, desc="预加载和收集信息"):
            try:
                # 加载序列数据
                seq_data = torch.load(file_path)
                if compact_storage:
                    seq_data = _compact_tensor_storage(seq_data)
                seq_name = os.path.basename(file_path).replace(".pt", "")

                if self.require_canonical_skeleton:
                    canonical_gender = str(
                        seq_data.get("canonical_body_model_gender", "")
                    ).strip().lower()
                    canonical_betas = str(seq_data.get("canonical_betas", "")).strip().lower()
                    canonical_version = int(seq_data.get("canonical_skeleton_version", 0) or 0)
                    stored_gender = str(seq_data.get("gender", "")).strip().lower()
                    if (
                        canonical_gender != "neutral"
                        or canonical_betas != "zero"
                        or canonical_version < 1
                        or stored_gender != "neutral"
                    ):
                        raise CanonicalSkeletonMismatchError(
                            "Dataset was not generated with the neutral, zero-betas canonical "
                            f"skeleton contract: {file_path}. Re-run preprocessing; got "
                            f"gender={stored_gender!r}, canonical_gender={canonical_gender!r}, "
                            f"canonical_betas={canonical_betas!r}, version={canonical_version}."
                        )
                # 判定是否有物体：显式 has_object 优先，其次根据 obj_trans 是否存在
                has_object_flag = seq_data.get("has_object", None)
                if has_object_flag is None:
                    has_object_flag = ("obj_trans" in seq_data and seq_data["obj_trans"] is not None)
                has_object_flag = bool(has_object_flag)

                # 检查基本数据是否存在
                if seq_data is None:
                    print(f"警告：跳过文件 {file_path}，序列数据为空。")
                    continue

                motion = seq_data.get("position_global_full_gt_world")
                if motion is None:
                    motion = seq_data.get("pose")
                if motion is None:
                    motion = seq_data.get("rotation_local_full_gt_list")
                if motion is None:
                    print(f"警告：跳过文件 {file_path}，缺少 pose 或 position_global 数据。")
                    continue
                seq_len = motion.shape[0]

                # 检查序列长度是否足够
                if self.full_sequence:
                    # 整段模式：仅需至少1帧即可
                    if seq_len < 1:
                        continue
                else:
                    # 窗口模式：需要能采样到一个窗口（从索引1开始）
                    if seq_len < self.window_size + 1:
                        # print(f"调试：跳过文件 {file_path}，序列长度 {seq_len} 不足以创建大小为 {self.window_size} 的窗口。")
                        continue

                # 检查手部接触帧数是否足够（仅对含物体序列生效，左右手任一达到阈值即通过）
                if has_object_flag:
                    def _contact_count(contact):
                        if contact is None:
                            return 0
                        if isinstance(contact, torch.Tensor):
                            return contact.sum().item()
                        return np.sum(contact)

                    l_contact_cnt = _contact_count(seq_data.get("lhand_contact"))
                    r_contact_cnt = _contact_count(seq_data.get("rhand_contact"))

                    if l_contact_cnt < self.min_obj_contact_frames and r_contact_cnt < self.min_obj_contact_frames:
                        # print(f"跳过文件 {file_path}，左右手接触帧数分别为 {l_contact_cnt}, {r_contact_cnt}，均少于最小要求 {self.min_obj_contact_frames}")
                        continue

                    self._apply_sequence_noise(seq_data, file_path)

                # 将所有Tensor移动到共享内存（可选优化，默认关闭）
                if share_memory_enabled:
                    for key, value in seq_data.items():
                        if isinstance(value, torch.Tensor):
                            value.share_memory_()

                # 记录真实 IMU 是否存在（一次全局统计，不重复打印）
                if seq_data.get("human_imu_real") is not None:
                    self.has_human_real_imu = True
                if seq_data.get("obj_imu_real") is not None:
                    self.has_obj_real_imu = True

                # 存储预加载的数据 (使用 file_path 作为 key)
                self.loaded_data[file_path] = seq_data

                # -- 收集序列信息 --
                self.sequence_info.append({
                    "file_path": file_path,
                    "seq_name": seq_name,
                    "seq_len": seq_len,
                    "has_object": has_object_flag,
                    "body_model_type": str(seq_data.get("body_model_type") or ""),
                    "canonical_body_model_gender": str(seq_data.get("canonical_body_model_gender") or ""),
                    "canonical_betas": str(seq_data.get("canonical_betas") or ""),
                    "canonical_skeleton_version": int(seq_data.get("canonical_skeleton_version", 0) or 0),
                })

            except CanonicalSkeletonMismatchError:
                raise
            except Exception as e:
                if strict_loading:
                    raise RuntimeError(f"Dataset loading aborted at {file_path}") from e
                print(f"处理文件 {file_path} 时出错: {e}")
                import traceback
                traceback.print_exc() # 打印更详细的错误追踪

    def _apply_sequence_noise(self, seq_data, file_path):
        """Apply one deterministic noise realization to each full-sequence IMU."""
        if not self.simulate_imu_noise:
            return

        noise_key = sequence_noise_key(file_path)
        # getattr: subclasses / objects built without __init__ may lack the flag.
        if not getattr(self, "_noise_key_reported", False):
            self._noise_key_reported = True
            real_path = os.path.realpath(os.path.abspath(file_path))
            if noise_key != real_path:
                print(f"IMU noise keys re-rooted to the reference checkout: {real_path} -> {noise_key}")
        base_seed = _stable_sequence_seed(self.simulate_imu_noise_seed, noise_key)
        seq_noise_cfg_raw = seq_data.get("imu_noise_params", None)
        seq_noise_cfg = (
            merge_noise_cfg(seq_noise_cfg_raw)
            if seq_noise_cfg_raw is not None
            else self.imu_noise_cfg
        )

        noise_applied = False
        for offset, key in enumerate(("human_imu", "obj_imu")):
            real_key = "human_imu_real" if key == "human_imu" else "obj_imu_real"
            real_imu = seq_data.get(real_key)
            if real_imu is not None:
                if not isinstance(real_imu, torch.Tensor):
                    real_imu = torch.from_numpy(np.asarray(real_imu))
                if key == "obj_imu" and real_imu.dim() == 3 and real_imu.shape[1] == 1:
                    real_imu = real_imu.squeeze(1)
                seq_data[key] = real_imu.float()
                continue

            imu = seq_data.get(key)
            if imu is None:
                continue
            if not isinstance(imu, torch.Tensor):
                imu = torch.from_numpy(np.asarray(imu))
            imu = imu.float()
            if key == "obj_imu" and imu.dim() == 3 and imu.shape[1] == 1:
                imu = imu.squeeze(1)
            if imu.shape[-1] != 9:
                raise ValueError(f"{key} must have final dimension 9, got {tuple(imu.shape)}")

            generator_seed = (
                None
                if base_seed is None
                else (int(base_seed) + offset) % (2 ** 63 - 1)
            )
            generator = _make_noise_generator(generator_seed, imu.device)
            noisy_acc, noisy_rot, _ = apply_imu_noise(
                imu[..., :3],
                imu[..., 3:9],
                FRAME_RATE,
                seq_noise_cfg,
                generator=generator,
            )
            seq_data[key] = torch.cat((noisy_acc, noisy_rot), dim=-1).float()
            noise_applied = True

        seq_data["sequence_noise_applied"] = noise_applied

    def cleanup(self):
        """清理共享内存和缓存数据"""
        print(f"清理IMUDataset，释放{len(self.loaded_data)}个序列的共享内存...")
        self.loaded_data.clear()
        self.sequence_info.clear()
        if self._window_tiles is not None:
            self._window_tiles.clear()
        
        # 强制垃圾回收
        gc.collect()
        
        print("IMUDataset清理完成")

    def __del__(self):
        """析构函数，确保在对象被删除时清理共享内存"""
        if getattr(sys, "meta_path", None) is None:
            return
        try:
            if hasattr(self, 'loaded_data') and self.loaded_data:
                self.cleanup()
        except Exception:
            pass

    def __len__(self):
        return len(self.sequence_info) if self._window_tiles is None else len(self._window_tiles)

    def __getitem__(self, idx):
        # 1. 获取序列信息
        try:
            seq_idx, tile_start = (idx, None) if self._window_tiles is None else self._window_tiles[idx]
            seq_info = self.sequence_info[seq_idx]
            file_path = seq_info["file_path"]
            seq_name = seq_info["seq_name"]
            seq_len = seq_info["seq_len"]
            seq_has_object = seq_info.get("has_object", None)
        except IndexError:
             print(f"错误：索引 {idx} 超出 sequence_info 范围 (大小: {len(self.sequence_info)})")
             raise IndexError(f"索引 {idx} 超出范围")

        # 2. 选择切片范围
        if self.full_sequence:
            # 整段模式：不裁剪，直接使用全长度
            start_idx = 0
            end_idx = seq_len
        else:
            # 随机生成 start_idx（窗口模式）
            # 有效 start_idx 范围：[1, seq_len - window_size] (包含两端)
            max_start_idx = seq_len - self.window_size
            if tile_start is not None:
                start_idx = tile_start
            elif self.random_window:
                start_idx = torch.randint(1, max_start_idx + 1, (1,)).item()
            else:
                start_idx = 1 + (max_start_idx - 1) // 2
            # start_idx = 1
            end_idx = start_idx + self.window_size # 切片时使用 end_idx

        # 3. 从预加载数据中获取序列数据
        try:
             seq_data = self.loaded_data[file_path]
        except KeyError:
             print(f"错误：无法在预加载数据中找到文件路径 {file_path} 对应的键。序列索引: {idx}")
             raise KeyError(f"无法找到文件 {file_path}")

        # 4. 切片和处理数据
        try:
            # --- 从预加载的 seq_data 中取出窗口数据 ---
            # 注意：无需再次 torch.load(file_path)

            trans = seq_data["trans"][start_idx:end_idx, :]   # [seq, 3]
            if trans.dtype == np.float32:
                trans = torch.from_numpy(trans).float()
            
            # 获取实际的序列长度（考虑full_sequence模式）
            actual_seq_len = int(end_idx - start_idx)

            position_global_full = seq_data["position_global_full_gt_world"][start_idx:end_idx]  # [seq, J, 3]
            rotation_global_full = seq_data["rotation_global"][start_idx:end_idx]  # [seq, J, 3, 3]
            if position_global_full.shape[-2] < 24 or rotation_global_full.shape[-3] < 24:
                raise ValueError(
                    "processed sequence must contain SMPL-24 position_global and rotation_global; "
                    "re-run the updated preprocessors"
                )
            position_global_full = position_global_full[..., :24, :]
            rotation_global_full = rotation_global_full[..., :24, :, :]
            device = position_global_full.device
            dtype = position_global_full.dtype
            
            stored_pose = seq_data.get("pose")
            if stored_pose is not None:
                if not isinstance(stored_pose, torch.Tensor):
                    stored_pose = torch.from_numpy(np.asarray(stored_pose))
                pose = stored_pose[start_idx:end_idx].to(device=device, dtype=dtype)
                pose = pose.reshape(actual_seq_len, -1)
            else:
                rotation_local = seq_data.get("rotation_local_full_gt_list")
                if rotation_local is None:
                    raise ValueError("sequence is missing both pose and rotation_local_full_gt_list")
                if not isinstance(rotation_local, torch.Tensor):
                    rotation_local = torch.from_numpy(np.asarray(rotation_local))
                pose = matrix_to_axis_angle(
                    rotation_6d_to_matrix(
                        rotation_local.reshape(seq_len, -1, 6)[start_idx:end_idx]
                    )
                ).reshape(actual_seq_len, -1)

            def _slice_sequence_tensor(key):
                value = seq_data.get(key)
                if value is None:
                    return None
                if not isinstance(value, torch.Tensor):
                    value = torch.from_numpy(np.asarray(value))
                return value[start_idx:end_idx].to(device=device, dtype=dtype)

            ori_root_reduced = _slice_sequence_tensor("ori_root_reduced")
            if ori_root_reduced is None:
                ori_glb_reduced = rotation_global_full[:, _REDUCED_INDICES]
                ori_root_reduced = rotation_global_full[:, :1].transpose(-1, -2).matmul(
                    ori_glb_reduced
                )

            def _slice_real_imu(data):
                if data is None:
                    return None
                if isinstance(data, torch.Tensor):
                    tensor = data[start_idx:end_idx]
                else:
                    tensor = torch.from_numpy(np.asarray(data))[start_idx:end_idx]
                if tensor.shape[0] < actual_seq_len:
                    return None
                return tensor.to(device=device, dtype=dtype)

            human_imu_real = _slice_real_imu(seq_data.get("human_imu_real"))
            obj_imu_real = _slice_real_imu(seq_data.get("obj_imu_real"))
            if human_imu_real is not None and human_imu_real.shape[0] > actual_seq_len:
                human_imu_real = human_imu_real[:actual_seq_len]
            if obj_imu_real is not None and obj_imu_real.shape[0] > actual_seq_len:
                obj_imu_real = obj_imu_real[:actual_seq_len]

            imu_noise_applied = bool(seq_data.get("sequence_noise_applied", False))

            # --- DynaIP 风格的人体 IMU 与速度处理 ---
            human_imu = _slice_sequence_tensor("human_imu")
            if human_imu is None:
                human_imu = (
                    human_imu_real
                    if human_imu_real is not None
                    else _build_human_imu_root(
                        position_global_full,
                        rotation_global_full,
                        _SENSOR_POS_INDICES,
                        _SENSOR_ROT_INDICES,
                        FRAME_RATE,
                    )
                )
            root_vel = _slice_sequence_tensor("root_vel")
            obj_vel = _slice_sequence_tensor("obj_vel")
            sensor_vel_root = _slice_sequence_tensor("sensor_vel_root")
            sensor_vel_glb = _slice_sequence_tensor("sensor_vel_glb")
            if any(value is None for value in (root_vel, sensor_vel_root, sensor_vel_glb)):
                joint_vel_root = _compute_joint_velocity_root(
                    rotation_global_full, position_global_full, FRAME_RATE
                )
                if root_vel is None:
                    root_vel = _central_diff(
                        position_global_full[:, 0, :], 1.0 / FRAME_RATE
                    )
                if sensor_vel_root is None:
                    sensor_vel_root = joint_vel_root[:, _VEL_SELECTION_INDEX_LIST, :]
                if sensor_vel_glb is None:
                    sensor_vel_glb = _central_diff(
                        position_global_full[:, _SENSOR_POS_INDICES, :], 1.0 / FRAME_RATE
                    )
            if root_vel is None or sensor_vel_root is None or sensor_vel_glb is None:
                raise RuntimeError("failed to build required velocity features")

            # --- 物体数据准备 ---
            # 优先使用显式标记，其次根据obj字段推断
            has_object = seq_has_object
            if has_object is None:
                has_object = ("obj_trans" in seq_data and seq_data["obj_trans"] is not None)
            has_object = bool(has_object)
            obj_name = ""
            imu_dim = human_imu.shape[-1]
            obj_trans = torch.zeros(actual_seq_len, 3, device=device, dtype=dtype)
            obj_rot = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(actual_seq_len, 1, 1)
            obj_rot_6d = _slice_sequence_tensor("obj_rot_6d")
            if obj_rot_6d is None:
                obj_rot_6d = matrix_to_rotation_6d(obj_rot.reshape(-1, 3, 3)).reshape(actual_seq_len, 6)
            obj_scale = torch.ones(actual_seq_len, device=device, dtype=dtype)
            obj_imu = _slice_sequence_tensor("obj_imu")
            obj_vel = _slice_sequence_tensor("obj_vel")
            obj_points_canonical = torch.zeros(self.obj_points_sample_count, 3, device=device, dtype=dtype)

            if has_object:
                obj_name = seq_data.get("obj_name", "unknown_object")
                obj_trans = seq_data["obj_trans"][start_idx:end_idx].squeeze(-1).to(device=device, dtype=dtype)
                obj_rot = seq_data["obj_rot"][start_idx:end_idx].to(device=device, dtype=dtype)
                if _slice_sequence_tensor("obj_rot_6d") is None:
                    obj_rot_6d = matrix_to_rotation_6d(obj_rot.reshape(-1, 3, 3)).reshape(actual_seq_len, 6)
                obj_scale = seq_data["obj_scale"][start_idx:end_idx].to(device=device, dtype=dtype)
                if obj_imu is None:
                    if obj_imu_real is not None:
                        obj_imu = obj_imu_real
                    else:
                        obj_imu = _build_object_imu(obj_rot_6d, obj_trans, FRAME_RATE)
                if obj_vel is None:
                    obj_vel = _central_diff(obj_trans, 1.0 / FRAME_RATE)
            else:
                if obj_imu is None:
                    obj_imu = torch.zeros(actual_seq_len, imu_dim, device=device, dtype=dtype)
                if obj_vel is None:
                    obj_vel = torch.zeros(actual_seq_len, 3, device=device, dtype=dtype)
                if _slice_sequence_tensor("obj_rot_6d") is None:
                    obj_rot_6d = matrix_to_rotation_6d(obj_rot.reshape(-1, 3, 3)).reshape(actual_seq_len, 6)

            if obj_imu is None:
                obj_imu = torch.zeros(actual_seq_len, imu_dim, device=device, dtype=dtype)
            if obj_vel is None:
                obj_vel = torch.zeros(actual_seq_len, 3, device=device, dtype=dtype)

            if has_object:
                obj_points_val = seq_data.get("obj_points_canonical")
                if isinstance(obj_points_val, torch.Tensor) and obj_points_val.dim() == 2 and obj_points_val.shape[-1] == 3:
                    points = obj_points_val.to(device=device, dtype=dtype)
                    n_pts = int(points.shape[0])
                    if n_pts > self.obj_points_sample_count:
                        idx = torch.linspace(
                            0,
                            max(n_pts - 1, 0),
                            steps=self.obj_points_sample_count,
                            device=device,
                            dtype=torch.float32,
                        ).long()
                        points = points[idx]
                    elif n_pts < self.obj_points_sample_count and n_pts > 0:
                        pad = points[-1:].expand(self.obj_points_sample_count - n_pts, -1)
                        points = torch.cat([points, pad], dim=0)
                    if points.shape[0] == self.obj_points_sample_count:
                        obj_points_canonical = points
            else:
                # 无物体时保持占位但不使用接触信息
                pass

            # --- 提前初始化所有接触窗口变量 ---
            def _slice_contact_window(key, default_dtype):
                value = seq_data.get(key)
                if value is None:
                    return torch.zeros(actual_seq_len, dtype=default_dtype)
                if isinstance(value, torch.Tensor):
                    return value[start_idx:end_idx].clone()
                return torch.from_numpy(np.asarray(value))[start_idx:end_idx].clone()

            lfoot_contact_window = _slice_contact_window("lfoot_contact", torch.float).float()
            rfoot_contact_window = _slice_contact_window("rfoot_contact", torch.float).float()
            lhand_contact_window = _slice_contact_window("lhand_contact", torch.bool).bool()
            rhand_contact_window = _slice_contact_window("rhand_contact", torch.bool).bool()
            obj_contact_window = _slice_contact_window("obj_contact", torch.bool).bool()
            if not has_object:
                lhand_contact_window = torch.zeros_like(lhand_contact_window)
                rhand_contact_window = torch.zeros_like(rhand_contact_window)
                obj_contact_window = torch.zeros_like(obj_contact_window)
            elif self.resolve_bimanual_contact_conflicts:
                hand_pos_for_contact = select_hand_anchor_positions(position_global_full)
                lhand_raw_lb = torch.norm(obj_trans - hand_pos_for_contact[:, 0, :], dim=-1)
                rhand_raw_lb = torch.norm(obj_trans - hand_pos_for_contact[:, 1, :], dim=-1)
                lhand_contact_window, rhand_contact_window = suppress_bimanual_contact_by_bone_variation(
                    lhand_contact_window,
                    rhand_contact_window,
                    lhand_raw_lb,
                    rhand_raw_lb,
                )

            # --- 掌骨交互监督 ---
            lhand_obj_direction = _slice_sequence_tensor("lhand_obj_direction")
            rhand_obj_direction = _slice_sequence_tensor("rhand_obj_direction")
            lhand_lb = _slice_sequence_tensor("lhand_lb")
            rhand_lb = _slice_sequence_tensor("rhand_lb")

            if any(
                value is None
                for value in (
                    lhand_obj_direction,
                    rhand_obj_direction,
                    lhand_lb,
                    rhand_lb,
                )
            ) and has_object:
                try:
                    virtual_joint_data = compute_obj_direction_supervision(
                        position_global_full, obj_trans, obj_rot_6d,
                        lhand_contact_window, rhand_contact_window
                    )

                    lhand_obj_direction = virtual_joint_data["lhand_obj_direction"]
                    rhand_obj_direction = virtual_joint_data["rhand_obj_direction"]

                    # 手-物距离（骨长），在无接触时置零
                    hand_pos_gt = select_hand_anchor_positions(position_global_full)
                    lhand_pos_gt = hand_pos_gt[:, 0, :]
                    rhand_pos_gt = hand_pos_gt[:, 1, :]
                    lhand_lb = torch.norm(obj_trans - lhand_pos_gt, dim=-1)
                    rhand_lb = torch.norm(obj_trans - rhand_pos_gt, dim=-1)
                    lhand_lb = lhand_lb * lhand_contact_window.float()
                    rhand_lb = rhand_lb * rhand_contact_window.float()

                except Exception as e:
                    print(f"计算虚拟关节数据时出错: {e}")
                    import traceback
                    traceback.print_exc()
                    lhand_obj_direction = torch.zeros(actual_seq_len, 3, device=device, dtype=dtype)
                    rhand_obj_direction = torch.zeros(actual_seq_len, 3, device=device, dtype=dtype)
                    lhand_lb = torch.zeros(actual_seq_len, device=device, dtype=dtype)
                    rhand_lb = torch.zeros(actual_seq_len, device=device, dtype=dtype)
            else:
                if lhand_obj_direction is None:
                    lhand_obj_direction = torch.zeros(
                        actual_seq_len, 3, device=device, dtype=dtype
                    )
                if rhand_obj_direction is None:
                    rhand_obj_direction = torch.zeros(
                        actual_seq_len, 3, device=device, dtype=dtype
                    )
                if lhand_lb is None:
                    lhand_lb = torch.zeros(actual_seq_len, device=device, dtype=dtype)
                if rhand_lb is None:
                    rhand_lb = torch.zeros(actual_seq_len, device=device, dtype=dtype)

            # --- 全序列端点标签；旧数据 fallback 仍处理窗口边界 ---
            contact_endpoint = _slice_sequence_tensor("contact_endpoint")
            contact_endpoint_gauss = _slice_sequence_tensor("contact_endpoint_gauss")
            if contact_endpoint is None or contact_endpoint_gauss is None:
                def _full_contact_state(key, index):
                    value = seq_data.get(key)
                    if value is None or index < 0:
                        return False
                    if not isinstance(value, torch.Tensor):
                        value = torch.from_numpy(np.asarray(value))
                    if index >= int(value.shape[0]):
                        return False
                    return bool(value[index])

                contact_keys = ("lhand_contact", "rhand_contact", "obj_contact")
                prev_contact = tuple(
                    _full_contact_state(key, start_idx - 1) for key in contact_keys
                ) if has_object else (False, False, False)
                next_contact = tuple(
                    _full_contact_state(key, end_idx) for key in contact_keys
                ) if has_object else (False, False, False)
                contact_endpoint, contact_endpoint_gauss = build_contact_endpoint_labels(
                    lhand_contact_window,
                    rhand_contact_window,
                    obj_contact_window,
                    prev_contact=prev_contact,
                    next_contact=next_contact,
                    sigma=2.0,
                    device=device,
                    dtype=dtype,
                )
            start_label = contact_endpoint[:, 4]
            end_label = contact_endpoint[:, 5]
            start_gauss = contact_endpoint_gauss[:, 4]
            end_gauss = contact_endpoint_gauss[:, 5]

            result = {
                "human_imu": human_imu.float(),  # [seq, num_imus, 9]
                "obj_imu": obj_imu.float(),  # [seq, 9]
                "imu_noise_applied": bool(imu_noise_applied),
                "seq_name": seq_name,
                "seq_path": file_path,
                "seq_file": os.path.basename(file_path),
                # Which body model produced this sample's GT joints, so the
                # model can run FK in the same skeleton.  Empty for .pt files
                # written before the field existed; the model falls back then.
                "body_model_type": str(seq_data.get("body_model_type") or ""),
                "canonical_body_model_gender": str(seq_data.get("canonical_body_model_gender") or ""),
                "canonical_betas": str(seq_data.get("canonical_betas") or ""),
                "canonical_skeleton_version": int(seq_data.get("canonical_skeleton_version", 0) or 0),
                "window_start": int(start_idx),
                "window_end": int(end_idx),

                "trans": trans.float(),
                "ori_root_reduced": ori_root_reduced.float(),
                "has_object": has_object,
                "obj_trans": obj_trans.float(),
                "obj_rot": obj_rot_6d.float(),  # 使用6D表示而不是矩阵
                "obj_scale": obj_scale.float(),
                "obj_name": obj_name,
                "obj_points_canonical": obj_points_canonical.float(),

                "root_vel": root_vel.float(),
                "obj_vel": obj_vel.float(),
                "sensor_vel_root": sensor_vel_root.float(),
                "sensor_vel_glb": sensor_vel_glb.float(),

                "lhand_contact": lhand_contact_window.bool(),
                "rhand_contact": rhand_contact_window.bool(),
                "obj_contact": obj_contact_window.bool(),
                "interaction_start": start_label.float(),
                "interaction_end": end_label.float(),
                "interaction_start_gauss": start_gauss.float(),
                "interaction_end_gauss": end_gauss.float(),
                "contact_endpoint": contact_endpoint.float(),
                "contact_endpoint_gauss": contact_endpoint_gauss.float(),
                "lfoot_contact": lfoot_contact_window.float(),
                "rfoot_contact": rfoot_contact_window.float(),
                "lhand_obj_direction": lhand_obj_direction.float(),
                "rhand_obj_direction": rhand_obj_direction.float(),
                "lhand_lb": lhand_lb.float(),
                "rhand_lb": rhand_lb.float(),

                "position_global": position_global_full.float(),
                "rotation_global": rotation_global_full.float(),
                "pose": pose.float(),
            }

            return result

        except Exception as e:
            print(f"处理预加载数据时出错，文件: {file_path}, 窗口索引: {idx}, Start: {start_idx}, End: {end_idx}: {e}")
            import traceback
            traceback.print_exc() # 打印详细错误
            # 抛出异常让DataLoader跳过该样本
            raise RuntimeError(f"处理样本{idx}时出错: {e}")
