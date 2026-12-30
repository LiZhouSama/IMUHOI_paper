# 校正后的采集数据（33 条，2026-12-25）

这里是 `demo/captures/` 里 33 条采集的副本。物体 IMU 和 6 个人体 IMU 的输入都校正过，两种方法都在校正后的输入上重跑了。原始文件没有改动。

| 路径 | 内容 |
|---|---|
| `<take_id>/exports/<名字>.pt` | 校正后的模型输入，43 个（球拍每条有拍头、 `_center` 、 `_handle` 三个变体） |
| `<take_id>/exports/<名字>_infer.pt` | IMU-HOI++ 的在线预测，43 个 |
| `<take_id>/imuhoi/<名字>_infer.pt` | IMU-HOI 的在线预测，33 个，字段名与上一行相同（球拍只有 `_center` ） |

两种方法的对比结果见 `demo/captures/visual_gt_poses/eval_imuhoi_vs_imuhoipp.md` 。

## 校正了什么

**1. 物体 IMU（TB100）的时钟和朝向。** 导出的时间轴每秒快 5.6 ms，绕竖直轴的朝向也有偏差（多数 5–70°）。校正公式：

    R(t) = Ry(psi) · R_export(t + a0 + rel·t)

`rel` = 0.005599，所有序列相同；`a0` 和 `psi` 逐条估计，只用 IMU 数据，没有用视频。参数在 `demo/captures/visual_gt_poses/vlmphys_source/heading/params_imu.json` ，核查过程见 `demo/captures/visual_gt_poses/tb100_heading_latency.md` 。

- 改变的字段： `obj_imu` 、 `obj_imu_real` 、 `obj_rot` 、 `obj_rot_6d` 、 `tb100_acc_smpl` 、 `tb100_ori_smpl` 、 `tb100_gyro_smpl` 、 `calibration` 。球拍的 `_center` 和 `_handle` 变体还改变了 `obj_trans` 、 `obj_trans_init` （参考点随旋转移动）。
- 新增的字段： `rotation_correction` ，记录这条序列用的 `psi` 、 `a0` 、 `rel` 。

**2. 人体加速度的取点。** 训练数据的人体加速度取在骨盆、左右脚踝、头、左右手腕，真实传感器绑在别处，小腿的偏差最大（膝盖下方 2–4 cm，离脚踝 36–38 cm）。这里用陀螺仪和固定偏移，把加速度换算到训练用的位置。33 条用同一组偏移，数值在 `demo/backend/config.py` 的 `HUMAN_LEVER_ARMS_M` 。

- 改变的字段： `human_imu` 、 `human_imu_real` （只有加速度，朝向不变）， `calibration.human_lever_arms_m` 。传感器原位的加速度仍在 `xsens_6imu_acc_smpl` 。
- 新增的字段： `human_lever_arm = True` 。

**3. 左右脚趾。** 原来的导出把左右脚趾的旋转接反了，这里已改回。

- 改变的字段： `pose` 、 `rotation_global` 、 `rotation_local_full_gt_list` 、 `local_quats_xyzw` 里的两个脚趾关节。关节位置不受影响。

其余字段与原始导出相同。

`a0` 和 `psi` 用整条录完的数据估计，偏移由这 33 条采集的 Xsens 人体动作拟合，所以两者都是离线标定，不是实时校正。

## 重新生成

`$A` 是 `demo/captures/visual_gt_poses/vlmphys_source` 的绝对路径，全部在仓库根目录运行：

    python $A/heading/fixed_copy.py --params $A/heading/params_imu.json --out <目录1>      # 第 1 项
    python $A/heading/body_fix.py --src <目录1> --out <目录2>                               # 第 2、3 项
    python $A/heading/infer_copies.py --dir <目录2> --racket_variants                       # IMU-HOI++
    python $A/heading/infer_imuhoi.py <目录2> <输出目录>                                     # IMU-HOI
