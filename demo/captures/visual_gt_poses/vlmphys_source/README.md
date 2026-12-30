# 采集真值与 TB100 校正：脚本、标注、参数

结果和说明见上一级的 `tb100_heading_latency.md`。这里的脚本以本文件夹为根目录；校正后的输入和两种方法的预测在 `demo/captures_corrected/` 。视频抽帧没有归档，需要时用下面的命令重新生成。

旋转模型：`R_true(t) = Ry(psi) · R_export(t + a0 + rel·t) · Exp(m)`。`rel` 是导出时间轴的速率误差（0.005599），`a0` 是残余延迟，`psi` 是朝向偏差，`m` 是传感器安装角（只用于真值，不用于输入校正）。

运行环境：SAGE 环境；`PYTHONPATH` 包含仓库根目录和 `demo/`；在 `demo/` 下运行。带 `$A` 的路径指本文件夹。

| 步骤 | 命令 | 输出 |
|---|---|---|
| 时钟速率 | `python $A/heading/clock_session.py` | `clock_session.json` |
| 只用 IMU 的朝向与延迟 | `python $A/heading/heading_fit.py` ，`python $A/heading/make_imu_params.py` | `heading_fit.json` ，`params_imu.json` |
| 只用轮廓的朝向 | `python $A/heading/sil_yaw.py <序列…>` | `sil_yaw_*.json` |
| 椅子、盒子朝向的照片实测 | `python $A/heading/legs_fit.py` ，`python $A/heading/box_edges.py` | `legs_fit.json` ，`box_edges.json` （已写进 `params_gt23.json` 的 `psi_photo` ） |
| 23 条轮廓法的参数与重解 | `python $A/heading/make_gt_params.py $A/vlm/rf_badmin_all.json` ，`python $A/heading/resolve_fix.py --params $A/heading/params_gt23.json --takes <序列…> --log <文件>` | `*_tb100rotfix_visual_gt.pt` |
| 标点抽帧 | `python $A/vlm/scripts/vlm_prep.py --takes <序列…>` | `vlm/<序列>/` |
| 标点旋转拟合 | `python $A/vlm/scripts/rot_fit.py --takes <序列…> --holdout 0 --out <文件>`（留出版用 `--holdout 0.2`） | `rf_*.json` |
| 标点 + 物理求解 | `python $A/vlm/scripts/solve4.py --takes <序列…> --rot-train <留出版> --rot-all <全量版> --out <文件>`（试跑加 `--no-save`） | `*_vlmphys_visual_gt.pt` |
| 输入校正副本，第 1 步：物体 IMU | `python $A/heading/fixed_copy.py --params $A/heading/params_imu.json --out <目录1>` | 校正了时钟和朝向的导出副本，不动采集目录 |
| 输入校正副本，第 2 步：人体加速度的取点和左右脚趾 | `python $A/heading/body_fix.py --src <目录1> --out <目录2>` | 最终的模型输入，也就是 `demo/captures_corrected/` 里的输入 |
| IMU-HOI++ 推理 | 在仓库根目录运行 `python $A/heading/infer_copies.py --dir <目录2> --racket_variants` | `<目录2>/<take_id>/*_infer.pt` |
| IMU-HOI 推理 | 在仓库根目录运行 `python $A/heading/infer_imuhoi.py <输入目录> <输出目录>` | `<输出目录>/<take_id>/*_infer.pt` |
| 两种方法的最终评估 | `python $A/heading/eval_methods.py ours_corrected captures_corrected exports` ， `python $A/heading/eval_methods.py imuhoi_corrected captures_corrected imuhoi` | `final_*.json` |
| 最终对比表 | `python $A/heading/final_table.py` | `eval_imuhoi_vs_imuhoipp.{md,json}` |
| 人体误差分析 | `python $A/human/dump_pp.py` （采集，GPU）， `python $A/human/dump_bench.py 40` （标准测试集，GPU）；然后 `split.py` ， `compare_domains.py` ， `variants.py` ， `bench_variants.py` ， `stride.py` | `human/*.json` ；逐帧输出 `pp/` 、 `bench/` 没有归档 |
| 采集质量统计 | `python $A/quality/raw_quality.py` ， `gt_quality.py` ， `visible.py` ， `root_take.py` ， `anchor.py` ，最后 `rank.py` | `quality/*.json` ； `sheet.py` 、 `strip.py` 出视频抽帧图 |
| 真值检查 | `python $A/heading/static_check.py` ，`low_iou.py` ，`jumps.py` ，`anchor_ray.py` ，`palm_check.py` ，`tilt_check.py` | 静止漂移、低重合片段、跳变、触碰点、手掌距离、倾斜 |
| 评估 | `python $A/heading/eval_copies.py --gt $A/heading/gt_tags.json [--pred <目录>] --out <文件>` | `eval_*.json` |

- `label_gpt2/` 、`label_claude/` ：两个模型各自的标点；`vlm/labels/` 是汇总。
- `qa/` 、`qa_round2/` ：10 条标点法序列的叠加图盲评；`qa_visual23/` ：23 条轮廓法序列的抽样盲评；`qa_visual23b/` ：椅子和盒子按实测朝向重解后的复评（同一个模型，见过旧版，不算盲评），这 10 条以它为准。
- `make_gt_params.py` 只算 IMU 与轮廓的加权朝向，重跑它会丢掉椅子和盒子的 `psi_photo` ；要复现现有真值，直接用归档里的 `params_gt23.json` 。
- `final_*_corrected.json` 是最终输入的结果， `final_*_tb100only.json` 是只校正物体 IMU 时的结果， `final_*_original.json` 是原始输入的结果； `human/` 和 `quality/` 里带 `_tb100only` 的文件同理。
- `eval_orig_all.json` 、 `eval_fix_all.json` 、 `table.json` 对应物体 IMU 校正前后，都没有人体加速度换算。
- 后端的时钟常数 2026-12-25 已改成 +2864 ppm，而 `a0` 、 `rel` 都是相对旧的导出时间轴估计的。所以 `rotfix.py` 的 `pin_export_clock()` 会先把常数固定回 −2720 ppm，再加校正，避免校正两次。以后用新后端导出的数据不需要 `rel` ，朝向仍要逐条估计。
- `claims.py` 、 `scan_hold.py` 、 `scan_sep.py` 、 `sketch.py` 是引言图选取时刻和核对数字用的。
- mob_001 原来误标成 chair_006，2026-12-25 改名；所有脚本、标注和结果里的名字已同步。
