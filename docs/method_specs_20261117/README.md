# 最终流水线的代码核对规格（2026-11-17）

由 3 个只读 agent 对照代码与最终运行配置（`outputs/IMUHOI++/RNN_cano/ot_combo_20261110/local/omomo/v2c_lg_static_biclose_s42/`）
逐条核对，每条结论带 file:line 或配置键。`docs/latex.tex` 第 4 节 Method 依据这三份写成。

- `spec_ot.md`：最终 OT（`v2c_lg_static_biclose`）：三头、闭环反馈、门控、biclose、α–β 滤波、静止门、refine 与评测重融合、损失、训练输入。
- `spec_vc_hp.md`：VC-v5ar 与 HP 的实现、标签、损失、阶段，以及与 10-08 草稿和 CVPR 原文的出入。
- `spec_train_infer.md`：训练阶段、计划采样、噪声模型、在线推理协议、数据规范化。

注意：`docs/method_ot_vc_vs_imuhoi_20261008.md` 已在多处过时（共享预测器、闭式融合、100 epoch 采样计划、高斯噪声）。
