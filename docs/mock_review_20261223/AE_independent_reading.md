# 责任编辑独立阅读（写于阅读任何审稿意见之前）

对象：`latex/main.pdf`（2026-12-21 14:09 生成，19 页，SHA-256 前 16 位 `566c0fcca29eaa75`）。
依据：只用这份 PDF，以及前作 CVPR 正文（2026-06-25 版）和补充材料。没有打开 tex、代码、实验目录。
数字均由 `checks/audit_tables_1_3.py`、`checks/audit_tables_4_8.py` 从论文表格重算；Fig. 7 的瞬时误差由 `checks/fig7_instantaneous.py` 从 PDF 矢量曲线反推。

## 按影响排序

1. **三项贡献都没有被单独检验。**
   - 贡献 1：表 4 只有"整个模块 vs IMU-HOI"。姿态先验、转移监督、运动门控、10 帧前视从未单独去掉。IMU-HOI 的接触网络是因果的（Sec. 4.1.3 "its causal velocity/contact"），我们的 p_m、b_t 用前视（Sec. 3.3），这个信息差没有交代。
   - 贡献 2：表 6 的 "w/o state feedback & constraints" 一次去掉式 (9) 反馈、式 (10) 静止保持、双手闭合、B_s 与时间滤波。正文引用的最大效应（抓取前静止段 Obj <1 cm → 13.8–23.2 cm）恰好是静止保持的效应，不是状态反馈的效应。
   - 贡献 3：没有"看不见物体"的同结构精修对照。自家骨干上 Pos 只改善 0–0.07 cm；长序列 Root 只改善 2.5%–6.2%。
2. **IMU-HOI 基线是否公平。** 前作有 Stage II+III 联合微调，其补充材料表 1 显示去掉后 OMOMO/IMHD²/BEHAVE 的 Obj 从 11.31/43.97/20.90 变为 13.17/49.10/24.56；稿件表 1 冻结人体骨干，没有说明这一阶段被去掉。窗口从 120 改为 60。PAHOI 上 IMU-HOI（17.34/21.36）比纯积分 IMU-only（15.76/20.18）还差，而它的接触 F1 高达 93–94、Seg 87.9，正文却解释为 "unconstrained gating ... under sparse contact"。
3. **唯一的真实物体 IMU 数据（IMHD²）上 Obj 只降 5.8%**（33.68→31.71），正文只列 BEHAVE 和 HODome 的降幅，没有点出这一格。身体 IMU 全部是合成的。
4. **核心更新式里的 x_s(t) 没有公式。** 式 (11)(13) 都依赖它，正文只说 "closure-regularized hand candidates, which are temporally filtered"。
5. **长时程证据太薄。** 时间维证据只有一条 47.3 s 序列的累计均值。反推瞬时误差：最后 10 s IMU-HOI++ 48.8 cm、IMU-HOI 46.0 cm；最后 5 s 62.5 / 61.2 cm。
6. **两处机理表述与公式不符。** (a) "Directly regressing planar position offsets breaks SE(2) equivariance" 不成立：在 Y_t 系内回归偏移再乘 R_ψ 同样等变。(b) "motion discrepancy against a stationary ... object exposes horizontal root slip"，但静止时 p_m→0，ν_t=0，式 (12) 把水平修正关掉了。
7. **协议信息缺口。** 主划分测试序列数、训练轮数、模型选择规则、验证集、随机种子、接触/运动标签阈值、零体型重定向后物体轨迹怎么处理、虚拟 IMU 放在物体哪里，都没有写。
8. **启动段。** 每条序列前 60 帧在 70 帧缓冲填满后一次性输出，对应最多 69 帧未来信息；OMOMO/PAHOI 中位长度 5.7/6.6 s，这一段占约 35%/30%。

## 可以直接改的数字和引用错误

- "13%–30% below the strongest external baseline"：按表 1 是 15.4%–29.6%。
- Fig. 6 的结论在 BEHAVE 上相反：晚释放 +30 帧 +4.0 cm，早释放 −30 帧 +3.1 cm；"5.6–9.4 cm" 不覆盖 BEHAVE 的截断。
- "dashed inset in Fig. 1(b)" 和图注 "(dashed)"：图里没有这个元素。
- "closely matches physics-optimized GlobalPose* elsewhere"：四个数据集上差 8%–12%。
- "2–3 cm mesh-free scale gap"：按表 7 为 1.27–3.30 cm。
- 表 7 BEHAVE Unseen-S 的 Root 变差（17.19→17.73），正文没提。
- 起始沿没有变陡：Fig. 5 手接触 onset 比值 1.0×/0.9×/1.4×，正文只写了释放沿。

## 初步判断

Major Revision。系统完整、评测面广、对前作的改进真实存在；短板是归因和基线，而不是有没有效果。

---

**讨论后的更正（2026-12-23，正文保留初读原样）：** 上面第 2 条说“PAHOI 上 IMU-HOI 比纯积分 IMU-only 还差”，数字没错，但不能由此推出 IMU-HOI 比它自己的惯性支路还差。Table 6 的图注写明 IMU-only 用的是新模块输出的速度。R1 和 R4 在讨论中指出了这一点。
