# 前作协议对照进论文（2026-12-18，已应用 15:40）

数据来源： `outputs/IMUHOI++/cvpr_bridge_se2_20261213/summary/report.csv` 的 Offline 行
（`IMU-HOI++ (W=120, Route B2-Gate 135D, final)` 对前作发布权重），生成时间 2026-12-18 13:17。

## 用户决定（2026-12-18）

- 位置：4.2.1。
- 列：只保留与 Table 1 相同的三列（Obj、HOI、Root）。
- 正文不写 "synthesized noise-free"，前作的噪声设定只写 Gaussian white sensor noise；不写 HOI 的手腕口径。
- 贡献 4 不加第二个分母。
- 表号应为 Table 2。

## 已应用的改动（只改了 `latex/sec/experiments.tex`）

| 改动 | 位置 | 内容 |
|---|---|---|
| 新表 `tab:prelim_protocol` | `latex/sec/experiments.tex:60-86` | 单栏表，源码放在 plug-in 表之前，因此编号为 Table 2，原 Table 2-7 顺延为 3-8 |
| 指向句 | `latex/sec/experiments.tex:161` | 4.1.3 末尾前插入一句，指向 Section 4.2.1（不引用表号，避免 Table 2 先于 Table 1 被引用） |
| 新段落 | `latex/sec/experiments.tex:186-187` | 4.2.1 第二段，在 "Human motion and root tracking." 之前（该段引用 plug-in 表，所以新段必须在它之前，表号才与首次引用顺序一致） |

哈希： `latex/sec/experiments.tex` `1dd831bb1ad2` → `368eb22b3f12` ；其余三个 tex 未动。
备份： `docs/backup/latex_before_prelim_protocol_table_20261218T154022/` （含改前的台账）。
台账： `docs/paper_tables_protocol_registry.md` `0cc36a4e146b` → `b77b9083ab73` （表号顺延、各表行号、新增 Table 2 条目，15 个检查点的 `epoch` 重新解包核验）。

## 实测（临时目录 pdfLaTeX 三遍，源文件与正式稿逐字节相同）

- 15 页不变，0 个未定义引用，0 个 overfull，没有图表换页。
- Table 2 落在第 8 页左栏顶，紧贴 Table 1 下方；新段落 16 行，在第 9 页右栏。
- 表号：sota 1，prelim 2，plug 3，vc 4，swap 5，ot 6，unseen 7，cross 8。

## 本目录文件

| 文件 | 内容 |
|---|---|
| `table_conf_protocol.tex` | 已应用的三列表 |
| `text_conf_protocol.tex` | 已应用的段落 |
| `pointer_compared_methods.tex` | 已应用的指向句 |
| `v1_five_columns/` | 第一版草稿（五列表，段落含 noise-free 与 wrist 表述，放在第三段） |

## 数字核对（由 `report.csv` 重算）

| | OMOMO | IMHD² | BEHAVE | 三集均值 |
|---|---:|---:|---:|---:|
| Obj | 11.31 → 11.69（+3.4%） | 43.97 → 24.83（-43.5%） | 20.90 → 16.44（-21.3%） | 25.39 → 17.65（-30.5%） |
| HOI（前作口径） | 17.44 → 10.11（-42.0%） | 43.39 → 15.65（-63.9%） | 25.74 → 15.29（-40.6%） | 28.86 → 13.68（-52.6%） |
| Root | 11.07 → 7.56（-31.7%） | 18.37 → 16.41（-10.7%） | 11.14 → 10.04（-9.9%） | 13.53 → 11.34（-16.2%） |

"11.52 cm"（OMOMO 上前作只用惯性积分）取自前作 Table 3 的 IMU Only 行。

## 留意

- 前作发布的评测在测试时不加噪（噪声只在训练时加），正文按用户决定只写 "Gaussian white sensor noise"，句子用的是协议层面的 "uses"，没有写成测试信号带噪。
- 新表只对上 IMU-HOI 一行；GlobalPose*、TransPose*、DIP* 与前作表格的差异只由段落第一句覆盖。
- 没有验证：Overleaf 上带参考文献的编译。
