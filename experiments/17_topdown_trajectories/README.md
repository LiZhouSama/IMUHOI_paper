# 17 俯视轨迹图（五个数据集 × 六个方法）

日期：2026-11-22，2026-11-23 改版（补 OMOMO 和 PAHOI，IMHD 换序列，改选序列的方式）。用途：论文 5.2.3（Qualitative Comparison）的多数据集、多方法定性对比图，也是论文里曲线图之外的一种图。

## 图里画的是什么

- 每行是一个数据集的一条测试序列，每列是一个方法（主表的六行）：DIP\*、TIP\*、TransPose\*、GlobalPose\*（带各自的物体头）、IMUHOI（原版三分支）、IMUHOI++。
- 每格：GT 物体轨迹（灰色粗线）+ 该方法发布的物体轨迹（彩色细线），从正上方看水平面。三角 = 起点，方块 = GT 终点，圆点 = 该方法的终点。
- 右下角：该方法在这条序列上的 Obj Err。左侧：数据集和序列时长。第一列有比例尺（自动放在不压轨迹的角落）。
- **窗口**：同一行六格用同一个窗口，以 GT 轨迹为中心；能放下所有方法的完整轨迹就放下，最大不超过 GT 轨迹半径的 1.8 倍（`CLIP`）。漂得更远的轨迹在边框处截断。11-22 的版本是把最差方法的整条轨迹也放进窗口，GT 被压得很小，所以改了。

## 轨迹从哪来

`scripts/bev_traj/export_trajectories.py`，不改评测代码：

- IMUHOI++ 和 IMUHOI 用主表命令（`paper_hpfix_20261118/specs/main__{full,imuhoi}__<ds>.json`）重跑，在 `_batched_online_predict_dataset` 处取出每条序列的发布轨迹。物体轨迹用 `eval_IMUHOI._build_published_object_trans`，也就是主表 Obj Err 打分的那条。
- 四个基线用各自论文评测的检查点和协议（`outputs/Comparisons/all4_cano_20261023/<ds>/<method>`，OMOMO 在 `omomo_cano_20261023/<method>`），通过 `eval_comparison.py --save_predictions` 取出。DIP 用 GT 根位移，与论文表格一致。PAHOI 的评测报告里记的检查点路径是修复时的另一个工作树，已不存在，脚本改用同目录的 `selected.pt`，逐序列核对通过。
- **核对**：从导出的轨迹重算每条序列的 Obj Err，与论文评测的逐序列数值比较。五个数据集 × 六个方法共 30 个组合、全部序列都对上：数据集均值最大差 0.000004 cm，逐序列最大差 0.00008 cm。各方法导出的 GT 轨迹逐帧相同（差值为 0），基线比两个循环模型多发布末尾 10 帧。

## 序列怎么选

用户的要求是“可视化比较好看、对比显著”，所以这是一张**挑过序列的定性图**。11-22 的规则（六个方法的误差都排在各自 20%–80% 分位，再取范围最大）在 IMHD 上只剩 1 条原地挥棒的序列，轨迹是一团，已弃用。现在的做法：

1. `plot_bev.py::candidates()` 给每条测试序列算：GT 轨迹的水平范围；路径长 / 范围（直线走是 1，绕一圈约 3，原地打转很大）；IMUHOI++ 的误差 / 范围；（其余方法里最小的误差 − IMUHOI++ 的误差）/ 范围。IMUHOI++ 的误差不超过范围的十分之一时，按最后一项排序。
2. 排在前面的序列画成候选图（`candidates/<ds>_obj_*.png`，IMHD 是全部 15 条），看图挑。
3. 记录选中序列上每个方法的误差在它自己的测试集分布里的分位（p0 = 它最好的一条，p100 = 最差的一条），用来判断这条序列对每个方法是偏容易还是偏难。

选中的序列：

| 数据集 | 序列 | 时长 | 测试序列数 | GT 物体水平范围 | 路径长 / 范围 | 在边框处截断的方法 |
|---|---|---|---|---|---|---|
| OMOMO | `5660` | 7 s | 1173 | 3.00 m | 2.2 | 无 |
| IMHD | `20230827__20230827_yuzhm_bat__bat_holdhead_hit` | 61 s | 15 | 2.52 m | 8.3 | TIP\*、TransPose\* |
| BEHAVE | `Date01_Sub01_monitor_move` | 47 s | 59 | 2.73 m | 9.6 | TIP\*、TransPose\* |
| HODOME | `subject01_keyboard` | 61 s | 36 | 5.55 m | 5.0 | 无 |
| PAHOI | `1_290` | 11 s | 113 | 2.16 m | 1.4 | 无 |

图中的 Obj Err（cm）和它在该方法测试集分布里的分位：

| 数据集 | DIP\* | TIP\* | TransPose\* | GlobalPose\* | IMUHOI | IMUHOI++ |
|---|---|---|---|---|---|---|
| OMOMO | 111.9（p91） | 49.1（p83） | 44.2（p87） | 35.6（p92） | 24.0（p85） | 12.1（p66） |
| IMHD | 280.3（p57） | 334.1（p77） | 123.1（p3） | 55.1（p3） | 25.6（p17） | 17.3（p23） |
| BEHAVE | 105.5（p67） | 115.3（p43） | 119.1（p74） | 73.2（p52） | 66.9（p43） | 16.5（p21） |
| HODOME | 214.4（p76） | 211.5（p65） | 89.6（p26） | 122.4（p71） | 47.3（p26） | 21.8（p38） |
| PAHOI | 40.4（p85） | 10.3（p41） | 15.9（p81） | 9.4（p69） | 28.4（p83） | 7.0（p35） |

作为对照，主表的全测试集均值（cm）：

| 数据集 | DIP\* | TIP\* | TransPose\* | GlobalPose\* | IMUHOI | IMUHOI++ |
|---|---|---|---|---|---|---|
| OMOMO | 66.63 | 34.64 | 26.24 | 18.91 | 17.17 | 11.46 |
| IMHD | 274.25 | 276.28 | 356.46 | 266.77 | 103.31 | 32.11 |
| BEHAVE | 88.10 | 126.25 | 84.91 | 83.90 | 95.30 | 21.41 |
| HODOME | 162.36 | 198.22 | 169.37 | 116.14 | 81.43 | 24.89 |
| PAHOI | 25.99 | 15.01 | 11.84 | 8.29 | 19.71 | 8.41 |

每一行的取舍：

- **OMOMO `5660`**（7 s，两次转向）：只有 IMUHOI++ 把两段弧线都跟下来。这条序列对所有方法都偏难（IMUHOI++ 自己是 p66，12.1 cm，略差于它的均值 11.46），对基线更难（p83–p92）。方法间的排序与主表一致，但差距比主表平均大：各基线与 IMUHOI++ 的误差比是 9.2 / 4.1 / 3.7 / 2.9 / 2.0，主表是 5.8 / 3.0 / 2.3 / 1.7 / 1.5。
- **IMHD `yuzhm bat_holdhead_hit`**（61 s）：全部 15 条里 GT 轨迹最干净的一条，是一个不规则的环。IMUHOI++ 和 IMUHOI 都跟着环走，GlobalPose\* 变形，其余三个漂出窗口。这一行对基线偏有利：GlobalPose\* 和 TransPose\* 在这条序列上是各自 IMHD 最好的一条（p3），IMUHOI 是 p17，所以 IMUHOI 与我们的差距（25.6 vs 17.3）远小于主表（103.3 vs 32.1）。
- **BEHAVE、HODOME**：沿用 11-22 的选择（当时的规则：六个方法都在 20%–80% 分位，取范围最大）。各方法的分位在 p21–p76 之间。
- **PAHOI `1_290`**（11 s）：主表里 GlobalPose\* 在 PAHOI 上的 Obj Err（8.29）与 IMUHOI++（8.41）持平，所以这里没有选对比最强的序列，选的是一条与主表一致的：TIP\* 和 GlobalPose\* 贴着真值（10.3 / 9.4），IMUHOI++ 最小（7.0），DIP\*、IMUHOI、TransPose\* 明显偏离。

备选序列（`topdown_object_trajectories_alternatives.{pdf,png}`，同样的画法，换序列只需改 `plot_bev.py` 里的 `PICKS`）：

| 数据集 | 备选序列 | 时长 | 范围 | DIP\* | TIP\* | TransPose\* | GlobalPose\* | IMUHOI | IMUHOI++ |
|---|---|---|---|---|---|---|---|---|---|
| OMOMO | `2652` | 7 s | 2.84 m | 87.2（p76） | 23.5（p35） | 19.2（p41） | 26.8（p82） | 17.9（p65） | 8.9（p37） |
| IMHD | `20230901__20230901_songzn_suitcase__suitcase_lefthand_carry` | 60 s | 3.28 m | 119.3（p3） | 161.9（p17） | 363.0（p70） | 213.3（p63） | 671.6（p97） | 18.9（p30） |
| PAHOI | `1_143` | 10 s | 2.05 m | 34.1（p75） | 17.2（p69） | 20.3（p90） | 13.6（p90） | 33.2（p87） | 7.1（p39） |

- OMOMO `2652`：一条单弧线，各方法的分位更居中（p35–p82），画面简单，对比没有 `5660` 强。
- IMHD 提箱子绕圈：对比更强，但 GT 是几圈叠在一起，IMUHOI 在这条序列上是它最差的一条（671.6 cm，漂出窗口）。
- PAHOI `1_143`：五个基线都明显偏离，画面对比最强；但 GlobalPose\* 和 TransPose\* 在这条序列上是各自的 p90，与主表里 GlobalPose\* 持平的事实不一致。

## 人体根节点版本

`topdown_root_trajectories.{pdf,png}`：同一批序列的人体根节点轨迹，Root Err（cm；DIP 用 GT 根位移）：

| 数据集 | TIP\* | TransPose\* | GlobalPose\* | IMUHOI | IMUHOI++ |
|---|---|---|---|---|---|
| OMOMO | 6.4 | 13.6 | 11.4 | 13.0 | 4.8 |
| IMHD | 18.0 | 13.6 | 16.6 | 8.8 | 6.2 |
| BEHAVE | 31.7 | 23.6 | 24.8 | 52.8 | 16.1 |
| HODOME | 19.5 | 27.0 | 16.4 | 29.9 | 14.4 |
| PAHOI | 6.0 | 15.2 | 9.6 | 5.2 | 6.2 |

这五条序列上，TIP\* / TransPose\* / GlobalPose\* 的 Root Err 是 6–32 cm，Obj Err 是 9–334 cm：基线的根节点轨迹大体在真值上，物体轨迹漂走。DIP\* 用的是 GT 根位移，Obj Err 仍有 40–280 cm。PAHOI 这条序列上 IMUHOI 和 TIP\* 的 Root Err 比 IMUHOI++ 小（5.2 / 6.0 vs 6.2）。

## 数字的口径

循环模型发布前 T − 10 帧，基线发布全部 T 帧。图和图中的数字都截到共同的前 T − 10 帧，所以两个循环模型的数字与论文评测的逐序列值相同，基线的数字与逐序列值相差 −7.0 到 +0.8 cm。差得最多的是 OMOMO 这条 7 秒序列上的 DIP\*（图中 111.9，整条序列 119.0，末尾 10 帧的误差最大），其余 19 个数相差在 −2.7 到 +0.8 cm 之间。分位按整条序列的逐序列值计算。

## 对论文的影响

- 可以作为 5.2.3 的定性对比图：分钟级的三个数据集上，四个基线的物体轨迹离开真值，IMUHOI 有可见偏移，IMUHOI++ 从头到尾贴着真值；OMOMO 的两次转向只有 IMUHOI++ 跟下来；PAHOI 上 TIP\* 和 GlobalPose\* 也贴着真值。
- 这是挑过序列的定性图，正文和图注里**不能写“典型 / 有代表性的序列”**，写“每个数据集一条测试序列”。定量结论以主表为准。
- 插图块和图注在 `paper_figure.tex`，已加入 `docs/latex.tex`（Figure 5.3.2 之前，标注为 5.2.3），需要把 `topdown_object_trajectories.pdf` 上传到 Overleaf 的 `Figures/`。5.2.3 的正文句子只在 `paper_figure.tex` 里，没有写进论文。

## 局限

- 每个数据集只画一条序列，而且是人工挑的；分位表说明了每条序列对各方法的难易，OMOMO 这一行放大了差距，IMHD 这一行缩小了差距。
- 只画水平面，高度方向的误差看不到（Obj Err 的数字是三维的）。
- 轨迹上没有时间刻度，只有起点和终点。漂出窗口的轨迹被截断，看不到它最远到了哪里（数字里有）。

## 文件

- `topdown_object_trajectories.{pdf,png}`：论文图（7.16 × 6.25 in）。
- `topdown_object_trajectories_alternatives.{pdf,png}`：三条备选序列。
- `topdown_root_trajectories.{pdf,png}`：同一批序列的人体根节点轨迹。
- `selection_{obj,root}.json`、`selection_alternatives_obj.json`：选中的序列、各方法的误差和分位。
- `candidates/`：候选图和每个数据集全部序列的打分表（`<ds>_candidates.json`）。IMHD 是全部 15 条，PAHOI 是打分最高的 24 条，OMOMO 是预筛后的 32 条（范围 ≥ 2.2 m、时长 ≥ 5 s、IMUHOI++ 在自己的 p25–p80、没有基线超过自己的 p97）。
- `paper_figure.tex`：figure 块、图注和 5.2.3 的句子草稿。
- 轨迹：`outputs/IMUHOI++/RNN_cano/bev_traj_20261122/<ds>/<method>.npz`（五个数据集全部测试序列，共 120 MB），`<method>.json` 是核对结果。

## 重新生成

```bash
# GPU，一次一个。OMOMO：IMUHOI++ 12 分钟，IMUHOI 6 分钟，DIP / TransPose / GlobalPose 各 8–9 分钟，TIP 20 分钟；
# 其余数据集每个方法 1–10 分钟
for ds in omomo imhd behave hodome pahoi; do for m in ours imuhoi dip18 transpose globalpose tip; do
  python scripts/bev_traj/export_trajectories.py --dataset $ds --method $m; done; done
python scripts/bev_traj/plot_bev.py                  # 物体轨迹（论文图）
python scripts/bev_traj/plot_bev.py --alternatives   # 备选序列
python scripts/bev_traj/plot_bev.py --what root      # 人体根节点轨迹
python scripts/bev_traj/plot_bev.py --sheet pahoi    # 某个数据集的候选图
python scripts/bev_traj/plot_bev.py --pick pahoi=1_143 --name try_pahoi   # 临时换一条序列看效果
```
