# 19 在线推理的单流耗时与延迟

日期：2026-11-29（eager 基线）；2026-12-01 更新（CUDA Graph 重放，见文末“2026-12-01 更新”一节，**K = 1 的结论以该节为准**）；2026-12-02 补充（训练路径不受影响，见最后一节）。用途：论文 5.5.3（Computational Efficiency and Latency）的实测数字。11-29 的部分只测时间，不改任何模型或评测代码。

## 问题

论文主表的 IMUHOI++ 在真正逐帧流式推理（每发布一帧跑一个窗口）时，每帧要多少时间，能不能达到 30 fps；把连续 K 帧的窗口合成一批（多 K−1 帧延迟）能快多少；原版三分支 IMUHOI 在同一协议下是多少。

## 设置

- 模型和命令：论文主表的评测命令（`outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs/main__{full,imuhoi}__behave.json`），只把 `--online_batch_size` 改成 1（单流）、`--online_chunk` 改成 K，并用 `--sequence_path` 只跑 3 条序列。
- 序列：BEHAVE 测试集 `Date01_Sub01_boxlarge_hand`、`Date01_Sub01_monitor_move`、`Date01_Sub01_suitcase_lift`（1418–1422 帧，约 47 s）。
- 计时：`scripts/latency/time_online.py` 包住 `model.inference`，在每帧的进度回调处做 `torch.cuda.synchronize()` 后记时间；“稳态每帧耗时”是预热块（前 60 帧一次发布）之后，时间对已发布帧数的最小二乘斜率。它包含 HP、VC、OT 和 refine 头的全部逐帧计算；循环结束后一次性做的 refine 人体 FK 推导不在斜率里，`total_s / published` 一列把它和预热块都摊进去了。
- 硬件：RTX 4080 SUPER（WSL2，桌面占用约 5 GB 显存），Ryzen 9 7900X，PyTorch 1.13.1+cu117，fp32。测量时 GPU 上没有其他任务。

## 结果

| 模型 | K（每批窗口数） | 稳态每帧耗时 (ms) | 帧率 (fps) | total / published (ms) | 额外延迟 |
|---|---|---|---|---|---|
| IMUHOI++ | 1 | 49.7 | 20.1 | 47.9 | 0 |
| IMUHOI++ | 2 | 33.2 | 30.1 | 31.8 | 1 帧 |
| IMUHOI++ | 3 | 27.8 | 36.0 | 26.6 | 2 帧 |
| IMUHOI++ | 4 | 26.0 | 38.5 | 25.0 | 3 帧 |
| IMUHOI++ | 8 | 19.7 | 50.7 | 19.1 | 7 帧 |
| IMUHOI | 1 | 33.4 | 29.9 | 32.2 | 0 |

三条序列之间的差别不超过 3 ms（K=1：51.7 / 48.8 / 48.7 ms）。

参数量（检查点里的可训练参数）：
- IMUHOI++：HP 6,794,355 + VC 1,575,582 + OT 2,395,015 = 10,764,952。
- IMUHOI：HP 6,794,355 + VC 917,260 + OT 915,915 = 8,627,530。

## 结论

- 算法延迟是前瞻 D = 10 帧（0.33 s）。逐帧单窗口（K = 1）时 IMUHOI++ 为 49.7 ms / 帧，达不到 30 fps；IMUHOI 为 33.4 ms，刚好在 30 fps 线上。
- 把连续 K 帧的 HP / VC 窗口合成一批后，K = 2 刚到 30 fps，K = 3 为 36 fps（总延迟 12 帧 = 0.40 s），K = 8 为 51 fps。分块与逐帧在逻辑上等价（各窗口的初值都来自分块之前已发布的帧），论文所有评测用的是 K = 16。
- 每帧耗时与序列长度无关（每个窗口重新初始化，窗口长度固定）。

## 局限

- 只测了 BEHAVE 的 3 条序列、一台机器、一次运行；实现是未做优化的 PyTorch（没有导出 / 编译），耗时主要是每次调用循环核的开销，分块后每帧耗时下降也说明了这一点。
- 没有测四个基线（DIP* 等）的耗时，论文里不比较。
- WSL2 下 GPU 与桌面共用，绝对数值会随机器负载浮动。

## 复现

```bash
S=outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs
T=$PWD/process/IMUHOI++cano/processed_split_data_BEHAVE/test
# 一次只跑一个 GPU 任务；每次约 2–4 分钟
python scripts/latency/time_online.py $S/main__full__behave.json 1 experiments/19_online_latency/timing_full_behave_chunk1.json \
    $T/Date01_Sub01_boxlarge_hand.pt $T/Date01_Sub01_monitor_move.pt $T/Date01_Sub01_suitcase_lift.pt
# K = 2 / 3 / 4 / 8 把第二个参数换掉；IMUHOI 用 main__imuhoi__behave.json
```

## 2026-12-01 更新：CUDA Graph 重放，K = 1 达到实时

### 问题

上面的结果里，纯 10 帧延迟（K = 1）只有约 20 fps。本节查明原因并提速，要求发布的数值与改动前逐位相同。

### 原因

K = 1 时每帧约 52 ms 的分解（BEHAVE，batch 1，阶段边界同步）：HP 窗口前向 23.6 ms，VC 窗口前向 11.8 ms，OT 前向 12.0 ms，在线骨长统计 1.4 ms，其余胶水代码约 3.6 ms。瓶颈在主机端发射开销，不在 GPU 算力：

- 每帧约 1.1 万次 Python 调用、数千个小 CUDA 核；本机一个小算子约 9 µs，一次 `.item()` 同步约 76 µs，三个模块每帧共 72 次同步。
- cuDNN LSTM 按时间步发射：每帧约 21 次 LSTM 调用占 13.9 ms，其中 HP 的 6 个 hidden = 200 的 LSTM 每次 2.07 ms，batch 或 hidden 变大几乎不变。

### 做法

- 三个窗口前向（HP、VC、OT）改成无同步、可捕获，改写只换取值方式不换算术：列表索引改为设备上的索引张量；pytorch3d 的 `matrix_to_axis_angle` 和 human_body_prior 的刚体变换换成逐项相同的本地实现（`utils/capture_geometry.py`）；OT 的已知前缀长度在没有外部掩码时由张量形状得出。
- `model/rnn/cuda_graph.py` 的 `CudaGraphCall`：每种输入签名第一次调用走 eager，第二次捕获成 CUDA Graph，之后每帧只拷贝输入并重放；捕获失败则该签名永久回退 eager 并告警一次。
- 开关默认关闭：`inference(..., online_cuda_graph=True)`、配置键 `online_cuda_graph`，或 `eval_batch_online.py` / `vis_IMUHOI.py` / `demo.py` 的 `--online_cuda_graph`。不开时所有命令的行为与之前相同。
- 原版 IMUHOI 的 VC / OT 做了同样的两处改写，三个前向也能捕获，所以两种方法在同一执行方式下可比。

### 结果

协议同上（三条 BEHAVE 序列，batch 1，每帧同步后计时，预热块之后的最小二乘斜率），eager 与图模式交替测量。

| 模型 | 执行方式 | K | 稳态每帧耗时 (ms) | 帧率 (fps) | 中位数 (ms) | p95 (ms) | 额外延迟 |
|---|---|---|---|---|---|---|---|
| IMUHOI++ | eager（新代码） | 1 | 43.70 | 22.9 | 42.2 | 54.0–56.0 | 0 |
| IMUHOI++ | CUDA Graph | 1 | 12.09 | 82.7 | 12.0 | 13.0–13.5 | 0 |
| IMUHOI++ | CUDA Graph | 2 | 10.28 | 97.3 | – | – | 1 帧 |
| IMUHOI++ | CUDA Graph | 3 | 9.33 | 107.1 | – | – | 2 帧 |
| IMUHOI | eager（新代码） | 1 | 26.49 | 37.7 | 25.5 | 33.5–34.0 | 0 |
| IMUHOI | CUDA Graph | 1 | 6.23 | 160.6 | 6.2 | 6.8–7.0 | 0 |

- 图模式重复测量很稳：IMUHOI++ K = 1 四次运行为 12.09–12.12 ms。三条序列分别为 12.12 / 12.02 / 12.13 ms。
- eager 受主机负载影响大（发射开销约束）：同一天新代码 K = 1 测得 43.7、45.0、48.8 ms；改动前的代码同协议为 50.4 ms（11-29 记录为 49.7 ms）。去掉同步本身让 eager 快了约 6 ms。
- K > 1 时一个分块内各帧的间隔不均匀，中位数和 p95 没有意义，只报斜率。
- 图在进程内只捕获一次：稳态第 2 帧有一次约 0.19 s 的捕获开销（单帧尖峰，对斜率的影响可忽略）；之后跨序列复用。

### 等价性

- 逐位一致（79 个发布张量，按字节比较）：BEHAVE `Date01_Sub01_boxlarge_hand`（1408 帧）、OMOMO `1008`（256 帧）、IMHD `bat_pickup_putdown`（1811 帧），新代码 eager 和图模式各自对改动前代码的输出。
- 同一进程连续跑 26 条 OMOMO 序列（图跨序列复用，期间 HP 平滑矩阵缓存被淘汰 2 次，输出留在 GPU 上到最后才导出）：26 条全部与改动前逐字节一致。
- batch 2、K = 1（开逐调用校验）和 batch 1、K = 3 的图模式：与改动前同设置的 eager 逐字节一致。
- 原版 IMUHOI：43 个发布张量，eager 和图模式都与改动前逐字节一致。
- 默认路径（图关闭，论文设置）：BEHAVE 和 PAHOI 的主表评测重跑，`results` 下 93 个字段与论文存档的 `eval.json` 完全相等。
- 测试：`test/test_rnn_*.py` 与 `test/test_capture_geometry.py` 共 334 通过、2 失败；失败的 `test_rnn_ot_three_heads.py::test_invalid_three_head_combinations_rejected[changes0/1]` 在改动前就失败。

### 结论

- 纯 10 帧延迟（K = 1）下 IMUHOI++ 为 12.1 ms / 帧（82.7 fps，p95 13.5 ms），是 30 fps 传感器帧率的 2.7 倍；不再需要靠分块换实时。
- 同一执行方式下原版 IMUHOI 为 6.2 ms / 帧，IMUHOI++ 约为它的 2 倍。
- 提速来自消除发射开销，数值不变；论文的所有评测数字不受影响。

### 局限

- 只在这一台机器（RTX 4080 SUPER，WSL2，PyTorch 1.13.1）上测过；图模式要求 CUDA、eval 模式、无梯度，输入形状固定（窗口 70 帧）。
- 捕获期间同一线程之外不能有别的 CUDA 工作插入同一条流；`vis_IMUHOI.py` 的推理在后台线程，开关已接线但没有在带窗口的环境里实测。
- 仓库里仍然没有逐帧步进的流式接口：`inference(online_state=...)` 每来一段数据会把累积的整段序列重算一遍。这里测的是在录好的序列上逐帧模拟的在线协议。
- 图模式下剩余的每帧开销主要是未进图的胶水代码（在线骨长分位数统计约 1.6 ms、历史累加器约 1.2 ms、窗口切片与拼接约 2.3 ms）。

### 复现

```bash
S=outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs
T=$PWD/process/IMUHOI++cano/processed_split_data_BEHAVE/test
SEQ="$T/Date01_Sub01_boxlarge_hand.pt $T/Date01_Sub01_monitor_move.pt $T/Date01_Sub01_suitcase_lift.pt"
# 计时：去掉 --online_cuda_graph 即 eager；第二个参数是 K；IMUHOI 用 main__imuhoi__behave.json
python scripts/latency/time_online.py $S/main__full__behave.json 1 OUT.json $SEQ --online_cuda_graph
# 等价性：导出整条序列的发布张量并逐字节比较；REPO=<另一份检出> 可导出旧代码的输出
python scripts/latency/dump_online.py $S/main__full__omomo.json SEQ.pt --out-dir DIR --online_cuda_graph
IMUHOI_CUDA_GRAPH_VERIFY=1 python scripts/latency/dump_online.py ...   # 每次图调用同时跑 eager 并逐位核对
python scripts/latency/compare_dumps.py REF.pt NEW.pt
```

数据文件：`timing_full_behave_chunk{1,2,3}_graph.json`、`timing_imuhoi_behave_chunk1_graph.json`、`timing_{full,imuhoi}_behave_chunk1_eager_20261201.json`（同一时段交替测量）。

## 2026-12-02 补充：训练路径不受影响

上一节的等价性证据都在推理路径上（fp32、无梯度）。被改写的模块训练时也在用，而训练走 bf16 混合精度并需要梯度，这一节补上这部分核对。

### 做法

`training_parity/drive.py` 用已发表的 IMHD 训练命令（seed 42），从改动前的代码树（`git archive 9942152` 导出）和当前代码树各跑一遍缩短的日程（每个阶段 1–2 个 epoch，每个 epoch 都评测），然后逐字节比较两边写出的全部 checkpoint（权重、优化器状态、各分项 loss），以及第一步的前向输出和梯度。

### 结果

| 设置 | 训练任务 | 改动前 vs 当前 |
|---|---|---|
| GPU，bf16 AMP（发表所用设置） | 本方法 OT：v5 VC + v2 OT，3 个 OT epoch + 2 个联合 epoch | 6732 个张量、5255 个数值，0 处不同 |
| GPU，bf16 AMP | 原版 IMUHOI OT，同样的日程 | 5114 个张量、4861 个数值，0 处不同 |
| GPU，bf16 AMP | 对照：改动前的代码跑两次 | 0 处不同（训练逐位可复现，上面两行的比较有效） |
| CPU，fp32 | VC v5、VC v4、IMUHOI VC、本方法 OT、IMUHOI OT | 权重与优化器状态全部逐字节一致 |

- GPU 两组的第一步前向输出（HP 16 个、OT 38 / 21 个、VC 14 / 5 个张量，bf16 与 fp32 都有）和两个阶段的首步梯度也逐位相同。
- bf16 autocast 下 `utils/capture_geometry.py` 的两个函数与 pytorch3d / human_body_prior 的取值和梯度逐位相同（`training_parity/amp_geometry_check.py`，同一内容已加进 `test/test_capture_geometry.py`）。OT 训练会把 bf16 的相对旋转矩阵传给轴角转换，参考实现里的 `** 2` 在 CUDA autocast 下按 fp32 计算；本地实现保持同样的写法。
- 同一次 GPU 复核里重跑了 OMOMO `1008` 的图模式导出（开逐调用校验）：79 个发布张量与改动前逐字节一致。`test_capture_geometry.py`、`test_rnn_cuda_graph.py`、`test_rnn_online_cuda_graph.py` 共 29 项通过。

### 顺带发现的两件事（与本次改动无关）

- **PyTorch 1.13.1 的 CPU GELU 反向有缺陷。** 上游梯度非连续时它返回垃圾值，而 batch_first 的 GRU / LSTM 回传的输入梯度正是非连续的。`BimanualClosure` 的编码器（LayerNorm → Linear → GELU → GRU）因此在 CPU 上得到 1e25 量级的梯度，总范数为 inf，梯度裁剪把所有梯度乘成 0：模型不学习，也不报错，表现还随内存布局变化。CUDA 核是对的（fp32 和 bf16 都验过，`training_parity/gelu_check.py`），GPU 训练不受影响。在这个环境的 CPU 上训练或核对含 GELU 的模块的梯度之前，要先绕开它（`run_train.py` 的 `TRAINPAR_SAFE_GELU=1`，只把回传梯度变连续，前向数值不变）。
- **日志里的总 loss 末位会随运行抖动。** 损失模块用集合保存分项名，分项的累加顺序随 Python 的字符串哈希种子变化，总和可以差 1 ulp；各分项、梯度和权重不受影响。需要逐位比较总 loss 时固定 `PYTHONHASHSEED`（`drive.py` 已固定）。

### 复现

```bash
W=<工作目录>; mkdir -p $W/head
git archive 9942152 train model utils configs dataset | tar -x -C $W/head      # 改动前的代码树
for d in process datasets noitom; do ln -s "$(readlink -f $d)" $W/head/$d; done
cd experiments/19_online_latency/training_parity
TRAINPAR_WORK=$W TRAINPAR_SAFE_GELU=1 python drive.py cpu vc_v5 vc_v4 vc_imuhoi ot_full ot_imuhoi3b   # CPU，约 13 分钟
TRAINPAR_WORK=$W python drive.py gpu ot_full ot_imuhoi3b             # GPU 需独占，约 3 分钟
TRAINPAR_WORK=$W TREES="head headb" python drive.py gpu ot_full      # 运行间对照
python amp_geometry_check.py; python gelu_check.py                    # GPU；加 DEVICE=cpu 在 CPU 上跑
```
