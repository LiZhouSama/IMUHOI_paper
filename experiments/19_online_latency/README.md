# 19 在线推理的单流耗时与延迟

日期：2026-11-29。用途：论文 5.5.3（Computational Efficiency and Latency）的实测数字。只测时间，不改任何模型或评测代码。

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
