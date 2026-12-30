"""Write tb100_heading_latency.{md,json} from table.json, the evaluation files, the re-solve log and the blind ratings."""
import json, collections, numpy as np
from pathlib import Path
W=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading'); G=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses'); J=lambda n:json.load(open(W/n)); S0=W.parent
T,old,o,n,RS,low,tag,P,JP=J('table.json'),J('eval_old_tb100rot.json'),J('eval_orig_all.json'),J('eval_fix_all.json'),J('resolve23.json'),J('low_iou.json'),J('gt_tags.json'),J('params_imu.json'),J('jumps.json')
name={'mob':'拖把','bag':'包','monitor':'显示器','chair':'椅子','badmin':'球拍','box':'盒子'}
# Segments checked by eye: the segmentation follows another object and the model is off with it.
WRONG={'box_005':[[204,253]],'badmin_005':[[774,801],[913,941],[1333,1361],[1548,1562]],'monitor_001':[[663,700]],'monitor_004':[[558,699],[1507,1512]],'monitor_005':[[1187,1378],[1409,1453],[1825,1851]],'bag_005':[[732,737]]}
def m(R,k): return np.nanmean([r[k] for r in R])
def rng(R,k): a=[r[k] for r in R]; z=lambda v:f'{v:+.0f}°'.replace('-0°','0°').replace('+0°','0°').replace('-','−'); return f'{z(min(a))} … {z(max(a))}'
def ev(d,Q): return f"{np.mean([d[q]['obj'] for q in Q]):.1f} / {np.nanmean([d[q]['hoi'] for q in Q]):.1f}"
R23={**json.load(open(S0/'qa_visual23/ratings.json')),**(json.load(open(S0/'qa_visual23b/ratings.json')) if (S0/'qa_visual23b/ratings.json').is_file() else {})}
first={k:json.load(open(S0/'qa'/k/'ratings.json')) for k in ('mop','racket')}; second={k:json.load(open(S0/'qa_round2'/k/'ratings.json')) for k in ('mop','racket')}
c10=collections.Counter(second[k].get(t,{}).get(f,e)['rating'] for k in first for t,x in first[k].items() for f,e in x.items()); c23=collections.Counter(e['rating'] for x in R23.values() for e in x.values())
bad=[(t,int(f[1:]),e.get('offset_cm'),e.get('note','')) for t,x in R23.items() for f,e in x.items() if e['rating']=='bad']
def cs(c): s=c['good']+c['fair']+c['bad']; return f"{s} 帧能看清，其中 {c['good']} 帧好、{c['fair']} 帧一般、{c['bad']} 帧差"
A=list(tag); V=[q for q in A if tag[q]=='vlmphys']; S=[q for q in A if tag[q]!='vlmphys']; L=[]; p=L.append
d=np.array([r['psi_imu']-r['psi_video'] for r in T]); same=np.array([r['psi_imu']*r['psi_video']>0 for r in T]); both=np.where(same,np.minimum(np.abs([r['psi_imu'] for r in T]),np.abs([r['psi_video'] for r in T])),0); nj=sum(len(v) for q,v in JP.items() if tag[q]!='vlmphys'); qj=sum(tag[q]!='vlmphys' for q in JP)
p('# TB100 朝向偏差与延迟核查：33 条采集（2026-12-24，12-25 更新）\n')
p('采集目录里的原始 `.pt` 没有改动，校正后的输入和预测在 `demo/captures_corrected/` 。IMU-HOI 与 IMU-HOI++ 的最终对比见 `eval_imuhoi_vs_imuhoipp.md` 。**本页的 ObjErr / HOI 只反映物体 IMU 的校正**；12-25 下午又校正了人体加速度的取点，误差进一步下降，最终数字以那份对比为准。“朝向”指绕竖直轴的旋转；倾斜没有问题（物体平放时误差 1–2.5°）。\n')
p('## 结论\n')
p(f"- **33 条全部有时钟误差。** 导出的 TB100 时间每秒快 5.6 ms，物体旋转越来越滞后于人体动作：开头 {min(r['lag0'] for r in T):.0f} … {max(r['lag0'] for r in T):+.0f} ms，结尾 {min(r['lag1'] for r in T):+.0f} … {max(r['lag1'] for r in T):+.0f} ms。".replace(' -',' −'))
p(f"- **{(both>5).sum()} 条有超过 5° 的朝向偏差**，其中 {(both>10).sum()} 条超过 10°（IMU 和视频两种估计都超过才计入）。拖把约 +70°，包和显示器约 +12 … +30°，椅子约 −6 … −20°，球拍 0 … +13°，盒子只有几度。")
p(f"- 两种估计互相独立：一种只用 IMU（匹配手与物体的角速度、加速度），一种只看视频。33 条的均方根差为 {np.sqrt((d**2).mean()):.1f}°。")
p(f"- 只用 IMU 校正后，物体旋转误差从 **{m(T,'rot_before'):.1f}° 降到 {m(T,'rot_after'):.1f}°**，盒子除外（本来就小，没有改善）。重跑推理后 IMU-HOI++ 的 ObjErr / HOI 从 {ev(o,A)} 变为 {ev(n,A)} cm，变化很小。\n")
p('| 物体 | 条数 | 朝向偏差（IMU） | 朝向偏差（视频） | 旋转误差 现在 → 校正后 | ObjErr / HOI 现在 | ObjErr / HOI 校正后 |\n|---|---|---|---|---|---|---|')
for k in ('mob','bag','monitor','chair','badmin','box'):
    R=[r for r in T if r['obj']==k]; Q=[r['take'] for r in R]; p(f"| {name[k]} | {len(R)} | {rng(R,'psi_imu')} | {rng(R,'psi_video')} | {m(R,'rot_before'):.1f}° → {m(R,'rot_after'):.1f}° | {ev(o,Q)} | {ev(n,Q)} |")
p('\n旋转误差是各条中位数的均值，相对新真值。包、显示器和 badmin_005 的真值朝向取了两种估计的加权平均，校正后的误差会偏小；其余序列的真值朝向只来自视频。所有真值都用了同一个时钟校正。\n')
p('![照片、导出旋转、IMU 校正后](tb100_heading_before_after.jpg)\n')
p('## 逐条数据\n')
p('正的朝向值表示需要绕竖直轴再转这么多度。延迟为正表示物体旋转滞后。mob_001 原来误标成 chair_006，2026-12-25 已改名。“视频”一列：拖把和球拍来自标点（badmin_005 除外），椅子来自椅腿触地点，盒子来自盒子边线，其余来自轮廓。\n')
p('| 序列 | 时长 s | 朝向 IMU ° | 朝向 视频 ° | 延迟 开头 → 结尾 ms | 旋转误差 ° | ObjErr cm | HOI cm |\n|---|---|---|---|---|---|---|---|')
for r in T: p(f"| {r['take']} | {r['dur']:.0f} | {r['psi_imu']:+.1f} | {r['psi_video']:+.1f} ± {r['psi_video_se']:.1f} | {r['lag0']:+.0f} → {r['lag1']:+.0f} | {r['rot_before']:.1f} → {r['rot_after']:.1f} | {r['obj_before']:.1f} → {r['obj_after']:.1f} | {r['hoi_before']:.1f} → {r['hoi_after']:.1f} |".replace('-','−'))
p('\n## 原因\n')
p('- **时钟：** `demo/backend/kinematics/calibration.py:483` 的标称漂移原来是 −2720 ppm，符号反了；用两个设备自己的时钟测得 +2864 ppm。WSL 的计时快约 6.7%，在线拟合每次都被拒绝，所以 33 条全都用了这个错误的标称值。实时显示用的 `0.99728` 是同一个错误。')
p('- **朝向：** 每种物体只标定过一次，标定本身有误差；拖把那次的倾角是 106.8°，已经失效，但仍被使用。')
p('- **漂移：** 同一次标定下，各条之间还会变几度到十几度。Xsens 自己也在漂：拍 6 条显示器序列时相机没有动，它在 Xsens 世界系里的朝向却变了 17°。所以只重做标定不够，需要逐条估计。\n')
p('## 已完成的改动（2026-12-25）\n')
p('1. **时钟常数已改正：** `calibration.py` 第 483 行改为 `nominal_drift_ppm=2864.0`，第 906 行改为 `/ 1.002864`； `demo/backend/sensors/mock_replay.py` 、 `hub.py` 的注释和测试同步。用 33 条原始数据重算，剩余延迟 −23 … +46 ms，不再随时间增长。正在运行的 demo 后端要重启才生效。')
p('2. **校正后的副本** 在 `demo/captures_corrected/` ：43 个输入（含球拍的 center / handle 变体）、43 个 IMU-HOI++ 预测、33 个 IMU-HOI 预测。只有第 7 个 IMU（物体上的 TB100）变了，球拍的 center / handle 变体还有随之变化的初始物体位置；这一步不动人体的 6 个 IMU 和人体动作。同一天下午又在这批副本上换算了人体加速度、改回了接反的左右脚趾，并重跑了两种方法，说明见 `demo/captures_corrected/README.md` 。')
p('3. **朝向校正用同一条规则：** 全部用上表 IMU 一列的数值，盒子也加。盒子不受益，但影响只有 0.6 / 0.3 cm，按真值挑选哪类物体加校正反而不合适。视频一列只用于核对，没有进入模型输入。')
p('4. **引言图** 用校正后的 bag_003 重画了（ `scripts/intro_fig/render_v8.py` ，用的是人体加速度换算之前的预测）。旧图里“38.5 s 判错手”“漂移 68 cm”在校正后不再成立，已换成新的时刻和数字。\n')
p('这一步是录完后用整条数据估计的离线标定，写进论文时要说明。论文表格没有用到这批数据。\n')
p('还没做的两件事：标定倾角过大时直接拒绝（拖把 106.8°，椅子 44.6°，其余 2–7°）；四宫格视频（ `demo/scripts/render_quad_demo.py` ）仍是旧输入的结果。\n')
p('盒子、椅子、拖把的 IMU 值都比视频值高 5° 左右。这可能是 IMU 方法本身的偏差，也可能是相机与人体坐标系没有完全对齐，现有数据分不开，所以没有扣除。\n')
p('## 真值的更新\n')
p(f"- 23 条轮廓法序列用校正后的旋转重解，存为 `*_tb100rotfix_visual_gt.pt`，旧的 `*_tb100rot_*` 保留。与照片的重合度（IoU）均值 {np.mean([r['old_iou'] for r in RS.values()]):.3f} → {np.mean([r['iou'] for r in RS.values()]):.3f}，{sum(r['iou']>r['old_iou'] for r in RS.values())} 条提高。")
p('- 另外 10 条（6 条拖把、4 条球拍）用大模型标点加物理约束求解，存为 `*_vlmphys_visual_gt.pt`，旁边的 `*_vlmphys_visual_audit.jpg` 是叠加总览。这 10 条不是纯视觉结果，请分开统计。')
p(f"- 新增一条约束：IMU 显示物体静止超过 1 秒时，它在房间里只有一个位置。旧真值在静止段有 11.8% 的帧漂移超过 10 cm，最大约 2.4 m。改后，没有参与求解的开头触碰点偏差从平均 {np.mean([r['old_t0'] for r in RS.values()]):.1f} cm 降到 {np.mean([r['t0'] for r in RS.values()]):.1f} cm（23 条）。\n")
p('| IMU-HOI++ 的 ObjErr / HOI（cm） | 全部 33 条 | 23 条轮廓法 | 10 条标点法 |\n|---|---|---|---|')
p(f'| 旧真值 | {ev(old,A)} | {ev(old,S)} | {ev(old,V)} |'); p(f'| 新真值 | {ev(o,A)} | {ev(o,S)} | {ev(o,V)} |'); p(f'| 新真值，输入校正后重跑推理 | {ev(n,A)} | {ev(n,S)} | {ev(n,V)} |\n')
p('## 真值的精度和已知问题\n')
p(f'- **叠加图评分**（由大模型看图评分，不提供任何数值）：10 条标点法每秒抽一帧，{cs(c10)}。23 条轮廓法每条抽 8 帧，{cs(c23)}。椅子和盒子重解后由同一个模型复评，它见过旧版，所以这 10 条不算盲评。“好”指画面内偏差小于约 5 cm，看不出深度误差。')
p(f"- **与开头手掌触碰点的距离**（各物体中位数，没有参与求解）：盒子 9 cm，球拍 10 cm，椅子 12 cm，显示器 17 cm，包和拖把 26 cm。拖把的 6 个触碰点投到照片上都落在杆外，说明触碰点自己也有十几厘米误差。模型用触碰点作初始位置，所以 ObjErr 从第一帧起平均就有 {np.mean([r['t0'] for r in o.values()]):.0f} cm。")
p('- **深度方向最弱。** 单个相机很难定深度，人体与相机的对齐本身也有 10–25 cm 的误差，所以几厘米的 ObjErr 差别不能当作结论。')
p('- **网格与实物不一致。** 椅子：照片量出的腿距是 56 × 38 cm，网格是 52 × 50 cm，chair_004 和 chair_005 的部分静止段因此偏 30 cm 以上。显示器：实物的屏幕比网格多后仰约 9°。用尺子量一下实物、改好网格，真值会直接受益。')
p('- **分割抓错物体的片段**（已逐段看图确认）：'+'；'.join(f"{q} 第 "+'、'.join(f'{a}–{b}' for a,b in s)+' 帧' for q,s in WRONG.items())+f'。一共 {sum(b-a+1 for s in WRONG.values() for a,b in s)} 帧，占 23 条的 1.6%，偏差 15–80 cm。清单在同名 `.json` 的 `wrong_segments` 里，评估时可以剔除。')
p(f'- **位置跳变：** 23 条里有 {nj} 处（{qj} 条序列）在 0.1 秒内跳 30 cm 以上，多数沿视线方向。对平均误差影响小，但用真值算速度或画轨迹时要注意，清单在 `jumps` 里。')
if bad: p('- **评分为差的帧：** '+'；'.join(f"{t} 第 {f} 帧"+(f'（约 {c:.0f} cm）' if c else '') for t,f,c,_ in bad)+'。')
p('\n脚本、标注和参数在 `vlmphys_source/` 。')
(G/'tb100_heading_latency.md').write_text('\n'.join(L)+'\n',encoding='utf-8')
json.dump(dict(date='2026-12-24',model='R_true(t) = Ry(psi) R_export(t + a0 + rel t)',clock_rate_error_s_per_s=P['bag_001']['rel'],tb100_drift_ppm=2864.0,imu_correction=P,takes=T,wrong_segments=WRONG,jumps={q:[x[:2] for x in v] for q,v in JP.items() if tag[q]!='vlmphys'},low_iou_runs=low,ratings=dict(points10=dict(c10),silhouette23=dict(c23),silhouette23_bad=bad)),open(G/'tb100_heading_latency.json','w'),indent=1,ensure_ascii=False)
import sys
if '-q' not in sys.argv: print('\n'.join(L))
print(sum(c10.values()),sum(c23.values()),'rated frames')
