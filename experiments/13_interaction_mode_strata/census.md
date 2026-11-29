# B4 交互分层：五个测试集的 GT 统计

由 `scripts/b4_modes/summarize_partition.py` 从 `partition/` 生成。帧数只计在线评测打分的帧（每条序列前 T−10 帧）。

## 测试集概况

| 数据集 | 序列 | 打分帧 | 中位长度 (s) | 物体种类 | 自带动作标签 |
|---|---|---|---|---|---|
| OMOMO | 1173 | 196385 | 5.7 | 15 | 无（只有物体名） |
| IMHD | 15 | 25243 | 60.7 | 4 | 序列名里的动作（13 种） |
| BEHAVE | 59 | 86094 | 47.5 | 17 | 序列名后缀（hand/lift/move/sit/lean/hug/play） |
| HODOME | 36 | 64410 | 59.7 | 17 | 无（只有物体名） |
| PAHOI | 113 | 22599 | 6.6 | 33 | `action` 字段（grab/hold/support/push）+ 物体重量 |

## 帧类型（占打分帧的 %，括号内为含该类的序列数）

| 帧类型 | OMOMO | IMHD | BEHAVE | HODOME | PAHOI |
|---|---|---|---|---|---|
| static_pre | 8.4 (807) | 0.1 (2) | 14.9 (36) | 11.8 (36) | 20.6 (111) |
| static_post | 14.6 (998) | 1.5 (2) | 15.5 (45) | 14.4 (20) | 16.3 (112) |
| nohand_move | 7.2 (1083) | 2.4 (15) | 7.0 (53) | 0.8 (34) | 4.9 (101) |
| left | 14.1 (543) | 30.5 (10) | 15.1 (54) | 7.1 (29) | 15.9 (51) |
| right | 17.7 (594) | 18.7 (9) | 16.2 (52) | 18.0 (33) | 12.6 (56) |
| both | 38.0 (684) | 46.8 (10) | 31.3 (51) | 47.8 (35) | 29.6 (66) |

## 运动方式（占打分帧的 % / 段数 / 序列数）

| 运动方式 | OMOMO | IMHD | BEHAVE | HODOME | PAHOI |
|---|---|---|---|---|---|
| static | 23.0 / 0 / 1038 | 1.6 / 0 / 3 | 30.4 / 0 / 56 | 26.3 / 0 / 36 | 36.9 / 0 / 113 |
| lift_carry | 43.7 / 676 / 674 | 39.8 / 12 / 7 | 46.8 / 94 / 37 | 62.9 / 41 / 27 | 51.4 / 97 / 97 |
| swing | 0.2 / 3 / 3 | 52.8 / 10 / 9 | — | 2.6 / 1 / 1 | — |
| push_drag | 10.1 / 214 / 195 | — | 7.9 / 52 / 17 | — | 4.6 / 9 / 9 |
| tilted_drag | 15.7 / 224 / 217 | — | 3.9 / 15 / 8 | 6.6 / 17 / 9 | 1.6 / 2 / 2 |
| pivot | 0.0 / 1 / 1 | — | 0.3 / 3 / 2 | 0.2 / 2 / 2 | — |
| rotate | 0.1 / 4 / 4 | — | 0.5 / 4 / 4 | — | — |
| roll_ball | — | — | 1.1 / 6 / 3 | — | 0.5 / 1 / 1 |
| touch | — | — | 0.8 / 10 / 7 | 0.7 / 6 / 5 | — |
| sit_ride | — | 3.4 / 2 / 1 | 2.6 / 31 / 7 | — | — |
| foot | 4.4 / 277 / 118 | — | 2.0 / 47 / 14 | 0.1 / 1 / 1 | 0.1 / 2 / 2 |
| body_carry | 0.0 / 1 / 1 | — | 1.0 / 12 / 2 | — | 2.1 / 4 / 4 |
| boundary | 2.0 / 1425 / 986 | 0.3 / 23 / 15 | 1.2 / 231 / 51 | 0.4 / 74 / 32 | 2.6 / 136 / 95 |
| hand_unlabelled | 0.3 / 15 / 15 | 0.1 / 1 / 1 | 0.3 / 8 / 7 | 0.3 / 6 / 4 | 0.1 / 1 / 1 |
| free_or_noise | 0.5 / 27 / 20 | 2.0 / 6 / 1 | 1.4 / 12 / 9 | 0.1 / 2 / 1 | 0.0 / 1 / 1 |

子类（段数）：

- OMOMO：lift_carry/carry 376，lift_carry/lift_inplace 300，push_drag/lateral 21，push_drag/pull 86，push_drag/push 107，tilted_drag/lateral 74，tilted_drag/pull 125，tilted_drag/push 25
- IMHD：lift_carry/carry 11，lift_carry/lift_inplace 1
- BEHAVE：lift_carry/carry 67，lift_carry/lift_inplace 27，push_drag/lateral 20，push_drag/pull 17，push_drag/push 15，tilted_drag/lateral 6，tilted_drag/pull 4，tilted_drag/push 5
- HODOME：lift_carry/carry 35，lift_carry/lift_inplace 6，tilted_drag/lateral 9，tilted_drag/pull 5，tilted_drag/push 3
- PAHOI：lift_carry/carry 69，lift_carry/lift_inplace 28，push_drag/push 9，tilted_drag/push 2

## 各运动方式由哪些物体/动作构成（打分帧数，前 4 项）

### OMOMO

| 运动方式 | 物体 / 动作标签（帧数） |
|---|---|
| lift_carry | mop 8542，vacuum 8203，monitor 7818，woodchair 7783 |
| swing | tripod 252，whitechair 108 |
| push_drag | largebox 2672，suitcase 2625，smalltable 2437，plasticbox 2394 |
| tilted_drag | tripod 4731，mop 4670，vacuum 3316，clothesstand 3294 |
| pivot | clothesstand 36 |
| rotate | monitor 104，clothesstand 65 |
| foot | woodchair（无手） 1327，smallbox（无手） 1256，suitcase（无手） 1110，whitechair（无手） 1089 |
| body_carry | mop（无手） 1 |
| boundary | smallbox（无手） 371，suitcase（无手） 358，tripod（无手） 349，plasticbox（无手） 344 |
| hand_unlabelled | smalltable（无手） 189，woodchair（无手） 138，mop（无手） 80，plasticbox（无手） 57 |
| free_or_noise | largebox（无手） 190，largetable（无手） 159，smallbox（无手） 120，suitcase（无手） 114 |

### IMHD

| 运动方式 | 物体 / 动作标签（帧数） |
|---|---|
| lift_carry | bat:bat_holdhead_hit 1850，bat:bat_rub 1811，suitcase:suitcase_lefthand_carry 1787，suitcase:suitcase_twohands_carry 1781 |
| swing | bat:bat_lefthand_swing 2482，bat:bat_twoends_rotate 1860，bat:bat_holdhead_hit 1816，bat:bat_righthand_swing2 1813 |
| sit_ride | chair:freestyle3 862 |
| boundary | bat:bat_pickup_putdown（无手） 51，bat:bat_lefthand_swing（无手） 7，bat:bat_holdhead_hit（无手） 2，suitcase:suitcase_twohands_carry（无手） 2 |
| hand_unlabelled | bat:bat_lefthand_swing（无手） 31 |
| free_or_noise | bat:bat_pickup_putdown（无手） 508 |

### BEHAVE

| 运动方式 | 物体 / 动作标签（帧数） |
|---|---|
| lift_carry | boxmedium 3420，chairwood:lift 2911，toolbox 2629，suitcase:lift 2549 |
| push_drag | chairblack:hand 2298，chairwood:hand 1110，stool:move 1057，tablesquare:move 701 |
| tilted_drag | tablesmall:move 917，suitcase:move 879，tablesmall:hand 596，chairblack 402 |
| pivot | tablesmall:move 164，chairwood:lift 74 |
| rotate | monitor:sit 178，monitor 171，tablesmall:lean 48 |
| roll_ball | yogaball 575，yogaball:play 334 |
| touch | chairwood:sit 337，monitor 131，tablesquare:move 67，chairwood:lift 51 |
| sit_ride | yogaball:sit 771，yogaball（无手） 627，stool:sit 329，stool 170 |
| foot | yogaball:sit（无手） 344，stool:move（无手） 297，boxlarge:hand（无手） 169，trashbin（无手） 159 |
| body_carry | backpack（无手） 852，backpack:hug（无手） 31 |
| boundary | chairwood:lift（无手） 124，chairblack:hand（无手） 105，backpack（无手） 71，chairwood:sit（无手） 68 |
| hand_unlabelled | tablesmall:lean（无手） 49，boxlong（无手） 39，monitor（无手） 39，stool:move（无手） 31 |
| free_or_noise | suitcase:hand（无手） 642，yogaball（无手） 307，backpack（无手） 76，yogaball:sit（无手） 58 |

### HODOME

| 运动方式 | 物体 / 动作标签（帧数） |
|---|---|
| lift_carry | keyboard 6551，pillow 4949，flower 4873，box 4504 |
| swing | baseball 1678 |
| tilted_drag | trolleycase 2142，desk 981，table 665，smallsofa 383 |
| pivot | smallsofa 60，desk 51 |
| touch | table 201，smallsofa 124，talltable 57，desk 56 |
| foot | trolleycase（无手） 33 |
| boundary | desk（无手） 30，case（无手） 29，pan（无手） 28，smallsofa（无手） 25 |
| hand_unlabelled | pan（无手） 122，bigsofa（无手） 45，desk（无手） 18，table（无手） 17 |
| free_or_noise | desk（无手） 40 |

### PAHOI

| 运动方式 | 物体 / 动作标签（帧数） |
|---|---|
| lift_carry | brick:grab 737，empty small bottle:grab 715，jar:grab 673，storage battery:grab 627 |
| push_drag | water dispenser:push 435，bucket:push 197，milkbox:hold 145，empty large box:hold 101 |
| tilted_drag | large box:hold 245，balloon:support 127 |
| roll_ball | yoga ball:hold 109 |
| foot | empty big bottle:grab（无手） 10，balloon:grab（无手） 2 |
| body_carry | calibration board:hold（无手） 301，calibration board:grab（无手） 164，big pot:hold（无手） 1 |
| boundary | thin book:grab（无手） 73，thermos:support（无手） 48，cup noodles:support（无手） 47，badminton tube:grab（无手） 42 |
| hand_unlabelled | empty storage box:hold（无手） 30 |
| free_or_noise | big balloon:hold（无手） 7 |

## 无手移动帧的来源（占该数据集 nohand_move 帧的 %）

| 来源 | OMOMO | IMHD | BEHAVE | HODOME | PAHOI |
|---|---|---|---|---|---|
| gt_artifact | — | — | — | — | — |
| foot | 61.0 | — | 28.9 | 6.4 | 1.1 |
| body_carry | 0.0 | — | 14.6 | — | 42.1 |
| sit_ride | — | — | 15.2 | — | — |
| boundary | 27.5 | 11.7 | 17.7 | 45.5 | 53.5 |
| hand_unlabelled | 4.0 | 5.1 | 3.6 | 39.3 | 2.7 |
| free_or_noise | 7.5 | 83.2 | 19.9 | 7.8 | 0.6 |
| hand-segment gap | 0.0 | — | 0.1 | 1.0 | — |

hand-segment gap = 手接触段内 ≤5 帧的间隙帧（帧类型是 nohand_move，运动方式随所在的手接触段）。

## 可报告的分层（≥ 5 条序列且 ≥ 500 打分帧记 ✓，否则给出帧数/序列数）

| 分层 | OMOMO | IMHD | BEHAVE | HODOME | PAHOI |
|---|---|---|---|---|---|
| 帧类型 static_pre | ✓ | 33 f / 2 seq | ✓ | ✓ | ✓ |
| 帧类型 static_post | ✓ | 376 f / 2 seq | ✓ | ✓ | ✓ |
| 帧类型 nohand_move | ✓ | ✓ | ✓ | ✓ | ✓ |
| 帧类型 left | ✓ | ✓ | ✓ | ✓ | ✓ |
| 帧类型 right | ✓ | ✓ | ✓ | ✓ | ✓ |
| 帧类型 both | ✓ | ✓ | ✓ | ✓ | ✓ |
| 运动方式 lift_carry | ✓ | ✓ | ✓ | ✓ | ✓ |
| 运动方式 swing | 360 f / 3 seq | ✓ | — | 1678 f / 1 seq | — |
| 运动方式 push_drag | ✓ | — | ✓ | — | ✓ |
| 运动方式 tilted_drag | ✓ | — | ✓ | ✓ | 372 f / 2 seq |
| 运动方式 sit_ride | — | 862 f / 1 seq | ✓ | — | — |
| 运动方式 foot | ✓ | — | ✓ | 33 f / 1 seq | 12 f / 2 seq |
| 运动方式 body_carry | 1 f / 1 seq | — | 883 f / 2 seq | — | 466 f / 4 seq |
| 运动方式 gt_artifact | — | — | — | — | — |

