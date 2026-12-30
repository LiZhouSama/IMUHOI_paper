"""Verify the numeric claims of reviewer R3 against the frozen manuscript tables.

Table data are taken from verify_reviewer_numbers.py (same folder); conference values were read from
packet/prior_cvpr (Table 1 and Table 2 of the CVPR paper, checked on the rendered page).
"""
import contextlib
import io
import runpy
from pathlib import Path

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(Path(__file__).with_name("verify_reviewer_numbers.py")))
A, T3, M4, M5, arr, DS = ns["A"], ns["T3"], ns["M4"], ns["M5"], ns["arr"], ns["DS"]


def pct(new, old):
    return 100.0 * (new / old - 1.0)


print("== Sec. 2 / W1(a): OMOMO, conference Table 2 vs journal Table 1 (Obj / HOI / Root)")
cvpr = {"IMU-HOI": (11.31, 17.44, 11.07), "GlobalPose*": (39.31, 40.35, 10.80), "TransPose*": (32.09, 40.43, 19.36)}
for k, c in cvpr.items():
    j = A[k][0]
    print(f"  {k:12s} CVPR {c}  journal {tuple(j)}  Obj change {pct(j[0], c[0]):+.1f}%")
print(f"  frozen-HP OMOMO Root {A['frozen'][0, 2]} vs published 11.07: {pct(A['frozen'][0, 2], 11.07):+.1f}%")
print(f"  margin over GlobalPose*: CVPR {39.31 / 11.31:.2f}x, journal {A['GlobalPose*'][0, 0] / A['IMU-HOI'][0, 0]:.2f}x")
print(f"  ours 10.63 vs published 11.31: {pct(10.63, 11.31):+.1f}% ; vs journal 17.17: {pct(10.63, 17.17):+.1f}%")
print(f"  DIP* OMOMO Obj: CVPR Table 1 25.84 -> journal Table 2 {arr('DIP*')[0, 0]}")
pahoi = {"DIP*": arr("DIP*")[4, 0], "TIP*": A["TIP*"][4, 0], "TransPose*": A["TransPose*"][4, 0], "GlobalPose*": A["GlobalPose*"][4, 0]}
print("  PAHOI Obj: IMU-HOI", A["IMU-HOI"][4, 0], " baselines", pahoi, " -> IMU-HOI loses to", sum(v < A["IMU-HOI"][4, 0] for v in pahoi.values()), "of 4")

print("== W1(b)/(c)")
print(f"  BEHAVE: new int + conference obj 62.68/67.62 vs Offset-Latch rule {M5['Offset-Latch'][2, :2]} -> ratio {62.68 / M5['Offset-Latch'][2, 0]:.2f}x Obj, {67.62 / M5['Offset-Latch'][2, 1]:.2f}x HOI")
print("  IMHD2 Root: IMU-HOI", A["IMU-HOI"][1, 2], " frozen", A["frozen"][1, 2])
print("  per-dataset Obj reduction vs frozen HP (%):", np.round(100 * (1 - A["ours"][:, 0] / A["frozen"][:, 0]), 1))

print("== W2 contribution 1")
keys = ["imuhoi", "nopc", "nofac", "full"]
mean3 = {k: np.mean([T3[ds][k] for ds in T3], axis=0) for k in keys}
print("  (iii) Seg/Evt gain imuhoi -> w/o pose&coupling:", np.round(mean3["nopc"][4:6] - mean3["imuhoi"][4:6], 1),
      " of total", np.round(mean3["full"][4:6] - mean3["imuhoi"][4:6], 1))
names = ["L-F1", "R-F1", "M-F1", "J-Acc", "Seg", "Evt", "Obj", "HOI"]
for ds in ["IMHD2", "PAHOI"]:
    ranks = {}
    for i, n in enumerate(names):
        vals = [T3[ds][k][i] for k in keys]
        full = T3[ds]["full"][i]
        better = sum(v > full for v in vals) if i < 6 else sum(v < full for v in vals)
        ranks[n] = better + 1
    print(f"  (iv) {ds}: rank of the full model among 4 rows (1 = best, ties share the better rank):", ranks)
for ds in ["BEHAVE", "PAHOI"]:
    f = T3[ds]["full"]
    print(f"  (v) {ds}: Seg nofac {T3[ds]['nofac'][4] - f[4]:+.1f} nopc {T3[ds]['nopc'][4] - f[4]:+.1f} | Evt nofac {T3[ds]['nofac'][5] - f[5]:+.1f} nopc {T3[ds]['nopc'][5] - f[5]:+.1f}")
print(f"  (vi) mean Obj imuhoi-contact -> full: {pct(mean3['full'][6], mean3['imuhoi'][6]):+.1f}%  HOI {pct(mean3['full'][7], mean3['imuhoi'][7]):+.1f}%")
for ds in ["OMOMO", "HODome", "PAHOI"]:
    f, b = T3[ds]["full"], T3[ds]["imuhoi"]
    print(f"       {ds}: dObj {f[6] - b[6]:+.2f} dHOI {f[7] - b[7]:+.2f} dSeg {f[4] - b[4]:+.1f}")

print("== W2 contribution 2 / interaction")
print("  long-three Obj: w/o state", np.round(M5["w/o state"][1:4, 0].mean(), 2), " w/o fusion", np.round(M5["w/o fusion"][1:4, 0].mean(), 2),
      " full", np.round(M5["full"][1:4, 0].mean(), 2), " new int + old obj", np.round(M4["new int + old obj"], 2))
oo, no, on, nn = M4["frozen(old/old)"], M4["new int + old obj"], M4["old int + new obj"], M4["new/new"]
print("  value of the new interaction module: with old obj", np.round(100 * (1 - no / oo), 1), "%  with new obj", np.round(100 * (1 - nn / on), 1), "% (Obj, HOI)")

print("== W4")
print("  BEHAVE Obj with GT root (DIP* host, full):", arr("DIP full")[2, 0], " ours", arr("ours full")[2, 0], " MPJPE", arr("DIP full")[2, 2], "vs", arr("ours full")[2, 2])
hoi = {h: arr(f"{h} full")[1:4, 1] for h in ["DIP", "TIP", "TP", "GP", "ours"]}
print("  HOI on the long three, every host (full):", {k: list(v) for k, v in hoi.items()})
print("  HOI on the long three, Table 3 rows:", {k: [T3[d][k][7] for d in ["IMHD2", "BEHAVE", "HODome"]] for k in keys})
print("  Seg/Evt of the full model on the long three:", [(T3[d]["full"][4], T3[d]["full"][5]) for d in ["IMHD2", "BEHAVE", "HODome"]])
print(f"  Fig. 7 arithmetic (reading 18 cm @38 s, 32.8 cm @63.7 s): mean over the last segment = {(32.8 * 63.7 - 18 * 38) / (63.7 - 38):.1f} cm")
fig8 = {"OMOMO": 12.1, "IMHD2": 17.3, "BEHAVE": 16.5, "HODome": 21.8, "PAHOI": 7.0}
print("  Fig. 8 example below the dataset mean:", {d: bool(fig8[d] < A["ours"][i, 0]) for i, d in enumerate(DS)})

print("== W5 refinement on the authors' backbone (noref - full)")
g = arr("ours noref") - arr("ours full")
print("  Root gain:", np.round(g[:, 3], 2), " relative % of noref:", np.round(100 * g[:, 3] / arr("ours noref")[:, 3], 1))
print("  MPJPE gain:", np.round(g[:, 2], 2), " HOI gain:", np.round(g[:, 1], 2))
print("  TransPose* IMHD2 (noref -> full): Obj %.2f -> %.2f, MPJPE %.2f -> %.2f, Root %.2f -> %.2f" % (
    arr("TP noref")[1, 0], arr("TP full")[1, 0], arr("TP noref")[1, 2], arr("TP full")[1, 2], arr("TP noref")[1, 3], arr("TP full")[1, 3]))
print("  Table 6 BEHAVE unseen-subject Root: frozen 17.19 vs ours 17.73")

print("== Minor")
ext = np.stack([A[k][:, 2] for k in ["TIP*", "TransPose*", "GlobalPose*"]]).min(0)
print("  Root reduction vs best external (%):", np.round(100 * (1 - A["ours"][:, 2] / ext), 1), " vs IMU-HOI on PAHOI: %.1f%%" % (100 * (1 - 5.42 / 6.23)))
print("  constant-positive F1 = 0.702 -> prevalence", round(0.702 / (2 - 0.702), 3))
single = np.array([(10.63, 8.58, 2.68, 4.06, 5.16), (31.71, 16.22, 4.24, 6.39, 21.09), (21.37, 16.61, 3.58, 6.20, 16.30), (24.24, 16.66, 3.56, 5.75, 20.03), (8.43, 6.91, 1.96, 2.69, 5.42)])
joint = np.array([(10.68, 8.82, 2.80, 4.18, 5.66), (28.01, 15.67, 3.45, 5.83, 18.08), (21.22, 17.40, 3.64, 6.31, 16.51), (20.35, 15.95, 3.61, 5.92, 17.06), (7.33, 6.23, 2.02, 2.79, 5.00)])
print("  Table 7: joint worse than single (per dataset, Obj/HOI/MPJPE/MPJRE/Root):", (joint > single).tolist())
print("  Table 7 means single", np.round(single.mean(0), 2), " joint", np.round(joint.mean(0), 2))
print(f"  OMOMO Root {pct(5.66, 5.16):+.1f}%  BEHAVE HOI {pct(17.40, 16.61):+.1f}%")
print("  Q8: IMU-only (Table 5) / GlobalPose* (Table 1) Obj on the long three:", np.round(M5["IMU-only"][1:4, 0] / A["GlobalPose*"][1:4, 0], 2))
print("  Table 1 OMOMO Root: IMU-HOI", A["IMU-HOI"][0, 2], " GlobalPose*", A["GlobalPose*"][0, 2])
