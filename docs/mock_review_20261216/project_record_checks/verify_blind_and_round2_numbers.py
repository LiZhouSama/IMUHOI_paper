"""Verify the numeric claims that are new in (a) the blind control reviews BL1-BL3 and (b) R3's round-2 reply.

Everything is recomputed from the frozen manuscript tables (data taken from verify_reviewer_numbers.py in
the same folder). No project output is read here.
"""
import contextlib
import io
import runpy
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(Path(__file__).with_name("verify_reviewer_numbers.py")))
A, T2, T3, T5, M4, M5, DS = ns["A"], ns["T2"], ns["T3"], ns["T5"], ns["M4"], ns["M5"], ns["DS"]
m = lambda x: float(np.mean(x))

print("== BL1 / BL2: Root reduction vs the best external baseline per dataset (text says 13%-30%)")
ext = np.array([A[k][:, 2] for k in ["TIP*", "TransPose*", "GlobalPose*"]])
best_ext = ext.min(0)
red = 100 * (1 - A["ours"][:, 2] / best_ext)
print("  best external Root:", best_ext, " ours:", A["ours"][:, 2])
print("  reduction (%):", np.round(red, 1), f"-> range {red.min():.1f} .. {red.max():.1f}")
allb = np.vstack([ext, A["IMU-HOI"][:, 2][None], A["frozen"][:, 2][None]]).min(0)
red2 = 100 * (1 - A["ours"][:, 2] / allb)
print("  vs best of ALL other rows incl. both IMU-HOI rows (%):", np.round(red2, 1), f"-> range {red2.min():.1f} .. {red2.max():.1f}")

print("== BL2: Table 2, hosts whose own Obj is lower before the plug-in is attached (PAHOI)")
for h, star, full in [("TIP", "TIP*", "TIP full"), ("TP", "TP*", "TP full"), ("GP", "GP*", "GP full"), ("DIP", "DIP*", "DIP full")]:
    a, b = np.array(T2[star]), np.array(T2[full])
    print(f"  {h:4s} PAHOI Obj host-head {a[4, 0]:.2f} -> plug-in full {b[4, 0]:.2f}  ({'host head lower' if a[4, 0] < b[4, 0] else 'plug-in lower'})")
tp_n, tp_f = np.array(T2["TP noref"]), np.array(T2["TP full"])
print("  TransPose* IMHD2 noref -> full: Obj %.2f -> %.2f, MPJPE %.2f -> %.2f, Root %.2f -> %.2f" % (
    tp_n[1, 0], tp_f[1, 0], tp_n[1, 2], tp_f[1, 2], tp_n[1, 3], tp_f[1, 3]))
on, of = np.array(T2["ours noref"]), np.array(T2["ours full"])
print("  ours, mean MPJPE gain from refinement: %.3f cm" % (m(on[:, 2]) - m(of[:, 2])))
print("  ours, per-dataset Obj change / Root change:", [f"{of[i, 0] - on[i, 0]:+.2f}/{of[i, 3] - on[i, 3]:+.2f}" for i in range(5)])

print("== BL2-W3: Table 4 long-three, reductions relative to frozen IMU-HOI (Obj, HOI)")
oo, no, on_, nn = M4["frozen(old/old)"], M4["new int + old obj"], M4["old int + new obj"], M4["new/new"]
for name, v in [("new int, old obj", no), ("old int, new obj", on_), ("both new", nn)]:
    print(f"  {name:18s} {oo[0] - v[0]:.2f} / {oo[1] - v[1]:.2f}")
print("  interaction on top of the new object module: %.2f / %.2f" % (on_[0] - nn[0], on_[1] - nn[1]))
print("  share of the full reduction from the object swap alone: %.1f%% / %.1f%%" % (
    100 * (oo[0] - on_[0]) / (oo[0] - nn[0]), 100 * (oo[1] - on_[1]) / (oo[1] - nn[1])))

print("== BL2-W3: five-dataset means, Table 5 'w/o object-state mod.' vs full vs frozen IMU-HOI")
t5 = {k: np.array(v) for k, v in T5.items()}
print("  w/o state: %.2f / %.2f   full: %.2f / %.2f   frozen: %.2f / %.2f" % (
    m(t5["w/o state"][:, 0]), m(t5["w/o state"][:, 1]), m(t5["full"][:, 0]), m(t5["full"][:, 1]), m(A["frozen"][:, 0]), m(A["frozen"][:, 1])))
print("  share of the frozen -> full gain already present without the object-state package: %.1f%% / %.1f%%" % (
    100 * (m(A["frozen"][:, 0]) - m(t5["w/o state"][:, 0])) / (m(A["frozen"][:, 0]) - m(t5["full"][:, 0])),
    100 * (m(A["frozen"][:, 1]) - m(t5["w/o state"][:, 1])) / (m(A["frozen"][:, 1]) - m(t5["full"][:, 1]))))
if t5["w/o state"].shape[1] > 2:
    print("  mean of the displayed jitter cells, w/o state: %.3f" % m(t5["w/o state"][:, 2]))
    print("  jitter ratio rule / full: %.2f" % (m(t5["Offset-Latch"][:, 2]) / m(t5["full"][:, 2])))

print("== BL1-W5 / BL2-W3: Table 3 Seg / Evt, rows vs full")
for ds in ["BEHAVE", "PAHOI"]:
    print(f"  {ds}: full {T3[ds]['full'][4:6]}  w/o factorization {T3[ds]['nofac'][4:6]}  w/o pose&coupling {T3[ds]['nopc'][4:6]}")

print("== BL1: jitter unit, mm/frame^2 at 30 fps -> m/s^2")
for v in (12.77,):
    print(f"  {v} mm/frame^2 = {v * 1e-3 * 30 ** 2:.2f} m/s^2")
if t5["full"].shape[1] > 2:
    print("  full model, per-dataset Jit (mm/frame^2):", t5["full"][:, 2], "-> m/s^2:", np.round(t5["full"][:, 2] * 0.9, 2))

print("== BL2-W4: start-up share of a median clip (60 frames at 30 fps)")
for ds, med in [("OMOMO", 5.7), ("PAHOI", 6.6)]:
    print(f"  {ds}: 60 / ({med} s x 30) = {100 * 60 / (med * 30):.0f}%")
print("  first output waits 70 frames = %.2f s" % (70 / 30))

print("== BL1-W7: leaky integrator, share of a correction left after t seconds (tau = 5 s)")
print("  5 s: %.1f%%   10 s: %.1f%%" % (100 * np.exp(-1), 100 * np.exp(-2)))

print("== BL1-W4: bound on the IMHD2 motion prevalence implied by M-F1 = 70.2 and J-Acc = 82.2")
print("  F1_m >= rho - (1 - J)  ->  rho <= %.3f" % (0.702 + (1 - 0.822)))

print("== R3 round 2")
fro, our = A["frozen"], A["ours"]
f2o, f2h = fro[:, 0].copy(), fro[:, 1].copy()
o2o, o2h = our[:, 0].copy(), our[:, 1].copy()
f2o[2], f2h[2], o2o[2], o2h[2] = 38.21, 34.33, 25.19, 20.56  # BEHAVE, unseen-subject split (Table 6)
print("  editor observation B1, substitution (illustration): %.1f%% / %.1f%%" % (100 * (1 - m(o2o) / m(f2o)), 100 * (1 - m(o2h) / m(f2h))))
print("  BEHAVE main split: baseline ratio %.2f / %.2f ; ours +%.0f%% / +%.0f%%" % (
    fro[2, 0] / 38.21, fro[2, 1] / 34.33, 100 * (25.19 / our[2, 0] - 1), 100 * (20.56 / our[2, 1] - 1)))
g_o, g_h = fro[:, 0] - our[:, 0], fro[:, 1] - our[:, 1]
print("  BEHAVE share of the summed gain: Obj %.1f%%  HOI %.1f%%" % (100 * g_o[2] / g_o.sum(), 100 * g_h[2] / g_h.sum()))
rule = t5["Offset-Latch"]
hyb = np.array(ns["T4"]["new int + old obj"]) if np.array(ns["T4"]["new int + old obj"]).shape[0] == 5 else None
print("  macro reduction vs the rule: %.1f%% / %.1f%%" % (100 * (1 - m(our[:, 0]) / m(rule[:, 0])), 100 * (1 - m(our[:, 1]) / m(rule[:, 1]))))
best_o = np.array([12.63, 40.05, 39.48, 29.28, 8.92])
best_h = np.array([12.30, 30.27, 43.40, 23.96, 9.92])
print("  rule row (Obj):", rule[:, 0], " (HOI):", rule[:, 1])
print("  best non-proposed reference per dataset: Obj", np.round(100 * (1 - our[:, 0] / best_o)), " HOI", np.round(100 * (1 - our[:, 1] / best_h)),
      " macro %.1f%% / %.1f%%" % (100 * (1 - m(our[:, 0]) / m(best_o)), 100 * (1 - m(our[:, 1]) / m(best_h))))
sw_o = np.array([T3[d]["imuhoi"][6] for d in DS])
sw_h = np.array([T3[d]["imuhoi"][7] for d in DS])
print("  object swap alone, five datasets: %.1f%% / %.1f%% of the gain; interaction module worth %.2f / %.2f cm" % (
    100 * (m(fro[:, 0]) - m(sw_o)) / (m(fro[:, 0]) - m(our[:, 0])), 100 * (m(fro[:, 1]) - m(sw_h)) / (m(fro[:, 1]) - m(our[:, 1])),
    m(sw_o) - m(our[:, 0]), m(sw_h) - m(our[:, 1])))
spread = [max(T3[d][k][7] for k in ("imuhoi", "nopc", "nofac", "full")) - min(T3[d][k][7] for k in ("imuhoi", "nopc", "nofac", "full")) for d in DS]
print("  HOI spread across the four contact variants per dataset:", np.round(spread, 2))
print("  PAHOI: contacts L/R-F1 old", T3["PAHOI"]["imuhoi"][:2], "new", T3["PAHOI"]["full"][:2], "; new tracker Obj old/new contacts",
      T3["PAHOI"]["imuhoi"][6], T3["PAHOI"]["full"][6], "; frozen predecessor", fro[4, :2], "; rule", rule[4, :2])
print("  lookahead bound: Seg/Evt gain of 'w/o pose & coupling' over IMU-HOI contacts as a share of the full gain: %.0f%% / %.0f%%" % tuple(
    100 * (np.mean([T3[d]["nopc"][i] for d in DS]) - np.mean([T3[d]["imuhoi"][i] for d in DS])) /
    (np.mean([T3[d]["full"][i] for d in DS]) - np.mean([T3[d]["imuhoi"][i] for d in DS])) for i in (4, 5)))
print("  unseen-O vs unseen-S (ours): +%.2f cm (+%.0f%%) Obj, +%.2f cm (+%.0f%%) HOI" % (14.18 - 12.19, 100 * (14.18 / 12.19 - 1), 13.44 - 10.14, 100 * (13.44 / 10.14 - 1)))

print("== BL3 (blind Claude control)")
gp, ours_f, ours_n = np.array(T2["GP full"]), np.array(T2["ours full"]), np.array(T2["ours noref"])
gps = np.array(T2["GP*"])
print("  Table 2 MPJPE, GlobalPose* host vs ours (full):", gps[:, 2], ours_f[:, 2], "-> GlobalPose* lower on", int((gps[:, 2] < ours_f[:, 2]).sum()), "of 5")
print("  refinement on our backbone: dMPJPE per dataset", np.round(ours_n[:, 2] - ours_f[:, 2], 2), " mean %.2f -> %.2f" % (m(ours_n[:, 2]), m(ours_f[:, 2])))
mx = 0.0
for h in ["DIP", "TIP", "TP", "GP", "ours"]:
    a, b = np.array(T2[f"{h} noref"]), np.array(T2[f"{h} full"])
    mx = max(mx, float(np.nanmax(np.abs(a[:, 1] - b[:, 1]))))
print("  largest |dHOI| from refinement anywhere in Table 2: %.2f cm" % mx)
print("  Root gain from refinement on the three long sets (%):", np.round(100 * (1 - ours_f[1:4, 3] / ours_n[1:4, 3]), 1))
print("  largest MPJPE gain (DIP host):", np.round(np.nanmax(np.array(T2["DIP noref"])[:, 2] - np.array(T2["DIP full"])[:, 2]), 2))
print("  baselines Obj, BEHAVE:", {k: A[k][2, 0] for k in ["TIP*", "TransPose*", "GlobalPose*", "IMU-HOI"]}, " DIP*:", np.array(T2["DIP*"])[2, 0])
print("  baselines Obj, PAHOI :", {k: A[k][4, 0] for k in ["TIP*", "TransPose*", "GlobalPose*", "IMU-HOI"]}, " DIP*:", np.array(T2["DIP*"])[4, 0])
names = ["L-F1", "R-F1", "M-F1", "J-Acc", "Seg", "Evt", "Obj", "HOI"]
for ds in ["IMHD2", "PAHOI", "OMOMO"]:
    f, nf = T3[ds]["full"], T3[ds]["nofac"]
    bt = [n for i, n in enumerate(names) if (nf[i] >= f[i] if i < 6 else nf[i] <= f[i])]
    print(f"  w/o factorization better or tied than full on {ds}: {len(bt)} of 8 {bt}")
mean3 = {k: np.mean([T3[d][k] for d in DS], axis=0) for k in ("nofac", "full")}
print("  mean (full - w/o factorization) on L-F1, R-F1, M-F1, J-Acc:", np.round(mean3["full"][:4] - mean3["nofac"][:4], 2))
print("  Seg / Evt of the full model on the long sets:", [(d, T3[d]["full"][4], T3[d]["full"][5]) for d in ("IMHD2", "BEHAVE", "HODome")])
print("  BEHAVE Seg/Evt drop: w/o factorization %.1f / %.1f ; w/o pose&coupling %.1f / %.1f" % (
    T3["BEHAVE"]["nofac"][4] - T3["BEHAVE"]["full"][4], T3["BEHAVE"]["nofac"][5] - T3["BEHAVE"]["full"][5],
    T3["BEHAVE"]["nopc"][4] - T3["BEHAVE"]["full"][4], T3["BEHAVE"]["nopc"][5] - T3["BEHAVE"]["full"][5]))
S, J = ns["S"], ns["J"]
print("  Table 7 (cols Obj, HOI, MPJPE, MPJRE, Root): joint worse on MPJPE for", int((J[:, 2] > S[:, 2]).sum()), "of 5 datasets; single MPJPE mean %.3f" % S[:, 2].mean())
print("  Table 7 OMOMO Root %.2f -> %.2f ; BEHAVE HOI %.2f -> %.2f" % (S[0, 4], J[0, 4], S[2, 1], J[2, 1]))
print("  BEHAVE relative Obj gain: main split %.1f%% ; unseen-subject split %.1f%%" % (100 * (1 - 21.37 / 86.75), 100 * (1 - 25.19 / 38.21)))
print("  cost of each removal, five-dataset mean Obj: w/o state %.2f, w/o fusion %.2f" % (m(t5["w/o state"][:, 0]) - m(t5["full"][:, 0]), m(t5["w/o fusion"][:, 0]) - m(t5["full"][:, 0])))
l3 = slice(1, 4)
print("  long-three: w/o state %.2f/%.2f, w/o fusion %.2f/%.2f, full %.2f/%.2f ; share of (44.00 -> full) present without each: %.0f%% / %.0f%%" % (
    m(t5["w/o state"][l3, 0]), m(t5["w/o state"][l3, 1]), m(t5["w/o fusion"][l3, 0]), m(t5["w/o fusion"][l3, 1]), m(t5["full"][l3, 0]), m(t5["full"][l3, 1]),
    100 * (44.00 - m(t5["w/o state"][l3, 0])) / (44.00 - m(t5["full"][l3, 0])), 100 * (44.00 - m(t5["w/o fusion"][l3, 0])) / (44.00 - m(t5["full"][l3, 0]))))
print("  conference Table 2 (checked in packet/prior_cvpr text): GlobalPose* OMOMO 39.31/40.35/10.80, IMHD2 103.27/108.33/58.36, BEHAVE 42.38/45.47/16.05")
print("  journal Table 1 GlobalPose*:", [tuple(A["GlobalPose*"][i]) for i in range(3)])
