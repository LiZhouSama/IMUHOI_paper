"""Verify numeric claims made by reviewers R1/R2 against the frozen manuscript tables."""
import numpy as np

DS = ["OMOMO", "IMHD2", "BEHAVE", "HODome", "PAHOI"]
# Table 1: Obj, HOI, Root per dataset
T1 = {
    "TIP*":        [(34.64, 35.81, 11.38), (354.20, 337.25, 55.54), (126.25, 134.08, 27.28), (198.22, 206.24, 28.00), (15.01, 17.74, 7.27)],
    "TransPose*":  [(26.24, 33.15, 15.28), (324.84, 325.78, 29.94), (84.91, 100.96, 23.92), (169.37, 178.94, 33.05), (11.84, 21.92, 15.16)],
    "GlobalPose*": [(18.91, 20.51, 7.17), (270.24, 262.96, 43.12), (83.90, 97.58, 20.84), (116.14, 128.71, 23.69), (8.29, 11.72, 6.65)],
    "IMU-HOI":     [(17.17, 14.64, 7.17), (83.42, 37.94, 65.84), (95.30, 79.60, 26.67), (81.43, 59.12, 39.31), (19.71, 21.56, 6.23)],
    "frozen":      [(17.53, 14.61, 6.56), (46.44, 38.55, 22.42), (86.75, 75.21, 16.71), (66.64, 56.68, 21.35), (19.70, 22.15, 6.75)],
    "ours":        [(10.63, 8.58, 5.16), (31.71, 16.22, 21.09), (21.37, 16.61, 16.30), (24.24, 16.66, 20.03), (8.43, 6.91, 5.42)],
}
A = {k: np.array(v) for k, v in T1.items()}
print("== Table 1 macro means (Obj, HOI, Root)")
for k, v in A.items():
    print(f"  {k:12s}", np.round(v.mean(0), 3))
for ref in ["IMU-HOI", "frozen"]:
    m_ref, m_our = A[ref].mean(0), A["ours"].mean(0)
    print(f"  reduction of macro means vs {ref}: Obj {100*(1-m_our[0]/m_ref[0]):.2f}%  HOI {100*(1-m_our[1]/m_ref[1]):.2f}%")
    per = 100 * (1 - A["ours"] / A[ref])
    print(f"  mean of per-dataset reductions vs {ref}: Obj {per[:,0].mean():.2f}%  HOI {per[:,1].mean():.2f}%   per-dataset Obj {np.round(per[:,0],1)} HOI {np.round(per[:,1],1)}")
d = A["IMU-HOI"][:, 0] - A["ours"][:, 0]
print("  abs Obj improvement per dataset vs IMU-HOI:", np.round(d, 2), " share of long three:", round(100 * d[1:4].sum() / d.sum(), 1), "%")
d = A["frozen"][:, 0] - A["ours"][:, 0]
print("  abs Obj improvement per dataset vs frozen :", np.round(d, 2), " share of long three:", round(100 * d[1:4].sum() / d.sum(), 1), "%")

print("== Root: ours vs strongest external starred host / vs every other row")
ext = np.stack([A[k][:, 2] for k in ["TIP*", "TransPose*", "GlobalPose*"]])
best_ext = ext.min(0)
print("  best external Root:", best_ext, " reduction %:", np.round(100 * (1 - A["ours"][:, 2] / best_ext), 1))
allb = np.stack([A[k][:, 2] for k in ["TIP*", "TransPose*", "GlobalPose*", "IMU-HOI", "frozen"]])
print("  best of all other rows:", allb.min(0), " reduction %:", np.round(100 * (1 - A["ours"][:, 2] / allb.min(0)), 1))
print("  vs frozen only %:", np.round(100 * (1 - A["ours"][:, 2] / A["frozen"][:, 2]), 1))
print("  vs IMU-HOI only %:", np.round(100 * (1 - A["ours"][:, 2] / A["IMU-HOI"][:, 2]), 1))

# Table 2 (Obj, HOI, MPJPE, Root); None = '--'
T2 = {
    "DIP*":            [(66.63, 68.61, 3.94, None), (301.83, 297.66, 6.56, None), (88.10, 95.99, 3.96, None), (162.36, 171.92, 7.82, None), (25.99, 30.39, 3.09, None)],
    "DIP noref":       [(11.72, 10.07, 3.94, None), (27.47, 17.29, 6.56, None), (16.32, 15.70, 3.96, None), (26.37, 20.30, 7.82, None), (9.63, 8.23, 3.09, None)],
    "DIP full":        [(11.15, 9.93, 3.38, None), (25.73, 17.13, 5.80, None), (16.27, 15.66, 3.63, None), (24.94, 20.38, 6.28, None), (8.55, 7.99, 2.70, None)],
    "TIP*":            [(34.64, 35.81, 3.55, 11.38), (354.20, 337.25, 5.39, 55.54), (126.25, 134.08, 4.01, 27.28), (198.22, 206.24, 4.22, 28.00), (15.01, 17.74, 2.80, 7.27)],
    "TIP noref":       [(15.33, 10.09, 3.55, 11.38), (64.33, 16.18, 5.39, 55.54), (28.65, 17.02, 4.01, 27.28), (28.83, 16.60, 4.22, 28.00), (10.28, 7.24, 2.80, 7.27)],
    "TIP full":        [(12.78, 10.04, 3.35, 8.33), (63.36, 16.10, 5.31, 54.54), (27.90, 17.00, 3.91, 26.46), (27.88, 16.59, 4.11, 26.88), (9.20, 7.19, 2.51, 6.31)],
    "TP*":             [(26.24, 33.15, 3.67, 15.28), (324.84, 325.78, 4.47, 29.94), (84.91, 100.96, 3.67, 23.92), (169.37, 178.94, 3.71, 33.05), (11.84, 21.92, 2.61, 15.16)],
    "TP noref":        [(19.12, 9.70, 3.67, 15.28), (37.76, 15.48, 4.47, 29.94), (26.59, 16.79, 3.67, 23.92), (33.32, 16.93, 3.71, 33.05), (16.46, 7.36, 2.61, 15.16)],
    "TP full":         [(12.73, 9.57, 3.14, 8.63), (37.97, 15.47, 4.53, 30.22), (25.00, 16.73, 3.52, 23.14), (32.02, 16.95, 3.57, 32.24), (13.46, 7.37, 2.22, 10.80)],
    "GP*":             [(18.91, 20.51, 2.46, 7.17), (270.24, 262.96, 4.85, 43.12), (83.90, 97.58, 3.24, 20.84), (116.14, 128.71, 3.17, 23.69), (8.29, 11.72, 1.81, 6.65)],
    "GP noref":        [(11.68, 8.42, 2.46, 7.17), (48.37, 15.23, 4.85, 43.12), (23.80, 16.75, 3.24, 20.84), (25.50, 16.70, 3.17, 23.69), (9.42, 6.99, 1.81, 6.65)],
    "GP full":         [(10.52, 8.41, 2.41, 5.97), (48.06, 15.19, 4.83, 42.62), (23.54, 16.76, 3.19, 20.51), (25.04, 16.69, 3.14, 23.37), (9.15, 6.96, 1.79, 6.11)],
    "ours noref":      [(12.03, 8.59, 2.75, 6.56), (32.85, 16.27, 4.28, 22.42), (21.73, 16.57, 3.63, 16.71), (25.43, 16.69, 3.57, 21.35), (9.78, 6.93, 1.96, 6.75)],
    "ours full":       [(10.63, 8.58, 2.68, 5.16), (31.71, 16.22, 4.24, 21.09), (21.37, 16.61, 3.58, 16.30), (24.24, 16.66, 3.56, 20.03), (8.43, 6.91, 1.96, 5.42)],
}
def arr(k):
    return np.array([[np.nan if x is None else x for x in row] for row in T2[k]], dtype=float)
print("== Table 2 refinement gains (noref - full): Obj, HOI, MPJPE, Root; mean over 5 datasets")
names = ["Obj", "HOI", "MPJPE", "Root"]
worse = []
for h in ["DIP", "TIP", "TP", "GP", "ours"]:
    g = arr(f"{h} noref") - arr(f"{h} full")
    print(f"  {h:5s} mean gain", np.round(np.nanmean(g, 0), 3), " max gain", np.round(np.nanmax(g, 0), 2))
    for i, ds in enumerate(DS):
        for j, n in enumerate(names):
            if not np.isnan(g[i, j]) and g[i, j] < 0:
                worse.append((h, ds, n, round(float(g[i, j]), 2)))
print("  cells where refinement is WORSE:", worse)
n_cells = sum(int((~np.isnan(arr(f'{h} noref') - arr(f'{h} full'))).sum()) for h in ["DIP", "TIP", "TP", "GP", "ours"])
print("  comparable cells:", n_cells, " worse:", len(worse))
print("== PAHOI Obj: X* vs plug-in")
for h, b in [("DIP", "DIP*"), ("TIP", "TIP*"), ("TP", "TP*"), ("GP", "GP*")]:
    print(f"  {b}: baseline {arr(b)[4,0]}  noref {arr(h+' noref')[4,0]}  full {arr(h+' full')[4,0]}")
print("== MPJPE: ours vs GlobalPose*", np.round(100 * (arr('ours full')[:, 2] / arr('GP*')[:, 2] - 1), 1), "% (positive = ours worse)")
print("== HOI band across hosts (w/o Ref.) per dataset")
for i, ds in enumerate(DS):
    vals = [arr(f"{h} noref")[i, 1] for h in ["DIP", "TIP", "TP", "GP", "ours"]]
    print(f"  {ds}: {vals}  range {max(vals)-min(vals):.2f}")

print("== Table 4 means")
T4 = {"IMU-HOI": [(83.42, 37.94), (95.30, 79.60), (81.43, 59.12)], "frozen(old/old)": [(46.44, 38.55), (86.75, 75.21), (66.64, 56.68)],
      "new int + old obj": [(40.05, 30.27), (62.68, 67.62), (29.28, 23.96)], "old int + new obj": [(36.96, 16.95), (24.29, 18.29), (24.59, 16.61)],
      "new/new": [(31.71, 16.22), (21.37, 16.61), (24.24, 16.66)]}
M4 = {k: np.array(v).mean(0) for k, v in T4.items()}
for k, v in M4.items():
    print(f"  {k:20s}", np.round(v, 2))
oo, no, on, nn = M4["frozen(old/old)"], M4["new int + old obj"], M4["old int + new obj"], M4["new/new"]
print("  int swap on old obj:", np.round(oo - no, 2), " on new obj:", np.round(on - nn, 2))
print("  obj swap on old int:", np.round(oo - on, 2), " on new int:", np.round(no - nn, 2))
print("  share of total reduction recovered by obj swap alone:", np.round(100 * (oo - on) / (oo - nn), 1))
print("  int-only %:", np.round(100 * (1 - no / oo), 1), " obj-only %:", np.round(100 * (1 - on / oo), 1))

print("== Table 5")
T5 = {"IMU-only": [(24.27, 26.49, 1.54), (430.38, 432.43, 10.22), (182.52, 203.42, 2.04), (309.47, 339.73, 1.70), (15.76, 20.18, 0.88)],
      "FK-Latch": [(18.17, 14.88, 3.96), (60.12, 50.37, 49.74), (44.90, 48.94, 17.05), (37.38, 39.37, 14.46), (10.72, 10.04, 1.84)],
      "Offset-Latch": [(12.63, 12.30, 3.84), (59.65, 50.31, 33.89), (39.48, 43.40, 14.59), (34.98, 36.98, 13.19), (8.92, 9.92, 1.87)],
      "w/o state": [(11.94, 10.16, 5.60), (32.12, 16.87, 26.44), (26.43, 20.91, 6.09), (27.71, 20.89, 13.82), (8.85, 7.71, 4.57)],
      "w/o fusion": [(11.62, 9.79, 3.81), (36.65, 16.69, 14.07), (22.64, 17.01, 5.20), (25.09, 17.54, 4.62), (8.57, 7.56, 2.74)],
      "full": [(10.63, 8.58, 3.40), (31.71, 16.22, 12.77), (21.37, 16.61, 3.79), (24.24, 16.66, 3.83), (8.43, 6.91, 2.39)]}
M5 = {k: np.array(v) for k, v in T5.items()}
for k, v in M5.items():
    print(f"  {k:14s} mean5 {np.round(v.mean(0), 3)}   long3 {np.round(v[1:4].mean(0), 2)}")
print("  full vs Offset-Latch: Obj -%.1f%%, HOI x%.2f, Jit x%.2f" % (100 * (1 - M5['full'][:, 0].mean() / M5['Offset-Latch'][:, 0].mean()),
      M5['Offset-Latch'][:, 1].mean() / M5['full'][:, 1].mean(), M5['Offset-Latch'][:, 2].mean() / M5['full'][:, 2].mean()))
print("  Offset-Latch rule vs IMU-HOI frozen (Table 1 mean Obj/HOI):", np.round(M5['Offset-Latch'][:, :2].mean(0), 2), "vs", np.round(A['frozen'][:, :2].mean(0), 2))
print("  per-dataset: rule Obj", M5['Offset-Latch'][:, 0], " frozen Obj", A['frozen'][:, 0])
print("  per-dataset: rule HOI", M5['Offset-Latch'][:, 1], " frozen HOI", A['frozen'][:, 1])
print("  full better than both learned ablations on every cell?",
      bool((M5['full'] <= M5['w/o state']).all() and (M5['full'] <= M5['w/o fusion']).all()))

print("== Table 3 Seg/Evt: full minus ablation (positive = full better)")
T3 = {  # L,R,M,J,Seg,Evt,Obj,HOI
 "OMOMO": {"imuhoi": (91.4, 92.1, 96.0, 83.4, 63.7, 58.7, 10.93, 8.32), "nopc": (93.7, 93.6, 98.1, 87.5, 78.6, 75.0, 10.78, 8.53), "nofac": (95.3, 95.2, 98.4, 90.6, 89.3, 83.0, 10.99, 8.83), "full": (95.8, 96.0, 98.1, 91.2, 87.6, 84.7, 10.63, 8.58)},
 "IMHD2": {"imuhoi": (90.3, 92.5, 70.0, 79.4, 19.9, 10.2, 36.96, 16.95), "nopc": (90.8, 96.2, 70.2, 83.9, 23.1, 16.4, 31.25, 17.17), "nofac": (91.1, 96.7, 70.2, 84.2, 35.4, 23.8, 30.65, 16.03), "full": (90.6, 96.1, 70.2, 82.2, 40.5, 23.3, 31.71, 16.22)},
 "BEHAVE": {"imuhoi": (80.4, 80.2, 89.6, 72.5, 16.6, 13.3, 24.29, 18.29), "nopc": (83.9, 83.2, 93.2, 78.8, 29.5, 27.2, 22.12, 16.96), "nofac": (81.2, 81.7, 90.4, 77.8, 27.7, 25.3, 22.50, 17.14), "full": (84.6, 84.9, 92.1, 80.5, 37.3, 30.8, 21.37, 16.61)},
 "HODome": {"imuhoi": (87.3, 89.7, 89.2, 83.0, 33.6, 24.0, 24.59, 16.61), "nopc": (87.6, 91.5, 91.2, 84.1, 31.6, 25.3, 25.95, 17.42), "nofac": (89.7, 90.9, 93.4, 87.0, 34.6, 28.0, 24.81, 16.59), "full": (91.7, 92.5, 93.9, 88.8, 45.4, 35.1, 24.24, 16.66)},
 "PAHOI": {"imuhoi": (91.7, 93.5, 96.5, 89.2, 82.6, 76.6, 8.29, 6.92), "nopc": (92.9, 94.9, 97.6, 91.5, 86.6, 82.7, 9.07, 7.24), "nofac": (94.9, 94.5, 97.3, 92.1, 87.3, 84.2, 9.72, 7.03), "full": (92.1, 92.6, 97.3, 90.5, 84.5, 80.9, 8.43, 6.91)},
}
for ds, r in T3.items():
    f = np.array(r["full"])
    print(f"  {ds:7s} Seg drop: nopc {f[4]-r['nopc'][4]:+.1f} nofac {f[4]-r['nofac'][4]:+.1f} | Evt drop: nopc {f[5]-r['nopc'][5]:+.1f} nofac {f[5]-r['nofac'][5]:+.1f} | full best on {int(sum((f[i] >= max(r[k][i] for k in r)) if i < 6 else (f[i] <= min(r[k][i] for k in r)) for i in range(8)))}/8")
mean3 = {k: np.mean([T3[ds][k] for ds in T3], axis=0) for k in ["imuhoi", "nopc", "nofac", "full"]}
for k, v in mean3.items():
    print(f"  mean {k:7s}", np.round(v, 2))
print("  Seg/Evt gain over imuhoi contact:", np.round(mean3['full'][4:6] - mean3['imuhoi'][4:6], 1))

print("== IMHD2 motion-F1 bound (R1/R2)")
for F1, jacc in [(0.702, 0.822), (0.702, 0.842), (0.700, 0.794)]:
    e = 1 - jacc
    pooled = (2 - F1) / (2 * (1 - F1)) * e
    print(f"  F1={F1} J-Acc={jacc}: pooled prevalence bound {pooled:.3f}; per-seq bound {F1 + e:.3f}; min mean negative occupancy {1 - (F1 + e):.3f}")

print("== Table 6")
w = np.array([467, 941, 135]); print("  clips:", w.sum())
for name, rows in {"frozen": [(19.35, 16.49, 3.30, 6.60), (20.95, 18.51, 2.99, 7.80), (20.73, 18.13, 3.24, 7.26)], "ours": [(12.19, 10.14, 3.29, 6.26), (14.18, 13.44, 2.98, 6.42), (13.46, 12.14, 3.24, 6.53)]}.items():
    r = np.array(rows); print(f"  {name} weighted:", np.round((r * w[:, None]).sum(0) / w.sum(), 3))
fz = np.array([(19.35, 16.49), (20.95, 18.51), (20.73, 18.13)]); ou = np.array([(12.19, 10.14), (14.18, 13.44), (13.46, 12.14)])
print("  OMOMO strata reductions %:", np.round(100 * (1 - ou / fz), 1))
print("  BEHAVE unseen-S: Obj -%.1f%% HOI -%.1f%%" % (100 * (1 - 25.19 / 38.21), 100 * (1 - 20.56 / 34.33)))
print("  BEHAVE main-split frozen 86.75/75.21 vs ours 21.37/16.61: Obj -%.1f%% HOI -%.1f%%" % (100 * (1 - 21.37 / 86.75), 100 * (1 - 16.61 / 75.21)))
print("  unseen-O vs unseen-S gap (ours): Obj %.2f HOI %.2f ; vs main split 10.63/8.58: Obj %+.2f (%.0f%%) HOI %+.2f (%.0f%%)" % (14.18 - 12.19, 13.44 - 10.14, 14.18 - 10.63, 100 * (14.18 / 10.63 - 1), 13.44 - 8.58, 100 * (13.44 / 8.58 - 1)))

print("== Table 7")
S = np.array([(10.63, 8.58, 2.68, 4.06, 5.16), (31.71, 16.22, 4.24, 6.39, 21.09), (21.37, 16.61, 3.58, 6.20, 16.30), (24.24, 16.66, 3.56, 5.75, 20.03), (8.43, 6.91, 1.96, 2.69, 5.42)])
J = np.array([(10.68, 8.82, 2.80, 4.18, 5.66), (28.01, 15.67, 3.45, 5.83, 18.08), (21.22, 17.40, 3.64, 6.31, 16.51), (20.35, 15.95, 3.61, 5.92, 17.06), (7.33, 6.23, 2.02, 2.79, 5.00)])
print("  single mean", np.round(S.mean(0), 3), " joint mean", np.round(J.mean(0), 3))
print("  joint better (per metric, # of 5 datasets):", (J < S).sum(0), " [Obj, HOI, MPJPE, MPJRE, Root]")
print("  joint-single per dataset:\n", np.round(J - S, 2))

print("== Online timing")
print("  first emission wait: sample index 69 ->", round(69 / 30, 3), "s; 70/30 =", round(70 / 30, 3))
for name, med in [("OMOMO", 5.7), ("PAHOI", 6.6), ("IMHD2", 60.7), ("BEHAVE", 47.5), ("HODome", 59.7)]:
    print(f"  {name}: first 60 frames = {100 * 2.0 / med:.1f}% of median clip")
print("  13.3 ms ->", round(1000 / 13.3, 1), "fps; delay", round(1000 * 10 / 30 + 13.3, 1), "ms; params", 6.8 + 1.6 + 2.7, "GFLOPs", round(0.61 + 0.17 + 0.24, 2))
print("  refinement leak: after 5 s %.3f, 15 s %.3f" % (np.exp(-1), np.exp(-3)))
print("== synthetic IMHD2 implied: ours %.2f/%.2f ; IMU-HOI %.2f/%.2f" % (31.71 - 1.12, 16.22 - 1.27, 83.42 - 6.16, 37.94 - 6.65))
