# Side computations used in the discussion round. All inputs are printed values of latex/main.pdf (tables named below).
import numpy as np
D = ['OMOMO', 'IMHD2', 'BEHAVE', 'HODome', 'PAHOI']
imuhoi = np.array([[13.94, 13.17], [33.68, 22.64], [33.73, 28.84], [35.51, 29.58], [17.34, 21.36]])          # Table 1: Obj, HOI
full   = np.array([[10.63, 8.58], [31.71, 16.22], [21.37, 16.61], [24.24, 16.66], [8.43, 6.91]])             # Table 1
noref  = np.array([[12.03, 8.59], [32.85, 16.27], [21.73, 16.57], [25.43, 16.69], [9.78, 6.93]])             # Table 3, own backbone, w/o Ref.
red = lambda a, b: 100 * (1 - b.mean(0) / a.mean(0))
print('P1  identical unrefined human motion: mean reduction Obj/HOI %.1f / %.1f %%' % tuple(red(imuhoi, noref)))
print('    per dataset', dict(zip(D, (100 * (1 - noref / imuhoi)).round(1).tolist())))
print('N2  refined system: %.1f / %.1f %%; without PAHOI %.1f / %.1f %%' % (*red(imuhoi, full), *red(imuhoi[:4], full[:4])))
hyb = np.array([28.61, 17.28]); L = [1, 2, 3]                                                                # Table 5: IMU-HOI interaction + our object
print('N17 Table 5 full row is refined:', full[L].mean(0).round(2), ' unrefined:', noref[L].mean(0).round(2))
print('    interaction module on top of the new object module, Obj: %.2f cm (refined row) or %.2f cm (unrefined row)' % (hyb[0] - full[L].mean(0)[0], hyb[0] - noref[L].mean(0)[0]))
f, j = .702, .822; w = 1 - j                                                                                 # Table 4, IMHD2: M-F1, J-Acc
print('N8  pooled counting would bound the share of object-motion frames by %.1f %%' % (100 * (w + f / (2 * (1 - f)) * w)))
print('N19 1 deg tilt leaks %.3f m/s2 of gravity (stated bias 0.04 m/s2)' % (9.81 * np.sin(np.deg2rad(1))))
print('N20 weight of a prior of 0.001 with a 35-logit advantage at temperature 5: %.3f' % (1e-3 * np.exp(7) / (1e-3 * np.exp(7) + .999)))
print('N22 first output after %.2f s; start-up share of a median clip: OMOMO %.0f %%, PAHOI %.0f %%' % (69 / 30, 6000 / (5.7 * 30), 6000 / (6.6 * 30)))
