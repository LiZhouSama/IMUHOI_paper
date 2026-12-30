# Recover the instantaneous object error behind Fig. 7 of latex/main.pdf.
# Fig. 7 plots the cumulative mean c(t) = (1/t) * integral_0^t e(s) ds, hence mean(e over [a,b]) = (b c(b) - a c(a)) / (b - a).
# The curves are read from the vector graphics of the PDF (page 14); no code or experiment output is used.
import os, re, subprocess, sys, tempfile
import numpy as np
pdf = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '../../../latex/main.pdf')
svg = os.path.join(tempfile.mkdtemp(), 'p14.svg')
subprocess.run(['pdftocairo', '-svg', '-f', '14', '-l', '14', pdf, svg], check=True)
names = {'rgb(10': 'Prior-Fused FK-Latch', 'rgb(92': 'IMU-HOI', 'rgb(16': 'IMU-HOI++'}
T, x0, x1, y0 = 47.3, 81.22, 167.89, 206.38          # axis box of the plot in PDF points
scale = (y0 - 99.57) / 76.8                          # FK-Latch end point is stated as 76.8 cm in the text
for p in re.findall(r'<path[^>]*>', open(svg).read(), flags=re.S):
    st = re.search(r'stroke:(rgb\([^)]*\))', p)
    if not st or st.group(1)[:6] not in names: continue
    P = np.array(re.findall(r'[ML] ([-\d.]+) ([-\d.]+)', re.search(r' d="([^"]+)"', p).group(1)), float)
    if len(P) < 15: continue
    tr = re.search(r'transform="matrix\(([^)]+)\)"', p)
    if tr:
        a, b, c, d, e, f = [float(v) for v in re.split(r'[ ,]+', tr.group(1).strip())]
        P = np.c_[a*P[:, 0] + c*P[:, 1] + e, b*P[:, 0] + d*P[:, 1] + f]
    if not (P[:, 0].min() < 110 and P[:, 0].max() < 175 and 40 < P[:, 1].min() and P[:, 1].max() < 230): continue
    t = (P[:, 0]-x0)/(x1-x0)*T; c = (y0-P[:, 1])/scale; o = np.argsort(t); t, c = t[o], c[o]; I = t*c
    m = lambda u, v: (np.interp(v, t, I)-np.interp(u, t, I))/(v-u); E = t[-1]
    print(f"{names[st.group(1)[:6]]:22s} end of cumulative mean {c[-1]:5.1f} cm | instantaneous mean: 0-24 s {m(0,24):5.1f}, 24-{E:.0f} s {m(24,E):5.1f}, last 10 s {m(E-10,E):5.1f}, last 5 s {m(E-5,E):5.1f}, last 3 s {m(E-3,E):5.1f}")
