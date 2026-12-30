"""Teaser v7 = v6 in a purple / green palette: green IMU-HOI++, purple IMU-HOI, neutral lavender room and references.

Usage: render_v7.py [pano|strips]. Geometry, numbers, labels and the input cut-out are those of v6; only colours differ.
"""
import sys; PARTS=[a for a in sys.argv[1:] if a in ("pano","strips")] or ["pano","strips"]; sys.argv=["x","none"]
import render_v6 as V; import numpy as np; R=V.R
R.OUTD=V.OUT/"v7"; R.OUTD.mkdir(exist_ok=True)
R.BLUE,R.BLUE_B,R.GOLD=(.10,.55,.34),(.010,.23,.125),(.34,.12,.68)            # linear RGB: IMU-HOI++ body, IMU-HOI++ bag, IMU-HOI bag
R.INK,R.BROWN=np.array([.02,.25,.18]),np.array([.24,.10,.42])                 # outlines of IMU-HOI++ and IMU-HOI
R.DUO=dict(dark=(.615,.605,.69),light=(.99,.987,1.))                          # room tint
R.STRIP_RGB=dict(video=["#f1f0f5","#6a6878","#bfbcc9","#211f2b"],ih=["#f1f0f5","#8c57cf","#d9c6f2","#35186a"],ours=["#f1f0f5","#1f8a68","#a4dcc6","#06382a"])
if __name__=="__main__":
    if "pano" in PARTS: R.pano(); (R.OUTD/"scene.npy").unlink(missing_ok=True)
    if "strips" in PARTS: R.strips()
