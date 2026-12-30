"""Teaser v8 = v6 with the corrected object IMU of bag_003 (demo/captures_corrected) for both methods, and three new moments.

The object IMU stream of the capture had a clock-rate error and a heading offset. With the corrected stream IMU-HOI no longer picks the wrong
hand at 38.5 s, so every moment and number of (a) and (b) was measured again:
  527 (17.6 s)  IMU-HOI names the correct (left) hand but leaves the bag far away from it
  451 (15.0 s)  the left hand carries the bag, IMU-HOI names the right one
  1706 (56.9 s) the bag has been lying on the chair since frame 1655 (bag IMU below 3 deg/s, the rule of rest_onset.py)
Usage: render_v8.py [pano|input|strips|geometry]. Same style, camera, registration rule and output layout as v6.
"""
import os, sys; os.environ["INTRO_DATA"]="corrected"
TODO=[a for a in sys.argv[1:] if a in ("pano","input","strips","geometry")] or ["pano","input","strips","geometry"]; sys.argv=["x","none"]
import render_v6 as V; from render_v6 import *
V8=OUT/"v8"; R.OUTD=V8; R.T3=(527,451,1706); R.REST=1655; GAPF=527
R.SHADOW=((527,(480,840,1090,1080)),(451,(960,740,1480,990)))                # floor regions with the cast shadow of the pasted person
REF={527:(900,1040,1050,1300),451:(930,1040,1330,1600)}                      # shadow-free floor (rows, columns) that matches the exposure of the two frames
def shadow(f,base,box,soft=90):
    """R.shadow with a border that fades out, so that no rectangle shows on the floor."""
    a,b=R.lum(frame(f).astype(np.float32)/255),R.lum(base); w=(~R.ndi.binary_dilation(R.fg(f)>.2,iterations=4)).astype(np.float32); B=lambda x: R.ndi.gaussian_filter(x*w,7)/np.maximum(R.ndi.gaussian_filter(w,7),1e-3)
    r=B(a)/np.maximum(B(b),.02); y0,y1,x0,x1=REF[f]; r=np.clip(r/np.median(r[y0:y1,x0:x1]),.45,1); x0,y0,x1,y1=box; X,Y=np.meshgrid(np.arange(1920),np.arange(1080))
    k=R.smooth(X,x0,x0+soft)*R.smooth(-X,-x1,-x1+soft)*R.smooth(Y,y0,y0+soft)*(R.smooth(-Y,-y1,-y1+soft) if y1<1080 else 1); return R.ndi.gaussian_filter(1-(1-r)*k,3).astype(np.float32)
R.shadow=shadow
R.ADD.update({451:[[(1267,527),(1290,527),(1290.5,540),(1287,547),(1289,553),(1292,562),(1293,570),(1292.5,579),(1290,585),(1283,590),(1276,594),(1268,594),(1261,590),(1256.5,583),(1256,576),(1259,570),(1262,562),(1264,553),(1267,548),(1268,540)],
                   [(1262,588),(1290,586),(1292,600),(1288,626),(1280,630),(1273,620),(1269,605)],[(1076,532),(1079,528),(1086,527.5),(1088,533),(1084,541),(1079,547),(1076,541)],[(1064,557),(1071,556),(1072,562),(1064,572),(1060,576),(1058.5,570),(1059,565)]],
              527:[[(890,586),(896,584),(906,583.5),(915,585),(919.5,589),(920.5,601),(919.5,609),(923,615),(925.5,621),(924,627),(920.5,632),(921,641),(917,650),(908,654),(901,657),(896,653),(892,645),(886,641),(883,636),(884,627),(887,623),(890,619),(892,611),(893,604),(890,598)],
                   [(890,645),(906,652),(909,662),(906,670),(908,688),(902,696),(897,690),(895,675),(892,660)],[(649.5,616),(652,608),(658,604),(663,605),(663,611),(661,618),(655,622.5),(650,622)],[(643,646),(656,643.5),(657,650),(650,656),(646,668),(650,674),(645,672),(641,667),(640.5,655)]]})
R.CUT.update({527:[[(950.5,714),(982,714),(982,752),(950.5,752)]]})
V.FACE.update({451:[(1124,320),(1140,317),(1158,313.5),(1172,316),(1180,320),(1187,318),(1190,325),(1188,336),(1182,341),(1180,350),(1172,360),(1161,367),(1152,369),(1143,364),(1136,355),(1131,344),(1127,333)],
               527:[(735,325),(746,323),(760,321),(780,320),(800,320),(809,324),(809,340),(806,352),(803,364),(801,376),(792,384),(780,387),(768,384),(757,377),(749,368),(742,358),(736,350),(731,342),(729,332)]})   # blurred on the source pixels
R.GAPF=GAPF
if __name__=="__main__":
    if "pano" in TODO: R.pano(); (V8/"scene.npy").unlink(missing_ok=True)
    for n,fn in (("input",R.inputs),("strips",R.strips),("geometry",R.geometry)):
        if n in TODO: (V8/f"geo_{n}.json").write_text(json.dumps(fn(),indent=1))
