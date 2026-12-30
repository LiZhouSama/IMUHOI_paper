"""Teaser v5: one time-lapse photo of the real capture with both methods' predictions projected into it, and the input cut-out.

Three frames of the static tripod video are merged into the room of the last one. Room pixels become a light duotone, so colour only
marks the real person, the real bag and the predictions. Blue: IMU-HOI++ body and bag. Gold: IMU-HOI bag.
"""
import sys; PARTS=[a for a in sys.argv[1:] if a in ("pano","input","strips","geometry")] if __name__=="__main__" else []; sys.argv=["x","none"]
from overlay_lib import *
from PIL import Image
from scipy import ndimage as ndi
T3=(572,1156,1706); BASE=1706; REST=1665; GAPF=572; U=.25; BOX=(440,250,1914,1038); S=1.7        # U: canvas units per video pixel, S: output pixels per video pixel
X0,Y0=504-(BOX[2]-BOX[0])*U,20.                                             # canvas position of the photo
BLUE,BLUE_B,GOLD=(.10,.41,.96),(.02,.15,.60),(.90,.42,.0); INK=np.array([.055,.20,.42]); BROWN=np.array([.52,.27,.0])
def unit(X,f): return (project(X,f)-np.array(BOX[:2]))*U+np.array([X0,Y0])
OUTD=V5                                                                     # output folder, overridden by render_v6.py
def smooth(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def xsens_sil(f,_c={}):
    """Projected silhouette of the measured body, a prior for where the person can be."""
    if f not in _c:
        u=project(xsens_body(f),f); im=np.zeros((1080,1920),np.uint8)
        for t in (u[FACES]*16).round().astype(np.int32): cv2.fillConvexPoly(im,t,1,shift=4)
        _c[f]=im>0
    return _c[f]
# Hand-made mask touch-ups in video pixels. f1706 is traced completely: a dark shirt before a dark window defeats the segmenter.
_T1706=[(232,455),(262,425),(300,400),(360,350),(395,315),(430,280),(480,252),(555,238),(570,222),(605,222),(640,238),(700,262),(725,290),(745,268),(775,242),(800,228),(862,226),(880,195),(920,163),(975,143),(1045,143),(1090,158),(1132,188),(1157,240),(1157,292),(1140,318),(1115,368),(1085,377),(1060,380),(1035,408),(1005,430),(990,446),(968,446),(950,465),(920,477),(885,475),(855,445),(838,430),(835,490),(825,540),(805,575),(798,605),(803,650),(805,700),(803,735),(830,780),(850,860),(855,925),(885,935),(900,960),(905,1000),(940,1030),(965,1070),(985,1105),(1003,1145),(990,1150),(965,1135),(955,1150),(930,1150),(915,1135),(895,1135),(870,1100),(840,1060),(830,1030),(830,1000),(800,970),(785,950),(760,900),(725,830),(712,780),(708,740),(692,725),(692,690),(700,660),(692,600),(690,548),(640,556),(590,570),(545,600),(490,650),(440,700),(420,740),(440,820),(470,900),(530,1000),(558,1090),(560,1150),(545,1190),(520,1225),(440,1235),(445,1290),(470,1340),(510,1370),(505,1420),(500,1500),(495,1545),(545,1570),(565,1600),(575,1650),(560,1700),(545,1730),(480,1740),(400,1735),(330,1700),(255,1690),(228,1640),(255,1610),(255,1575),(285,1560),(280,1510),(250,1490),(205,1450),(205,1380),(215,1320),(245,1260),(245,1200),(215,1170),(175,1120),(150,1040),(135,960),(135,890),(75,830),(62,750),(75,680),(110,600),(160,545),(200,490)]
TRACE={1706:[(1530+x/4,330+y/4) for x,y in _T1706]}
TRACEB={538:[(901,629),(898.6,633),(895,638),(893,650),(892,656),(886,657),(882.5,665),(884,669),(891,669.5),(889.5,681),(888.6,692),(887.7,703),(886.8,717.5),(886.6,731),(887,747),(887.3,775),(888.2,802),(887.9,822),(888.8,829),(891.5,835),(903,836.3),(915.2,837.5),(918,834.7),(925.2,824.7),(928.8,811),(930.7,800),(932.5,787.4),(935.2,776.4),(937.6,769),(938.9,760),(941.2,743.7),(942,731),(941.8,708),(940.5,692),(939.9,681),(939.2,673.8),(936.8,664.7),(934.1,655.6),(931.4,646.5),(928.7,639),(925.9,633.7),(923.6,631.9),(919.5,637),(906,634.6)],560:[(905,601),(909,600),(913,607),(916.5,612),(920.5,618),(925.5,625),(931,632),(938,640),(944.5,649),(948,657),(949.5,668),(949,682),(948,700),(946.5,712),(944.5,724),(943,737),(942,752),(941,767),(938,777),(935,786),(930,795),(925,802),(912,803),(900,801),(897.5,795),(897.5,783),(898.5,770),(895.5,750),(894,732),(892,712),(892.5,698),(895,686),(892.5,676),(891.5,660),(889,650),(888.5,641),(891,635),(896,629),(898,621),(902,610)]}      # bag outline traced by hand (office chair behind it)
ADD={538:[[(613.3,690),(614.8,677.5),(618.8,670.5),(627,666),(650,663.5),(657,663.5),(660,671),(661.7,677.5),(664,684),(665.5,696),(665.5,705.6),(662.5,708),(659,702.5),(655.5,691.6),(652,690),(649,693),(648,699.4),(650,706.5),(654,711.5),(658.5,716.6),(658.5,720.5),(654,721.5),(650,718.5),(645,713),(637.5,709),(631.3,705.6),(628,700),(623.4,697.8),(617.2,696)],[(879,589),(919,589),(923,601),(924.5,607),(922.5,612),(923.6,623),(924,632),(918,639),(907.7,636.4),(901,630),(897,633),(892.5,638),(889.5,633.7),(886.4,624.6),(885,617),(884,608),(881,600)]],560:[[(884,583),(905,580),(928,585),(930,597),(928,606),(922,611),(915,612),(909,603),(905,604),(903,612),(899,620),(896,621),(897,612),(890,603),(888,594)]],208:[[(1307,513),(1311,505),(1320,500),(1334,500),(1341,505),(1338,513),(1331,522),(1324,529),(1318,534),(1314,531),(1316,524),(1312,523),(1306,520)],[(1497,507),(1520,508),(1522,513),(1521,520),(1518,524),(1517,532),(1521,540),(1522,547),(1519,555),(1513,560),(1508,566),(1502,571),(1495,572),(1490,570),(1492,564),(1488,560),(1484,562),(1482,558),(1484,549),(1486,540),(1490,535),(1494,536),(1495,530),(1499,522),(1497,515)]],200:[[(1349,497),(1358,489),(1372,493),(1378,505),(1374,513),(1364,519),(1352,520)],[(1366,509),(1378,511),(1377,538),(1368,538)]],1156:[[(1083,527),(1104,527),(1108,545),(1106,561),(1092,557),(1082,545)]]}
CUT={538:[[(775,358),(802,358),(802,386.5),(791,386.5),(783,384),(775,381)]],208:[[(1337,508),(1381,513),(1380.5,532),(1380,553),(1375,561),(1375,580),(1376,598),(1368,597),(1366,589),(1361,578),(1356,565),(1351,552),(1346,538),(1341,526)],[(1355,636),(1371,636),(1373,650),(1371,660),(1367,672),(1364.5,684),(1364,694),(1365.5,702),(1368.5,708),(1355,710)]],200:[[(1517,300),(1590,300),(1590,420),(1560,420),(1553,392),(1545,372),(1537,357),(1528,346),(1517,340)]],572:[[(959,630),(1000,630),(1000,700),(961,700)],[(961,698),(1000,698),(1000,800),(905,800),(905,772),(925,744),(943,722)]],1156:[[(1305,512),(1332,512),(1332,552),(1316,554),(1306,552)],[(1285,510),(1307,510),(1306,526),(1292,526),(1287,531)],[(1268,546),(1282,550),(1284,566),(1268,568)]]}
def poly(P):
    im=np.zeros((2160,3840),np.uint8); cv2.fillPoly(im,[(np.array(P)*2*16).round().astype(np.int32)],255,cv2.LINE_AA,4); return ndi.gaussian_filter(cv2.resize(im,(1920,1080),interpolation=cv2.INTER_AREA).astype(np.float32)/255,.7)
def masks(f,reach=30):
    """Person and bag mattes: confident SAM pixels close to the measured body, without specks or pin holes."""
    m=np.load(V5/f"mask_{f}.npz")["m"].astype(np.float32)/255; d=ndi.distance_transform_edt(~xsens_sil(f)); out=[]
    m[...,0]*=1-smooth(d,reach,reach+8)
    for c,area in ((0,1500),(1,900)):
        lab,n=ndi.label(m[...,c]>.5); sz=ndi.sum(m[...,c]>.5,lab,range(1,n+1)); keep=np.isin(lab,[i+1 for i in range(n) if sz[i]>area]); hole=ndi.binary_fill_holes(keep)&~keep; hl,k=ndi.label(hole); hs=ndi.sum(hole,hl,range(1,k+1)); hole=np.isin(hl,[i+1 for i in range(k) if hs[i]<160])
        keep=ndi.binary_dilation(keep,iterations=3); out.append(np.maximum(smooth(m[...,c],.35,.75)*keep,hole.astype(np.float32)))
    if f in TRACE: out[0]=poly(TRACE[f])
    if f in TRACEB: out[1]=poly(TRACEB[f])
    for p in ADD.get(f,[]): out[0]=np.maximum(out[0],poly(p))
    for p in CUT.get(f,[]): out=[o*(1-poly(p)) for o in out]
    return out
def fg(f): p,b=masks(f); return np.maximum(p,b)
def lum(a): return a@np.array([.299,.587,.114],np.float32)
def duotone(rgb,dark=(.56,.62,.71),light=(.985,.99,1.),g=.80,keep=.10):
    L=np.clip(lum(rgb),0,1)[...,None]**g; d=np.array(dark,np.float32); l=np.array(light,np.float32); o=d+(l-d)*np.clip(L*1.18,0,1); return o*(1-keep)+(1-(1-rgb)*.55)*keep
def shadow(f,base,box):
    """Relative darkening of the floor around the pasted person, taken from the frame itself."""
    a,b=lum(frame(f).astype(np.float32)/255),lum(base); m=ndi.binary_dilation(fg(f)>.2,iterations=4); w=(~m).astype(np.float32)
    B=lambda x: ndi.gaussian_filter(x*w,7)/np.maximum(ndi.gaussian_filter(w,7),1e-3)
    r=B(a)/np.maximum(B(b),.02); x0,y0,x1,y1=box; ref=np.median(r[900:1040,1050:1300]); z=np.ones_like(r); z[y0:y1,x0:x1]=np.clip(r[y0:y1,x0:x1]/ref,.45,1); return ndi.gaussian_filter(z,3)
def over(img,rgb,a,al,edge,ew,ss=2):
    """Blend a shaded layer and draw its silhouette as a thin line."""
    A=down(a,ss); e=np.clip(ndi.gaussian_filter((ndi.grey_dilation(a,size=(2*ew+1,)*2)-ndi.grey_erosion(a,size=(3,3))),.7),0,1); E=down(e,ss)[...,None]
    c=down(rgb*a[...,None],ss)/np.maximum(A[...,None],1e-3); img=img*(1-A[...,None]*al)+c*A[...,None]*al; return img*(1-E*.92)+edge*E*.92
SHADOW=((572,(560,880,1010,1075)),(1156,(1010,760,1400,960)))                # frame and floor region of the cast shadows, overridden by render_v8.py
DUO={}                                                                       # duotone overrides (room tint)
def scene_photo():
    base=frame(BASE).astype(np.float32)/255; sh=np.ones(base.shape[:2],np.float32)
    for f,b in SHADOW: sh=np.minimum(sh,shadow(f,base,b))
    img=duotone(base*sh[...,None]**2.0,**DUO)
    for f in T3: a=fg(f)[...,None]; img=img*(1-a)+np.clip(frame(f).astype(np.float32)/255*1.08+.015,0,1)*a
    return img
GLOSS=dict(rough=.55,amb=.10,lights=(4.6,.9,2.4)); MAT_BODY=GLOSS                # material and lights of the bags; v6 gives the body a matte one
def draw(P,f,items,al,edge,ew,mat=GLOSS):
    """Blend one shaded group into the crop P, rendering only the window that it covers."""
    u=np.concatenate([project(v,f) for v,_,_ in items]); b=[max(u[:,0].min()-14,BOX[0]),max(u[:,1].min()-14,BOX[1]),min(u[:,0].max()+14,BOX[2]),min(u[:,1].max()+14,BOX[3])]
    i=[int(round((b[0]-BOX[0])*S)),int(round((b[1]-BOX[1])*S)),int(round((b[2]-BOX[0])*S)),int(round((b[3]-BOX[1])*S))]; b=(BOX[0]+i[0]/S,BOX[1]+i[1]/S,BOX[0]+i[2]/S,BOX[1]+i[3]/S)
    rgb,a,_=layer(items,f,b,S,**mat); w=P[i[1]:i[1]+rgb.shape[0]//2,i[0]:i[0]+rgb.shape[1]//2]; P[i[1]:i[1]+w.shape[0],i[0]:i[0]+w.shape[1]]=over(w,np.clip(rgb,0,1),a,al,edge,ew)
def pano():
    c=OUTD/"scene.npy"; img=np.load(c).astype(np.float32) if c.exists() else scene_photo()
    if not c.exists(): np.save(c,img.astype(np.float16))
    P=crop((img.clip(0,1)*255).astype(np.uint8),BOX,S).astype(np.float32)/255; Image.fromarray((P*255).astype(np.uint8)).save(OUTD/"pano_photo.png")
    for f in T3:
        draw(P,f,[(body_v("ours",f),FACES,BLUE)],.80,INK,1,MAT_BODY); draw(P,f,[(bag_v("ours",f),BAG.faces,BLUE_B)],.85,INK,2); draw(P,f,[(bag_v("ih",f),BAG.faces,GOLD)],.93,BROWN,2)
    Image.fromarray((P.clip(0,1)*255).astype(np.uint8)).save(OUTD/"pano.png"); print("pano",P.shape)
IN=(200,.33,2.6)                                                             # frame, canvas units per video pixel, output pixels per video pixel
def inputs():
    """Cut-out of the instrumented person and bag on a transparent ground."""
    f,k,s=IN; a=fg(f); ys,xs=np.where(a>.4); b=(xs.min()-6,ys.min()-6,xs.max()+7,ys.max()+7); c=crop(frame(f),b,s).astype(np.float32)/255; m=crop((a*255).astype(np.uint8),b,s).astype(np.float32)/255
    m=smooth(ndi.gaussian_filter(m,1.0),.42,.86); c=np.clip((c*1.16+.02)**.93,0,1); Image.fromarray((np.dstack([c,m]).clip(0,1)*255).astype(np.uint8),"RGBA").save(OUTD/"input.png")
    J=GT["position_global_full_gt_world"].numpy()[f]; mk={n:((project(J[i],f)-np.array(b[:2]))*k).round(1).tolist() for n,i in dict(pelvis=0,l_shin=4,r_shin=5,l_foot=7,r_foot=8,head=15,l_wrist=20,r_wrist=21).items()}
    print("input",m.shape,"units",round((b[2]-b[0])*k,1),round((b[3]-b[1])*k,1),"box",b); return dict(box=[int(v) for v in b],scale=k,size=[(b[2]-b[0])*k,(b[3]-b[1])*k],marks=mk)
STRIP_RGB={n:["#e6eaef","#3a9e8f","#8d6bb8","#2f3b4a"] for n in ("video","ih","ours")}           # none, left, right, both
def strips(W=248,H=14,G=3):
    """Contact states of the whole capture as run-length bars."""
    T=1712; ref=np.zeros(T,int)
    for a,b,s in [(103,347,2),(347,600,1),(600,897,2),(897,1272,1),(1509,1636,1)]: ref[a:b]=s
    st=lambda c:(c[:,0]>.5)+2*(c[:,1]>.5); Q={"video":ref,"ih":st(C["ih"]),"ours":st(C["ours"])}; o=""
    for r,(n,s) in enumerate(Q.items()):
        y=r*(H+G); ch=np.flatnonzero(s[1:]!=s[:-1])+1; A,B=np.r_[0,ch],np.r_[ch,T]; o+=f'<g id="{n}">'
        for k in range(4):
            if (s==k).any(): o+=f'<path fill="{STRIP_RGB[n][k]}" d="'+"".join(f"M{a*W/T:.2f} {y}H{b*W/T:.2f}V{y+H}H{a*W/T:.2f}Z" for a,b in zip(A,B) if s[a]==k)+'"/>'
        o+="</g>"; print(n,"switches",len(ch))
    (OUTD/"strips.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{3*H+2*G}" viewBox="0 0 {W} {3*H+2*G}">{o}</svg>'); return dict(W=W,ticks={str(f):round(f/T*W,1) for f in T3})
def geometry():
    """Canvas coordinates of everything that the vector annotations refer to."""
    J=GT["position_global_full_gt_world"].numpy(); o={}
    for f in T3:
        r=o[str(f)]={}
        for m in ("ih","ours"):
            v=unit(bag_v(m,f),f); r[m]=dict(bag=v.mean(0).round(1).tolist(),bag_box=[*v.min(0).round(1).tolist(),*v.max(0).round(1).tolist()],palms=[unit(PALM[m][f][s]+shift(m,f),f).round(1).tolist() for s in (0,1)],gap_LR=[round(gap(m,f,s),1) for s in (0,1)],contact_LR=C[m][f][:2].round(2).tolist())
        u=unit(body_v("ours",f),f); r["body_box"]=[*u.min(0).round(1).tolist(),*u.max(0).round(1).tolist()]; ys,xs=np.where(masks(f)[0]>.5); r["person_box"]=[round(float(a),1) for a in ((xs.min()-BOX[0])*U+X0,(ys.min()-BOX[1])*U+Y0,(xs.max()-BOX[0])*U+X0,(ys.max()-BOX[1])*U+Y0)]
    g=GAPF; v=S0@ROT[g].T+OBJ['ih'][g]; q=PALM['ih'][g][0]; n=v[np.linalg.norm(v-q,axis=1).argmin()]; o[f'gap_{g}']=[unit(p+shift('ih',g),g).round(1).tolist() for p in (q,n)]+[round(float(np.linalg.norm(n-q)*100),1)]
    k=S0.mean(0); o["drift"]={m:[unit(ROT[g]@k+OBJ[m][g]+shift(m,1706),1706).round(1).tolist() for g in range(REST,1707)] for m in ("ih","ours")}; o["drift_cm"]={m:round(float(np.linalg.norm(OBJ[m][1706]-OBJ[m][REST])*100),1) for m in ("ih","ours")}; return o
if __name__=="__main__":
    todo=PARTS or ["pano","input","strips","geometry"]; G=V5/"geometry.json"
    if "pano" in todo: pano()
    for n,fn in (("input",inputs),("strips",strips),("geometry",geometry)):
        if n in todo: (V5/f"geo_{n}.json").write_text(json.dumps(fn(),indent=1))
