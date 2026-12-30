"""Teaser v4 (compact): two video / IMU-HOI / IMU-HOI++ triplets on a plain ground, plus thin contact strips."""
import sys; sys.argv=["x","none"]
from render_intro import *
F=OUT/"v4"; F.mkdir(exist_ok=True); meta={}; BG=(.957,.965,.973); PW,PH=81,128
COL["ih"]=((.93,.68,.33),(.66,.32,.04)); COL["ours"]=((.38,.62,.90),(.04,.20,.52))
# (a) bag in the wrong hand (back view); (b) bag left behind while the left hand lifts. Both frames agree with the video in bag orientation.
from scipy.spatial import cKDTree
S0=trimesh.sample.sample_surface(BAG,20000,seed=0)[0]; C={"ours":D["ours"]["pred_contact"].numpy(),"ih":D["ih"]["contact_prob"].numpy()}
for k,f,cx,y0,h,dx in (("a",1156,1181,250,625,-.02),("b",1530,1425,262,520,.17)):
    w=h*PW/PH; video(f,tuple(int(round(v)) for v in (cx-w/2,y0,cx+w/2,y0+h))).resize((PW*8,PH*8),Image.LANCZOS).save(F/f"{k}_video.png")
    for m in ("ih","ours"):
        q=ROOT[m][f]; im,pr=render(m,f,PW*8,PH*8,center=np.array([q[0],.865,q[2]])+RIGHT*dx,dist=4.2,h=.55,yfov=25.5,plain=BG); im.save(F/f"{k}_{m}.png")
        t=cKDTree(S0@ROT[f].T+OBJ[m][f]); meta[f"{k}_{m}"]={"frame":f,"gap_cm_LR":[round(float(t.query(PALM[m][f][s])[0])*100,1) for s in (0,1)],"p_LR":[round(float(v),2) for v in C[m][f][:2]]}
json.dump(meta,open(F/"meta.json","w"),indent=1)
ref=np.zeros(1712,int)
for a,b,s in [(103,347,2),(347,600,1),(600,897,2),(897,1272,1),(1509,1636,1)]: ref[a:b]=s
st=lambda c:(c[:,0]>.5)+2*(c[:,1]>.5)
S={"ref":ref,"ih":st(D["ih"]["contact_prob"].numpy()),"ours":st(D["ours"]["pred_contact"].numpy())}; SW=350; CFG=["#e6e9ed","#3a9e8f","#8d6bb8","#2f3b4a"]
def g(s,y):
    ch=np.flatnonzero(s[1:]!=s[:-1])+1; A,B=np.r_[0,ch],np.r_[ch,1712]
    return "".join(f'<path fill="{CFG[k]}" d="'+"".join(f"M{a*SW/1712:.2f} {y}H{b*SW/1712:.2f}V{y+11}H{a*SW/1712:.2f}Z" for a,b in zip(A,B) if s[a]==k)+'"/>' for k in range(4) if (s==k).any())
open(F/"strips.svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{SW}" height="43" viewBox="0 0 {SW} 43">'+"".join(g(S[m],y) for m,y in (("ref",0),("ih",16),("ours",32)))+"</svg>")
print(json.dumps(meta)); P=Image.new("RGB",(6*330,512),"white")
for i,k in enumerate([a+"_"+m for a in "ab" for m in ("video","ih","ours")]): P.paste(Image.open(F/f"{k}.png").resize((324,512)),(i*330,0))
P.save(F/"preview.png")
