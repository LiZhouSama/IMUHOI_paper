"""Zoomed video / IMU-HOI / IMU-HOI++ triplets for chosen frames. usage: zoom_gap_frame.py out.png cx,y0,h f1 f2 ..."""
import sys; A=sys.argv[1:]; sys.argv=["x","none"]
from render_intro import *
S0=trimesh.sample.sample_surface(BAG,6000,seed=0)[0]
C={"ours":D["ours"]["pred_contact"].numpy(),"ih":D["ih"]["contact_prob"].numpy()}
cx,y0,h=map(int,A[1].split(",")); fs=[int(a) for a in A[2:]]; w=int(h*.8); sh=Image.new("RGB",(len(fs)*330,3*412),"white"); d=ImageDraw.Draw(sh)
for k,f in enumerate(fs):
    sh.paste(video(f,(cx-w//2,y0,cx-w//2+w,y0+h)).resize((324,405)),(k*330,0))
    for j,m in enumerate(("ih","ours")):
        q=ROOT[m][f]; sh.paste(render(m,f,324,405,center=np.array([q[0],.93,q[2]]),dist=4.2,h=.55,yfov=25,ss=1,plain=(.957,.965,.973))[0],(k*330,(j+1)*412))
        g=[np.linalg.norm(S0@ROT[f].T+OBJ[m][f]-PALM[m][f][s],axis=1).min()*100 for s in (0,1)]
        t=f"f{f} {m} gap L{g[0]:.0f} R{g[1]:.0f}cm  p L{C[m][f][0]:.2f} R{C[m][f][1]:.2f}"; d.text((k*330+4,(j+1)*412+3),t,fill="red"); print(t)
sh.save(A[0])
