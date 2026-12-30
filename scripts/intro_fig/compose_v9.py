"""Layout of teaser v9: one element list for the local preview (PNG) and for the Figma builder (JSON). compose_v9.py [out.png] [scale]"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import ImageFont
from scene import Scene
OUT=Path(__file__).resolve().parents[2]/"outputs/intro_fig_20261223"; V=OUT/"v9"; L=json.loads((V/"geo_lineup.json").read_text()); P=json.loads((V/"geo_photo.json").read_text()); N=json.loads((V/"numbers.json").read_text()); ST=json.loads((V/"strips.json").read_text())
INK,HL,BL,GO,GR,RED,TK="#1e2d41","#17457f","#1f5fb0","#a85f00","#4d5b6b","#c02638","#24405f"; RING,ROBJ,DISC,RULE="#2b84f0","#f0a30a","#b8c5d5","#b3c0ce"
W=504; PPM=230.
def tw(t,size,bold=False,_c={}):
    """Text width in canvas units (Liberation Sans has the metrics of Arimo)."""
    if bold not in _c: _c[bold]=ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-%s.ttf"%("Bold" if bold else "Regular"),1000)
    return _c[bold].getlength(t)*size/1000
def head(S,x,y,l,t): S.text(x,y,([(f"({l}) ",HL,True)] if l else [])+[(t,INK,True)],14.5,name=f"({l}) {t}" if l else t)
def person(S,x,y,k):
    """Input cut-out of v6 with the ring positions that were adjusted by hand in Figma."""
    S.image(x,y,70.8*k,161.5*k,OUT/"v6/input.png","img/input person and bag"); r=4.4*.82
    for n,(a,b) in dict(head=(31.3,9.3),r_forearm=(4.8,78.9),l_forearm=(60.2,67.5),pelvis=(30.1,66.5),r_lower_leg=(25.5,119.2),l_lower_leg=(50.1,114.1),object=(69.3,98.3)).items():
        c=ROBJ if n=="object" else RING; S.circle(x+a*k,y+b*k,r*1.42,c,.42,blur=3,name=f"glow/{n}"); S.circle(x+a*k,y+b*k,r,stroke=c,sw=1.5,name=f"imu/{n}")
    S.circle(x+31.3*k,y+20.1*k,6.8*k,DISC,name="face circle/input")
NAME=dict(carry="Carry",swing="Swing",lift="Overhead lift",sweep="Sweep"); CHIP={"L":("#1d55b8","#ffffff"),"R":("#a9c8f5",TK),"L+R":("#0a2558","#ffffff")}
def lineup(S,x0,x1,yb,yl,um,inner=(-3,-2,-4,-6),lift=(0,0,0,20)):
    """Pairs of cut-out and reconstruction on a common ground; the free width goes between the pairs."""
    k=um/PPM; M=tuple(NAME); w={}
    for m,i in zip(M,inner):
        a,b=L[f"{m}_real"],L[f"{m}_recon"]; w[m]=((a["ext"][2]-a["ext"][0])*k,(b["ext"][2]-b["ext"][0])*k,i)
    free=(x1-x0-sum(a+b+i for a,b,i in w.values()))/(len(M)-1); print("pair widths",{m:round(sum(v)) for m,v in w.items()},"gap",round(free,1)); x=x0
    for m,dy in zip(M,lift):
        a,b,i=w[m]; c=x+(a+b+i)/2
        for n,X in (("recon",x+a+i),("real",x)):
            g=L[f"{m}_{n}"]; y=yb-dy; S.image(X-g["ext"][0]*k,y-g["foot"][1]*k,g["size"][0]*k,g["size"][1]*k,V/f"{m}_{n}.png",f"img/{m} {n}")
            if n=="real": S.circle(X+(g["face"][0]-g["ext"][0])*k,y+(g["face"][1]-g["foot"][1])*k,g["face_r"]*k,DISC,name=f"face circle/{m}")
        t="+".join(q for q in L[f"{m}_recon"]["hands"] if q); col=CHIP[t]; cw=tw(t,9.5,True)+6.5; w_=tw(NAME[m],13); q=c-(cw+4.5+w_)/2
        S.rect(q,yl-10.2,cw,12.4,col[0],r=2.8,name=f"hand/{t}"); S.text(q+cw/2,yl-.6,t,9.5,col[1],True,"center",name=f"hand {t}"); S.text(q+cw+4.5,yl,NAME[m],13,INK); x+=a+b+i+free
def pill(S,x,y,t,w=45): S.rect(x,y,w,15.5,"#ffffff",.94,TK,1,7.75,name=f"pill {t}"); S.text(x+w/2,y+11.9,t,12,TK,True,"center",name=f"time {t}")
def note(S,x,y,*lines):
    """Red two-line label centred at x, first baseline y."""
    for i,t in enumerate(lines): S.text(x,y+13.6*i,t,12.5,RED,True,"center",halo=1.1)
def photo(S,x,y,w):
    h=w*745/1476; S.image(x,y,w,h,V/"photo.png","img/time-lapse overlay",r=3,stroke="#c2cfde"); at=lambda p: (x+p[0]*w,y+p[1]*w)
    a,b=map(at,P["gap"]); d=np.subtract(b,a); print("gap",a,b)
    for c,sw,n in (("#ffffff",3.4,"gap casing"),(RED,1.6,"gap")): S.line(*a,*b,c,sw,dash=None if c=="#ffffff" else "3.2 2.6",cap="round" if c=="#ffffff" else "butt",name=n)
    q=at(P["palms_446"]["ours"][1]); S.circle(q[0]-1,q[1]+3,12.5,stroke=RED,sw=1.6,dash="3.2 2.6",name="wrong hand")
    D=[at(p) for p in P["drift"]["ih"]]; s,e=D[0],D[-1]; v=np.subtract(e,s); v=v/np.linalg.norm(v); n=np.array([-v[1],v[0]]); hd=[tuple(np.array(e)-v*5+n*3.6*k) for k in (1,-1)]
    for c,sw in (("#ffffff",3.6),(RED,1.7)): S.line(*s,*e,c,sw,dash=None if c=="#ffffff" else "3.2 2.6",cap="round" if c=="#ffffff" else "butt",name="drift casing" if c=="#ffffff" else "drift"); S.path(f"M {hd[0][0]:.2f} {hd[0][1]:.2f} L {e[0]:.2f} {e[1]:.2f} L {hd[1][0]:.2f} {hd[1][1]:.2f}",c,sw+.2,name="drift head")
    S.circle(*s,2.5,RED,stroke="#ffffff",sw=.9,name="drift start"); p=lambda u,v: (x+u*w/360,y+v*w/360)
    S.line(*p(142.5,61.5),*p(136.8,94),RED,.9,name="leader"); note(S,*p(144.5,43.5),f"{N['gap_cm']:.0f} cm","gap"); note(S,*p(164.5,109),"wrong","hand"); note(S,*p(247,39.5),f"{N['drift_cm']['ih']:.0f} cm","drift")
    for u,v,t in ((124,162.5,"16.9 s"),(177.5,151,"14.9 s"),(269,130,"56.9 s")): pill(S,*p(u,v),t)
    return at,h
def paths(S,x,y,w,h):
    T=OUT.parents[1]/"outputs/IMUHOI++/RNN_cano/bev_traj_20261122/hodome"; Q={}
    for m in ("imuhoi","ours"):
        z=np.load(T/f"{m}.npz"); o=z["offsets"]; i=[str(n) for n in z["seq_name"]].index("subject09_pan"); Q[m]=z["obj_pred"][o[i]:o[i+1]][:,[0,2]]; Q["gt"]=z["obj_gt"][o[i]:o[i+1]][:,[0,2]]
    N["path_err_cm"]={}; A=np.concatenate(list(Q.values())); lo,hi=A.min(0),A.max(0); k=min(w/(hi-lo)[0],h/(hi-lo)[1]); ox,oy=x+(w-(hi-lo)[0]*k)/2,y+(h-(hi-lo)[1]*k)/2
    for m,c,sw in (("gt","#1f2a33",1.9),("imuhoi","#e09a10",.9),("ours","#2a78d6",1.5)): q=(Q[m][::3]-lo)*k+[ox,oy]; S.path("M "+" L ".join(f"{a:.1f} {b:.1f}" for a,b in q),c,sw,name=f"path/{m}")
    q=(Q["gt"][0]-lo)*k+[ox,oy]; return q
def strips(S,x,y,w,H=13.5,g=3):
    k=w/ST["T"]
    for i,m in enumerate(("video","ih","ours")):
        S.g.append(f"contact strips/{m}"); Y=y+i*(H+g)
        for s in range(4):
            d="".join(f"M {x+a*k:.2f} {Y:.2f} H {x+b*k:.2f} V {Y+H:.2f} H {x+a*k:.2f} Z " for a,b,q in ST["rows"][m] if q==s)
            if d: S.path(d,fill=ST["rgb"][m][s],name=("none","left","right","both")[s])
        S.g.pop()
    return k
def build():
    S=Scene(W,432); y1=138; rule=lambda y: S.line(0,y,W,y,RULE,.8,name="divider/h")
    S.g=["Input"]; head(S,0,13,"","Input"); person(S,2,19.5,.70)
    S.circle(56,28.9,3.6,stroke=RING,sw=1.5,name="key/body IMU"); S.text(64.5,33.2,"6 body",12.5,BL,True); S.text(64.5,46.7,"IMUs",12.5,BL,True); S.text(58,96,"object",12.5,GO,True); S.text(58,109.5,"IMU",12.5,GO,True)
    S.path("M 90 70.5 L 107 70.5 M 102 65.5 L 107 70.5 L 102 75.5",BL,2.1,name="arrow")
    S.g=["(a) Diverse grasping modes"]; head(S,116,13,"a","Diverse grasping modes"); S.text(W,12.5,[("Video",GR,False),("  |  ","#9fb0c4",False),("IMU-HOI++",BL,True)],12.5,align="right"); lineup(S,117,W-1,113.5,132.5,41.5)
    y=y1+5; S.g=[]; rule(y-2.5); S.g=["(b) Hand-object alignment"]; head(S,0,y+13,"b","Hand–object alignment"); w=360; q=w
    for t,c,f in (("IMU-HOI++",BL,"#1d55b8"),("IMU-HOI",GO,"#e09a10")): q-=tw(t,13,True); S.text(q,y+13,t,13,c,True); q-=13.5; S.rect(q,y+3.7,9.5,9.5,f,r=1.5,name=f"legend/{t}"); q-=11
    at,h=photo(S,.4,y+19.5,w); b=y+19.5+h
    x=374; S.g=["(c) Object path"]; head(S,x,y+13,"c","Object path"); paths(S,x+2,y+22,W-x-4,121); z=y+159
    for i,(n,c,sw,tc,v) in enumerate((("GT","#1f2a33",1.9,GR,None),("IMU-HOI","#e09a10",1.6,GO,"31.2"),("IMU-HOI++","#2a78d6",1.9,BL,"13.9"))):
        S.line(x+1,z-4.3+15*i,x+13,z-4.3+15*i,c,sw,name=f"key/{n}"); S.text(x+18,z+15*i,n,12.5,tc,v is not None); S.text(W,z+15*i,v or "error (cm)",12.5,tc,v is not None,"right")
    y=b+7; S.g=[]; rule(y-2.5); S.g=["(d) Active hand over time"]; head(S,0,y+13,"d","Active hand over time"); q=183
    for t,c in (("left","#5d6c81"),("right","#b6c1ce"),("both","#1b2533")): S.rect(q,y+3.9,9.5,9.5,c,r=1.5,name=f"key/{t}"); S.text(q+13,y+13,t,12.5,GR); q+=13+tw(t,12.5)+9
    S.text(W,y+13,"switches",12.5,GR,align="right"); sx,sw=71,398; k=strips(S,sx,y+20,sw)
    for i,(t,c,v,bo) in enumerate((("Video",GR,"video",False),("IMU-HOI",GO,"ih",True),("IMU-HOI++",BL,"ours",True))): S.text(sx-4,y+31.2+16.5*i,t,12.5,c,bo,"right"); S.text(W,y+31.2+16.5*i,str(N["switches"][v]),12.5,c,True,"right")
    for f,t,dx in ((446,"14.9 s",-46),(508,"16.9 s",1),(1706,"56.9 s",-44)): X=sx+f*k; S.line(X,y+18,X,y+76,TK,1.1,name=f"tick {t}"); pill(S,X+dx,y+71.5,t)
    S.H=round(y+88); return S,at
def export(S):
    """Files for the Figma builder: big vectors as SVG (imported as editable paths), everything else as one compact ordered list."""
    big=lambda e: e["t"]=="path" and (e["name"].startswith("path/") or "contact strips" in e["g"]); f=lambda v: round(float(v),2); pal=[]; col=lambda c: -1 if c is None else (pal.index(c) if c in pal else (pal.append(c),len(pal)-1)[1])
    for key,n in (("path/","paths"),("strip","strips")):
        q=[e for e in S.e if big(e) and (e["name"].startswith("path/"))==(key=="path/")]; o=[f'<path id="{e["g"].split("/")[-1]+"/"+e["name"] if key=="strip" else e["name"]}" d="{e["d"]}" fill="{e["fill"] or "none"}"'+(f' stroke="{e["stroke"]}" stroke-width="{e["sw"]}" stroke-linecap="round" stroke-linejoin="round"' if e["stroke"] else "")+"/>" for e in q]
        (V/f"{n}.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{S.W}" height="{S.H}" viewBox="0 0 {S.W} {S.H}">'+"".join(o)+"</svg>")
    G=[]; o=[]
    for e in S.e:
        g=e["g"].split("/")[0]; G+=[g]*(g not in G); g=G.index(g)
        if big(e):
            if not o or o[-1]!=["B",g]: o.append(["B",g])
        elif e["t"]=="text": o.append(["T",g,f(e["x"]),f(e["y"]),e["size"],e["align"][0],[[t,col(c),int(b)] for t,c,b in e["runs"]]]+([e["halo"]] if e["halo"] else []))
        elif e["t"]=="rect": o.append(["R",g,e["name"],f(e["x"]),f(e["y"]),f(e["w"]),f(e["h"]),col(e["fill"]),e["op"],col(e["stroke"]),e["sw"],e["r"]])
        elif e["t"]=="ell": o.append(["C",g,e["name"],f(e["x"]+e["w"]/2),f(e["y"]+e["h"]/2),f(e["w"]/2),col(e["fill"]),e["op"],col(e["stroke"]),e["sw"],e["blur"],e["dash"] or 0])
        elif e["t"]=="path": o.append(["P",g,e["name"],e["d"],col(e["stroke"]),e["sw"],e["dash"] or 0,e["cap"][0]])
        elif e["t"]=="img": o.append(["I",g,e["name"],f(e["x"]),f(e["y"]),f(e["w"]),f(e["h"]),e["r"],col(e["stroke"]),e["href"].split("/")[-1]])
    (V/"figma.json").write_text(json.dumps(dict(W=S.W,H=S.H,pal=pal,groups=G,e=o),ensure_ascii=False,separators=(",",":")))
if __name__=="__main__":
    S,_=build(); out=sys.argv[1] if len(sys.argv)>1 else str(V/"preview.png"); export(S); S.png(out,float(sys.argv[2]) if len(sys.argv)>2 else 2.4); print(S.W,S.H,len(S.e),"elements")
