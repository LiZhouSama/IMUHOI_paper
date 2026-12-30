"""Tiny vector scene used for the teaser layout: one element list, two emitters (SVG for a local preview, JSON for the Figma builder).

Coordinates are canvas units (504 = single column at 2x). Text is placed by its baseline.
"""
import base64, html, json, subprocess, tempfile
from pathlib import Path
ASC=.905                                                                    # Arimo ascent / em
class Scene:
    def __init__(s,W,H): s.W,s.H=W,H; s.e=[]; s.g=[]
    def add(s,**k): k["g"]="/".join(s.g); s.e.append(k); return k
    def rect(s,x,y,w,h,fill=None,op=1,stroke=None,sw=1,r=0,name="rect",**k): return s.add(t="rect",x=x,y=y,w=w,h=h,fill=fill,op=op,stroke=stroke,sw=sw,r=r,name=name,**k)
    def circle(s,cx,cy,r,fill=None,op=1,stroke=None,sw=1,blur=0,name="circle",dash=None): return s.add(t="ell",x=cx-r,y=cy-r,w=2*r,h=2*r,fill=fill,op=op,stroke=stroke,sw=sw,blur=blur,name=name,dash=dash)
    def path(s,d,stroke=None,sw=1,fill=None,op=1,dash=None,cap="round",name="path"): return s.add(t="path",d=d,stroke=stroke,sw=sw,fill=fill,op=op,dash=dash,cap=cap,name=name)
    def line(s,x0,y0,x1,y1,stroke,sw=1,**k): return s.path(f"M {x0:.2f} {y0:.2f} L {x1:.2f} {y1:.2f}",stroke,sw,**k)
    def text(s,x,y,runs,size=13,fill="#1e2d41",bold=False,align="left",name=None,halo=0):
        """runs: a string or [(string, colour, bold)]; y is the baseline."""
        runs=[(runs,fill,bold)] if isinstance(runs,str) else runs; return s.add(t="text",x=x,y=y,runs=runs,size=size,align=align,halo=halo,name=name or "".join(r[0] for r in runs))
    def image(s,x,y,w,h,href,name="img",r=0,stroke=None,sw=.8): return s.add(t="img",x=x,y=y,w=w,h=h,href=str(href),name=name,r=r,stroke=stroke,sw=sw)
    def svg(s,embed=True):
        o=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{s.W}" height="{s.H}" viewBox="0 0 {s.W} {s.H}" font-family="Arimo,Liberation Sans,Arial"><rect width="{s.W}" height="{s.H}" fill="#fff"/>']; n=0
        for e in s.e:
            st=(f' stroke="{e["stroke"]}" stroke-width="{e.get("sw",1)}"' if e.get("stroke") else "")+(f' stroke-dasharray="{e["dash"]}"' if e.get("dash") else ""); fi=f' fill="{e["fill"]}"' if e.get("fill") else ' fill="none"'; op=f' opacity="{e["op"]}"' if e.get("op",1)!=1 else ""
            if e["t"]=="rect": o.append(f'<rect x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" rx="{e["r"]}"{fi}{st}{op}/>')
            elif e["t"]=="ell":
                f=""
                if e["blur"]: n+=1; o.append(f'<filter id="b{n}" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="{e["blur"]/2}"/></filter>'); f=f' filter="url(#b{n})"'
                o.append(f'<ellipse cx="{e["x"]+e["w"]/2}" cy="{e["y"]+e["h"]/2}" rx="{e["w"]/2}" ry="{e["h"]/2}"{fi}{st}{op}{f}/>')
            elif e["t"]=="path": o.append(f'<path d="{e["d"]}"{fi}{st}{op} stroke-linecap="{e["cap"]}" stroke-linejoin="round"/>')
            elif e["t"]=="img":
                n+=1; h=e["href"]; h="data:image/png;base64,"+base64.b64encode(Path(h).read_bytes()).decode() if embed else Path(h).as_uri()
                c=""
                if e["r"]: o.append(f'<clipPath id="c{n}"><rect x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" rx="{e["r"]}"/></clipPath>'); c=f' clip-path="url(#c{n})"'
                o.append(f'<image x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" preserveAspectRatio="none" xlink:href="{h}"{c}/>')
                if e["stroke"]: o.append(f'<rect x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" rx="{e["r"]}" fill="none"{st}/>')
            elif e["t"]=="text":
                a={"left":"start","center":"middle","right":"end"}[e["align"]]; o.append(f'<text x="{e["x"]}" y="{e["y"]}" font-size="{e["size"]}" text-anchor="{a}" xml:space="preserve"'+(f' paint-order="stroke" stroke="#ffffff" stroke-width="{2*e["halo"]}" stroke-linejoin="round"' if e.get("halo") else "")+">"+"".join(f'<tspan fill="{c}"{" font-weight=%s700%s"%(chr(34),chr(34)) if b else ""}>{html.escape(t)}</tspan>' for t,c,b in e["runs"])+"</text>")
        return "\n".join(o)+"</svg>"
    def json(s,out): Path(out).write_text(json.dumps(dict(W=s.W,H=s.H,e=s.e),ensure_ascii=False))
    def png(s,out,scale=2.4):
        """Render with headless Chrome."""
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.html"; p.write_text(f'<html><head><meta charset="utf-8"></head><body style="margin:0;background:#fff">{s.svg()}</body></html>',encoding="utf8")
            r=subprocess.run(["google-chrome","--headless=new","--no-sandbox","--disable-gpu","--hide-scrollbars",f"--user-data-dir={d}/u",f"--force-device-scale-factor={scale}",f"--window-size={int(s.W)},{int(s.H)}",f"--screenshot={out}",p.as_uri()],capture_output=True,text=True,timeout=90)
        if not Path(out).exists(): raise RuntimeError(r.stderr[-800:])
