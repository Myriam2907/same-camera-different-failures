import numpy as np, pandas as pd, glob, os
from PIL import Image
R="/home/user1/Do_with_collected_data/scdf/results_continuation/"
L=R+"m1v2_1_lane/renders/"; G=R+"m1v2_r2/renders/lane_g1/"
def g(p): return np.asarray(Image.open(p).convert("RGB"),dtype=np.float64)/255@np.array([.299,.587,.114])
def stats(x,y):
    d=np.abs(x-y); m=d>2/255
    if m.sum()==0: return dict(mean=d.mean(),frac=0.0)
    ys,xs=np.nonzero(m)
    return dict(mean=round(d.mean(),5),frac=round(m.mean(),4),ytop=int(ys.min()),ymed=int(np.median(ys)),ybot=int(ys.max()),xmin=int(xs.min()),xmax=int(xs.max()),
                upper_share=round((ys<360).mean(),3))
for route in ["I045_Town04_curve","I098_Town05_strong_curve","I009_Town03_strong_curve","I032_Town04_mild_curve","I132_Town06_curve"]:
    A=f"{L}{route}/fog00/session_A/"; B=f"{L}{route}/fog00/session_B/"
    r2s=sorted(glob.glob(f"{G}{route}/fog00/*/"))
    names=sorted(os.path.basename(p)[:3] for p in glob.glob(A+"[0-9][0-9][0-9].png"))
    common=[n for n in names if os.path.exists(r2s[0]+n+".png")] if r2s else []
    print("==",route,"r2 sessions",[p.split("/")[-2] for p in r2s],"common poses",len(common))
    for n in (common[:2]+common[-1:] if common else names[:3]):
        out={"pose":n,"AvB":stats(g(A+n+".png"),g(B+n+".png"))}
        if common:
            r=g(r2s[0]+n+".png"); out["Av_r2"]=stats(g(A+n+".png"),r); out["Bv_r2"]=stats(g(B+n+".png"),r)
        print(out)
