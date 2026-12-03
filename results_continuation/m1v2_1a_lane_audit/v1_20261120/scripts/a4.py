import numpy as np
from PIL import Image
R="/home/user1/Do_with_collected_data/scdf/results_continuation/"
def rgb(p): return np.asarray(Image.open(p).convert("RGB"),dtype=np.float64)/255
def g(x): return x@np.array([.299,.587,.114])
out=[]
for route,pose in [("I045_Town04_curve","098"),("I098_Town05_strong_curve","006"),("I132_Town06_curve","098")]:
    a=rgb(f"{R}m1v2_1_lane/renders/{route}/fog00/session_A/{pose}.png"); b=rgb(f"{R}m1v2_1_lane/renders/{route}/fog00/session_B/{pose}.png")
    r=rgb(f"{R}m1v2_r2/renders/lane_g1/{route}/fog00/session_A/{pose}.png")
    for nm,x,y in (("AvB",a,b),("Avr2",a,r)):
        d=g(x)-g(y)
        bands=[round(float(np.abs(d[i:i+120]).mean()),5) for i in range(0,720,120)]
        print(route,pose,nm,"signed_mean",round(float(d.mean()),5),"abs_by_120row_band",bands, "corr_signed_vs_abs", round(abs(d.mean())/max(np.abs(d).mean(),1e-9),3))
    vis=np.clip(np.abs(g(a)-g(b))*20,0,1)
    panel=np.concatenate([a,b,np.stack([vis]*3,-1)],0)
    Image.fromarray((panel[::2,::2]*255).astype(np.uint8)).save(f"/tmp/scdf_audit_lg3/panel_{route}_{pose}.png")
