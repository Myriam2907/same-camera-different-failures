import numpy as np
from PIL import Image
R="/home/user1/Do_with_collected_data/scdf/results_continuation/m1v2_1_lane/renders/"
def rgb(p): return np.asarray(Image.open(p).convert("RGB"),dtype=np.float64)/255
for route in ["I035_Town04_mild_curve","I049_Town04_curve","I057_Town04_strong_curve"]:
    best=None
    for k in range(0,100,2):
        a=rgb(f"{R}{route}/fog00/session_A/{k:03d}.png"); b=rgb(f"{R}{route}/fog00/session_B/{k:03d}.png")
        d=(a-b)@np.array([.299,.587,.114]); low=d[360:]
        if best is None or np.abs(low).mean()>best[0]: best=(np.abs(low).mean(),k,a,b,d)
    m,k,a,b,d=best
    low=d[360:]
    print(route,"pose",k,"lower abs",round(m,5),"lower signed",round(float(low.mean()),5),"frac lower px |d|>2/255",round(float((np.abs(low)>2/255).mean()),3))
    vis=np.clip(np.abs(d)*20,0,1)
    Image.fromarray((np.concatenate([a,b,np.stack([vis]*3,-1)],0)[::2,::2]*255).astype(np.uint8)).save(f"/tmp/scdf_audit_lg3/panel_low_{route}_{k:03d}.png")
