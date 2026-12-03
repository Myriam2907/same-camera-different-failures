import pandas as pd, numpy as np
from PIL import Image
R="/home/user1/Do_with_collected_data/scdf/results_continuation/"; L=R+"m1v2_1_lane/renders/"
man=pd.read_csv(R+"m1v2_1_lane/frozen/route_manifest.csv"); px=pd.read_csv(R+"m1v2_1_lane/analysis/LG3_pixel.csv")
def g(p): return np.asarray(Image.open(p).convert("RGB"),dtype=np.float64)/255@np.array([.299,.587,.114])
start={}
rows=[]
for r in man.itertuples():
  for fog in (0,60):
    f={s:int(pd.read_csv(f"{L}{r.route}/fog{fog:02d}/session_{s}/frames_rendered.csv").frame.iloc[0]) for s in "AB"}
    if r.town not in start: start[r.town]=f
    el={s:f[s]-start[r.town][s] for s in "AB"}
    v_low=[];v_full=[]
    for k in range(0,100,2):
      a=g(f"{L}{r.route}/fog{fog:02d}/session_A/{k:03d}.png"); b=g(f"{L}{r.route}/fog{fog:02d}/session_B/{k:03d}.png")
      v_full.append(np.abs(a-b).mean()); v_low.append(np.abs(a[360:]-b[360:]).mean())
    p=px[(px.route==r.route)&(px.fog==fog)].iloc[0]
    rows.append(dict(route=r.route,role=r.analysis_role,fog=fog,elapsed_A=el["A"],elapsed_B=el["B"],d_elapsed_ticks=el["A"]-el["B"],
        p95_full=round(float(np.quantile(v_full,.95)),5),recomputed_matches=bool(abs(np.quantile(v_full,.95)-p.p95_mean_abs_dgrey)<1e-9),
        p95_lower_half=float(f"{np.quantile(v_low,.95):.2e}"),max_lower_half=float(f"{np.max(v_low):.2e}"),LG3=p["pass"]))
D=pd.DataFrame(rows); pd.set_option("display.width",250)
print(D.to_string(index=False))
D.to_csv("/tmp/scdf_audit_lg3/lg3_elapsed_table.csv",index=False)
f0=D[D.fog==0]
print("fog0: fail & d!=0",((~f0.LG3)&(f0.d_elapsed_ticks.abs()>10)).sum(),"pass & d!=0",((f0.LG3)&(f0.d_elapsed_ticks.abs()>10)).sum(),
      "fail & d~0",((~f0.LG3)&(f0.d_elapsed_ticks.abs()<=10)).sum(),"pass & d~0",((f0.LG3)&(f0.d_elapsed_ticks.abs()<=10)).sum())
