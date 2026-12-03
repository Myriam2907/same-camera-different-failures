import pandas as pd, numpy as np, glob, os
R="/home/user1/Do_with_collected_data/scdf/results_continuation/"
L=R+"m1v2_1_lane/renders/"
px=pd.read_csv(R+"m1v2_1_lane/analysis/LG3_pixel.csv")
g1=pd.read_csv(R+"m1v2_r2/analysis/lane_g1_routes.csv")
man=pd.read_csv(R+"m1v2_1_lane/frozen/route_manifest.csv")
rows=[]
for r in man.itertuples():
  for fog in (0,60):
    a=pd.read_csv(f"{L}{r.route}/fog{fog:02d}/session_A/frames_rendered.csv"); b=pd.read_csv(f"{L}{r.route}/fog{fog:02d}/session_B/frames_rendered.csv")
    m=a.merge(b,on="name",suffixes=("_a","_b"))
    rg=glob.glob(f"{R}m1v2_r2/renders/lane_g1/{r.route}/fog{fog:02d}/*/frames_rendered.csv")
    rf=[pd.read_csv(x).frame.iloc[0] for x in sorted(rg)]
    p=px[(px.route==r.route)&(px.fog==fog)].iloc[0]
    gg=g1[g1.route==r.route]
    rows.append(dict(route=r.route,half=r.half,fog=fog,frameA0=int(a.frame.iloc[0]),frameB0=int(b.frame.iloc[0]),dframe=int(a.frame.iloc[0]-b.frame.iloc[0]),
      dframe_mod=None, same_sha=int((m.png_sha256_a==m.png_sha256_b).sum()),poseMax=float(np.max(np.abs(m[["cam_x_a","cam_y_a","cam_z_a"]].values-m[["cam_x_b","cam_y_b","cam_z_b"]].values))),
      p95=round(p.p95_mean_abs_dgrey,5),pass_=p["pass"],r2_frames=rf,r2_p95=float(gg[f"p95_fog{fog}"].iloc[0]) if len(gg) else None))
D=pd.DataFrame(rows).drop(columns="dframe_mod")
pd.set_option("display.width",250); pd.set_option("display.max_rows",100)
print(D.to_string(index=False))
print(g1.columns.tolist())
