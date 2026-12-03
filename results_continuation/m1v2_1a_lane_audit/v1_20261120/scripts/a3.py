import pandas as pd, numpy as np, glob
R="/home/user1/Do_with_collected_data/scdf/results_continuation/"
for route in ["I032_Town04_mild_curve","I045_Town04_curve","I132_Town06_curve"]:
    a=pd.read_csv(f"{R}m1v2_1_lane/renders/{route}/fog00/session_A/frames_rendered.csv")
    r=pd.read_csv(f"{R}m1v2_r2/renders/lane_g1/{route}/fog00/session_A/frames_rendered.csv")
    m=a.merge(r,on="name",suffixes=("_v21","_r2"))
    m["dpos"]=np.linalg.norm(m[["cam_x_v21","cam_y_v21","cam_z_v21"]].values-m[["cam_x_r2","cam_y_r2","cam_z_r2"]].values,axis=1)
    m["dyaw"]=(m.cam_yaw_v21-m.cam_yaw_r2+180)%360-180
    print(route, "v21 names",a.name.tolist()[:6],"... r2 names",r.name.tolist()[:6],"...")
    print(m[["name","dpos","dyaw","png_sha256_v21","png_sha256_r2"]].assign(same=lambda d:d.png_sha256_v21==d.png_sha256_r2)[["name","dpos","dyaw","same"]].to_string(index=False))
