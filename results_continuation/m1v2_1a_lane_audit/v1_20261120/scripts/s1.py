import sys, json
sys.path.insert(0, "/home/user1/Do_with_collected_data/scdf/continuation/m1v2_1")
import stop_screen_v21 as S
import pandas as pd
import analyze_r2_stop as A
A.crop_sheet = lambda *a, **k: None          # read-only: do not write QA sheets
prot = S.V.read_json(S.V.PROT / "M1V2_1_STOP_PROTOCOL.json")
resc = list(prot["expansion"]["r2_lm_fog60_rescreen"]["units"])
E = pd.read_csv(S.C.AN2 / "stop_r2_encounters.csv").set_index("unit")
rows=[]
for u in resc:
    meta, g = S.gt_of(u)
    r = S.evaluate(u, meta, g, [0, 60])
    rows.append({"unit":u,"r2_class":E.loc[u,"class"] if "class" in E.columns else None,"v21_class":r["class"],"failed":r.get("failed"),
                 "SG1g_p95":r.get("SG1g_p95_by_fog"),"SG1r_p95":r.get("SG1r_p95_by_fog"),"SG1s":round(r.get("SG1s_share_poses",-1),3),
                 "vis":round(r.get("visible_share",-1),3)})
pd.set_option("display.width",300); pd.set_option("display.max_colwidth",80)
D=pd.DataFrame(rows); print(D.to_string(index=False)); D.to_json("/tmp/scdf_audit_lg3/round0_recomputed.json",orient="records",indent=1)
print("r2 cols:",list(E.columns)[:30])
