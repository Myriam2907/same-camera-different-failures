from pathlib import Path

F = Path.home() / "Do_with_collected_data/scdf/continuation/m1v2_1/stop_screen_v21.py"
s = F.read_text()
old = '''        rows.append({"group": "LM_r2_rescreen", "order_rank": None, **evaluate(u, meta, g, [0, 60])})
    while True:'''
new = '''        rows.append({"group": "LM_r2_rescreen", "order_rank": None, **evaluate(u, meta, g, [0, 60])})
    # incident I-1b (2026-11-20): on resume, finish every already-recorded expansion round (frozen units, frozen order;
    # DONE work skipped) BEFORE evaluating it - otherwise an interrupted round is evaluated as PENDING / KeyError.
    for r in st["rounds"][1:]:
        run_round(f"round {r['k']} (resume, expansion, {len(r['units'])} candidates)", r["units"],
                  [(u, f) for u in r["units"] for f in (0, 60)])
    while True:'''
assert s.count(old) == 1
s = s.replace(old, new)
compile(s, str(F), "exec")
F.write_text(s)
print("patched I-1b")
