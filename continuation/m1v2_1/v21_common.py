"""M1 v2.1 execution (Lane acquisition + STOP pixel-only screen) shared paths. Reads r2 / r1 / pilot outputs read-only;
writes only under results_continuation/m1v2_1_lane and results_continuation/m1v2_1_stop_screen. The frozen r2 code
(continuation/m1v2_r2) is imported unchanged; its sha256 is verified against the frozen protocols before use."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path.home() / "Do_with_collected_data/scdf"
R2CODE = REPO / "continuation/m1v2_r2"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(R2CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r2_common as C2  # noqa: E402

R2 = C2.OUT2
PROT = R2 / "protocols"
LANE_OUT = REPO / "results_continuation/m1v2_1_lane"
STOP_OUT = REPO / "results_continuation/m1v2_1_stop_screen"
LOCKS = REPO / ".gpu_locks"
now, log, sha, write_json, read_json = C2.now, C2.log, C2.sha, C2.write_json, C2.read_json


def done(d):
    return (d / "DONE").exists()


def verify_frozen():
    """Protocol files match frozen_sha256.json and every r2 code file matches the protocol's code_sha256."""
    fz = read_json(PROT / "frozen_sha256.json")
    out = {"protocol_sha_ok": {}, "code_sha_ok": {}}
    for name, h in fz.items():
        out["protocol_sha_ok"][name] = sha(PROT / name) == h
    for name in fz:
        for f, h in read_json(PROT / name)["code_sha256"].items():
            out["code_sha_ok"][f"{name}:{f}"] = sha(R2CODE / f) == h
    out["ok"] = all(out["protocol_sha_ok"].values()) and all(out["code_sha_ok"].values())
    return out


# ------------------------------------------------------------------ GPU safety
def gpu_state(tries=5, wait_s=10):
    """{gpu: (util %, free MiB)} or None if nvidia-smi keeps failing / returns unparsable values (caller treats as busy)."""
    for _ in range(tries):
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True, timeout=60).stdout
            return {int(a): (int(b), int(c)) for a, b, c in (ln.split(", ") for ln in q.strip().splitlines())}
        except Exception as e:  # noqa: BLE001  (transient driver / N/A values)
            log(f"nvidia-smi query failed ({type(e).__name__}: {e}); retry in {wait_s} s")
            time.sleep(wait_s)
    return None


def acquire_gpu(gpu, who, status_cb, util_max=10, free_min_mb=20000, checks=3, gap_s=60, poll_s=120):
    """Exclusive project lock on one GPU (our own jobs never share a GPU), then wait until the GPU is idle for `checks`
    consecutive checks `gap_s` apart (util < util_max %, free > free_min_mb). A failed nvidia-smi query counts as busy
    (retried, never fatal). Never touches other users' processes.
    Returns the open lock file; keep it open while CARLA runs on this GPU."""
    LOCKS.mkdir(parents=True, exist_ok=True)
    fh = open(LOCKS / f"gpu{gpu}.lock", "a+")
    while True:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            try:
                status_cb("waiting_for_gpu_lock", f"{who}: gpu {gpu} held by another scdf job; retry in {poll_s} s")
            except Exception as e:  # noqa: BLE001
                log(f"status write failed: {e}")
            time.sleep(poll_s)
    fh.seek(0); fh.truncate(); fh.write(f"{who} pid {os.getpid()} since {now()}\n"); fh.flush()
    while True:
        ok, last = 0, None
        for i in range(checks):
            st = gpu_state()
            last = st.get(gpu) if st else None
            ok += int(last is not None and last[0] < util_max and last[1] > free_min_mb)
            if ok <= i:
                break                                      # one busy/failed check -> not idle; wait poll_s
            if i < checks - 1:
                time.sleep(gap_s)
        if ok == checks:
            return fh
        why = f"util {last[0]} %, free {last[1]} MiB" if last else "nvidia-smi unavailable"
        try:
            status_cb("waiting_for_idle_gpu", f"{who}: gpu {gpu} not idle ({why}); recheck in {poll_s} s; CARLA not started")
        except Exception as e:  # noqa: BLE001
            log(f"status write failed: {e}")
        time.sleep(poll_s)


def gpu_apps():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout
    return q.strip()
