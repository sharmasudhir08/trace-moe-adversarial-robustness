r"""Six ablation variants on seeds 42, 45 and 46 (18 runs), run unattended, resumable, with a RAM guard.

For each (variant, seed): stage 1 = clean training (scripts/05_ablation.py, one variant, no window sweep),
stage 2 = attack and adversarial fine-tuning (scripts/06b_robustness_variant.py). Exactly the commands used for seeds 43 and 44 and for
the dense-expert variant on seeds 42, 45, 46; only the variant and seed change. Nothing else is trained.

Note: the study configuration sets robustness.pgd_steps = 5 (an override used by a separate analysis).
The attack and the adversarial fine-tuning of stage 2 read that value (evaluation attack = pgd_steps; fine-tuning PGD = max(3, pgd_steps // 4)),
whereas the main results and the seed 43/44 ablation runs used 20 (fine-tuning PGD 5 steps). Stage 2 therefore always passes
--set robustness.pgd_steps=20, and a stage-2 result only counts as complete if its config.json says pgd_steps = 20.
Safety:
  * a stage is skipped if its result folder already holds a complete metrics.json (so a restart never creates __v2 duplicates);
  * one launch at a time (a job holds the launch lock for LAUNCH_HOLD seconds, the data load needs about 6 GB), and a job starts only
    when at least MIN_FREE_GB of RAM is free;
  * a failed stage is logged and the driver moves on (no automatic retry, so no duplicate run folders);
  * CUDA is asserted by the child scripts (they refuse to train on CPU).
Usage (PowerShell, from the project root):
    .\.venv\Scripts\python.exe scripts\ablation_driver.py --dry-run     # list the queue, run nothing
    .\.venv\Scripts\python.exe scripts\ablation_driver.py               # run (2 workers)
"""
import argparse, ctypes, json, os, pathlib, subprocess, sys, threading, time
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
CFG = "configs/paper2_robustness.yaml"
R = ROOT / "results_v3_paper2"
LOGDIR = ROOT / "logs_v3_paper2"
ALL_VARIANTS = ["full", "dense_expert", "protocol_routing", "no_experts", "no_balance_loss", "no_hierarchy",
                "plain_ce_loss", "no_protocol_token"]
# longest first (mean seconds measured on seeds 43 and 44: training + attack/fine-tuning), to balance the two workers
VARIANTS = ["protocol_routing", "no_protocol_token", "no_hierarchy", "no_balance_loss", "plain_ce_loss", "no_experts"]
SEEDS = [42, 45, 46]
MIN_FREE_GB = 6.0
LAUNCH_HOLD = 300
ES = ["0.0", "0.05", "0.1", "0.25", "0.5"]
lock = threading.Lock()
launch_lock_until = [0.0]
status = {}


def free_gb():
    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("ml", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                    ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                    ("ae", ctypes.c_ulonglong)]
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ap / 2 ** 30


LOCKFILE = LOGDIR / ".ablation_launch.lock"


def cross_process_lock_acquire():
    """one data load at a time across PowerShell windows: atomic lock file, considered stale after LAUNCH_HOLD seconds"""
    while True:
        try:
            fd = os.open(str(LOCKFILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time()}".encode())
            os.close(fd)
            return
        except FileExistsError:
            try:
                if time.time() - LOCKFILE.stat().st_mtime > LAUNCH_HOLD:
                    LOCKFILE.unlink()          # stale lock written by this driver (older than the load window)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(15)


def say(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    with open(LOGDIR / "ablation_driver.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def prefix(variant):
    return "trace_official_T16_" if variant == "no_experts" else "trace_moe_official_T16_"


def stage1_done(variant, seed):
    stem = f"{prefix(variant)}{variant}_seed{seed}"
    return any((p / "metrics.json").exists() and (p / "model.pt").exists()
               for p in (R / "ablation").glob(stem + "*") if p.name == stem or p.name.startswith(stem + "__v"))


def stage2_done(variant, seed):
    stem = f"{prefix(variant)}{variant}_seed{seed}"
    for p in (R / "robustness_variant").glob(stem + "*"):
        if (p.name == stem or p.name.startswith(stem + "__v")) and (p / "metrics.json").exists():
            try:
                m = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
                c = json.loads((p / "config.json").read_text(encoding="utf-8"))
                if (m.get("n_attack_windows", 0) >= 4000 and sorted(m["curve_adv_finetuned"]) == ES
                        and c.get("robustness", {}).get("pgd_steps") == 20):
                    return True
            except Exception:
                pass
    return False


def run_stage(name, args_list, logfile):
    """wait for RAM and the launch lock, then run one stage; returns the exit code"""
    while True:
        with lock:
            if time.time() >= launch_lock_until[0] and free_gb() >= MIN_FREE_GB:
                launch_lock_until[0] = time.time() + LAUNCH_HOLD
                break
        time.sleep(20)
    cross_process_lock_acquire()
    while free_gb() < MIN_FREE_GB:          # re-check after waiting for the other window's data load
        time.sleep(20)
    env = dict(os.environ, TRACE_SESSION=f"abl5_{name}_{datetime.now():%Y-%m-%d_%H%M%S}", PYTHONIOENCODING="utf-8")
    say(f"START {name} (free RAM {free_gb():.1f} GB)")
    t0 = time.time()
    with open(logfile, "w", encoding="utf-8") as fh:
        rc = subprocess.run([PY] + args_list, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    say(f"END   {name} exit {rc} in {time.time() - t0:.0f} s")
    return rc


def job(variant, seed):
    name = f"{variant}_seed{seed}"
    if not stage1_done(variant, seed):
        excl = ",".join(v for v in ALL_VARIANTS if v != variant)
        rc = run_stage(name + "_train", ["scripts/05_ablation.py", "--config", CFG, "--seeds", str(seed), "--skip-window-sweep",
                                          "--set", f"ablation.exclude_variants=[{excl}]"],
                       LOGDIR / f"ablation_{name}_stage1.log")
        if rc != 0 or not stage1_done(variant, seed):
            status[name] = "FAILED stage 1"
            say(f"FAILED {name} stage 1; not retried")
            return
    else:
        say(f"SKIP {name} stage 1 (already complete)")
    if not stage2_done(variant, seed):
        rc = run_stage(name + "_attack", ["scripts/06b_robustness_variant.py", "--config", CFG, "--variants", variant, "--seeds", str(seed),
                                          "--set", "robustness.pgd_steps=20"],
                       LOGDIR / f"ablation_{name}_stage2.log")
        if rc != 0 or not stage2_done(variant, seed):
            status[name] = "FAILED stage 2"
            say(f"FAILED {name} stage 2; not retried")
            return
    else:
        say(f"SKIP {name} stage 2 (already complete)")
    status[name] = "DONE"


def worker(queue):
    while True:
        with lock:
            if not queue:
                return
            variant, seed = queue.pop(0)
        job(variant, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="only these seeds (one PowerShell window per seed)")
    ap.add_argument("--variants", nargs="+", default=None, choices=VARIANTS, help="only these variants (to split one seed over two windows)")
    ap.add_argument("--dense-rerun-only", action="store_true",
                    help="only the dense_expert stage-2 reruns (seeds 42, 45, 46, pgd_steps=20), nothing else")
    ap.add_argument("--with-dense-rerun", action="store_true",
                    help="first re-run stage 2 (attack + fine-tuning, no retraining) for dense_expert seeds 42, 45, 46 with pgd_steps=20")
    a = ap.parse_args()
    LOGDIR.mkdir(exist_ok=True)
    queue = [(v, s) for v in (a.variants or VARIANTS) for s in (a.seeds or SEEDS)]
    if a.with_dense_rerun:
        queue = [("dense_expert", s) for s in SEEDS] + queue
    if a.dense_rerun_only:
        queue = [("dense_expert", s) for s in SEEDS]
    say(f"queue: {len(queue)} jobs, workers {a.workers}, min free RAM {MIN_FREE_GB} GB")
    for v, s in queue:
        print(f"  {v:18s} seed {s}: stage1 {'done' if stage1_done(v, s) else 'todo'}, stage2 {'done' if stage2_done(v, s) else 'todo'}")
    if a.dry_run:
        print("dry run, nothing started")
        return
    threads = [threading.Thread(target=worker, args=(queue,)) for _ in range(a.workers)]
    for i, t in enumerate(threads):
        t.start()
    for t in threads:
        t.join()
    say("summary: " + json.dumps(status))
    say("driver finished")


if __name__ == "__main__":
    main()
