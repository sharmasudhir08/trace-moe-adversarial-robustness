"""E1 extension: 5 restarts of the 5-step PGD (Table 14) on further seeds, clean-trained models, no training.

Same attack, same selection rule and same evaluation as scripts/e1_pgd_restarts.py (its functions are imported unchanged;
that script has seed 42 hardcoded, so this wrapper only adds a --seeds argument and per-model timing). The attack depth is
robustness.pgd_steps from the config (5 in configs/paper2_robustness.yaml), exactly as for the seed 42 result.
Compares with the single-start 20-step result stored in results_v3_paper2/robustness/ (curve_clean_model), as the original does.

Output: results_v3_paper2/e1_pgd_restarts/restarts5_seed<k>.json (one file per seed; refuses to overwrite).
Usage (GPU needed):
    python scripts/e1_pgd_restarts_seeds.py --config configs/paper2_robustness.yaml --seeds 43 44 45 46
"""
import json, sys, time, pathlib
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import setup
from trace_iomt.attacks import attack_eval_starts
from trace_iomt.experiment import load_or_train_deep, load_prepared, latest_run_dir
from trace_iomt.utils import resolve_device
import e1_pgd_restarts as e1

MODELS = ["trace_moe", "bilstm_dnn", "transformer", "tfsage_lite"]


def add_args(p):
    p.add_argument("--regime", default="official")
    p.add_argument("--seeds", nargs="+", type=int, required=True)


def main():
    args, cfg, log = setup("E1 PGD restarts seeds", "e1_pgd_restarts_seeds", add_args)
    assert torch.cuda.is_available(), "GPU required (project rule)"
    device = resolve_device(cfg["train"]["device"])
    T = cfg["windows"]["length"]
    df = load_prepared(cfg)
    outdir = pathlib.Path(cfg["paths"]["results_dir"]) / "e1_pgd_restarts"
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"pgd_steps (config) = {cfg['robustness']['pgd_steps']}, restarts = {e1.N_RESTARTS}", flush=True)
    for seed in args.seeds:
        out_path = outdir / f"restarts{e1.N_RESTARTS}_seed{seed}.json"
        if out_path.exists():
            print(f"exists, not overwriting: {out_path}", flush=True)
            continue
        e1.set_seed(seed)
        wd = None
        starts = None
        results = {}
        for mname in MODELS:
            model, wd = load_or_train_deep(df, cfg, mname, args.regime, seed, "main", log, strict=True, wd=wd)
            if starts is None:
                starts = attack_eval_starts(wd, cfg["robustness"]["max_eval_windows"], seed, 0)
                print(f"\n[seed {seed}] attack windows: {len(starts):,}", flush=True)
            model.eval()
            print(f"[seed {seed}] [{mname}] {e1.N_RESTARTS}-restart PGD ...", flush=True)
            t0 = time.time()
            curve = e1.robustness_curve_multistart(model, wd, cfg, device, starts, e1.N_RESTARTS)
            secs = time.time() - t0
            model.cpu(); del model
            torch.cuda.empty_cache()
            orig_dir = latest_run_dir(cfg, "robustness", f"{mname}_{args.regime}_T{T}_seed{seed}")
            orig = None
            if orig_dir is not None and (orig_dir / "metrics.json").exists():
                orig = json.loads((orig_dir / "metrics.json").read_text(encoding="utf-8"))
            auc_ms = e1.auc_rob(curve)
            auc_1s = e1.auc_rob(orig["curve_clean_model"]) if orig else float("nan")
            wf_ms = curve["0.5"]["label19"]["macro_f1"]
            wf_1s = orig["curve_clean_model"]["0.5"]["label19"]["macro_f1"] if orig else float("nan")
            print(f"  {mname}: AUC single={auc_1s:.4f} multi={auc_ms:.4f} d={auc_ms-auc_1s:+.4f}  "
                  f"F1@0.5 single={wf_1s:.4f} multi={wf_ms:.4f}  ({secs:.0f}s)", flush=True)
            results[mname] = {"n_restarts": e1.N_RESTARTS, "seed": seed, "pgd_steps": cfg["robustness"]["pgd_steps"],
                              "attack_seconds": round(secs, 1), "auc_rob_single": auc_1s, "auc_rob_multi": auc_ms,
                              "f1_at_05_single": wf_1s, "f1_at_05_multi": wf_ms, "curve_multistart": curve}
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
