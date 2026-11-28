"""20-step PGD with random restarts on the saved clean-trained models.

Why: the earlier restart check (e1_pgd_restarts.py) ran with robustness.pgd_steps=5 (an override for a separate analysis in
configs/paper2_robustness.yaml), so it compared 5 restarts of a 5-step attack with a 20-step single start. This script
fixes steps=20 explicitly (the main-evaluation value) and keeps, per window, the restart with the highest value of the
SAME objective the attack maximises (19-class cross-entropy minus the binary-head cross-entropy towards Benign, see
trace_iomt.attacks.pgd), so the selection matches the attack objective.

Nothing is trained and no saved result is overwritten. Models are the saved clean-trained models in results_v2/main
(newest __vN for seed 42, via load_or_train_deep strict=True). The 4,905-window balanced evaluation set is the same
as in the main evaluation (attack_eval_starts with the same seed). Results are exploratory.

Output: results_v3_paper2/pgd_restarts20_<date>/<model>_seed<k>.json (refuses to overwrite).
For K=1 (one random start, 20 steps) and K=restarts: macro-F1 (19 class) at every epsilon, AUC-robustness, worst-case
F1 at eps 0.5, and the original single-start result from robustness/*/metrics.json for comparison.

Usage (author starts it; GPU needed):
    python scripts/pgd_restarts20.py --config configs/paper2_robustness.yaml --models trace_moe --seeds 43 --date 20261124
"""
import json, sys, time, pathlib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from _common import setup
from trace_iomt.attacks import pgd, constraint_tensors, attack_eval_starts
from trace_iomt.experiment import load_or_train_deep, load_prepared, latest_run_dir
from trace_iomt.metrics import evaluate_levels
from trace_iomt.train import iterate
from trace_iomt.utils import resolve_device

EPS_LIST = [0.0, 0.05, 0.1, 0.25, 0.5]
EPS_STR = ["0.0", "0.05", "0.1", "0.25", "0.5"]


def add_args(p):
    p.add_argument("--regime", default="official")
    p.add_argument("--models", nargs="+", default=["trace_moe", "transformer", "bilstm_dnn", "tfsage_lite"])
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--restarts", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--date", required=True)


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def attack_objective(logits, y19):
    """Per-window value of the objective maximised inside trace_iomt.attacks.pgd."""
    v = F.cross_entropy(logits["label19"].float(), y19, reduction="none")
    if "label2" in logits:
        v = v - F.cross_entropy(logits["label2"].float(), torch.zeros_like(y19), reduction="none")
    return v


def best_of_restarts(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, k, momentum):
    """Return adversarial windows after 1 and after k restarts (best objective per window)."""
    best_val = torch.full((len(x),), -1e9, device=x.device)
    best_adv = x.clone()
    adv_k1 = None
    for r in range(k):
        adv = pgd(model, x, proto, y19, eps, steps, step_frac, mask, lower, upper, rand_init=True, momentum=momentum)
        with torch.no_grad():
            logits, _ = model(adv, proto)
            val = attack_objective(logits, y19)
        better = val > best_val
        best_val = torch.where(better, val, best_val)
        best_adv[better] = adv[better]
        if r == 0:
            adv_k1 = adv.clone()
    return adv_k1, best_adv


def curves(model, wd, cfg, device, starts, k, steps):
    rc = cfg["robustness"]
    mask, lower, upper = constraint_tensors(wd, rc["mutable_features"], device)
    benign19 = {i for i, c in enumerate(wd.hierarchy.classes["label19"])
                if wd.hierarchy.parent6[wd.hierarchy.parent19[i]] == 0}
    model.eval()
    out = {"K1": {}, f"K{k}": {}}
    for eps in EPS_LIST:
        acc = {name: ({kk: [] for kk in ("label2", "label6", "label19")}, {kk: [] for kk in ("label2", "label6", "label19")})
               for name in out}
        for x, p, y in iterate(wd, starts, 512, device):
            is_attack = torch.tensor([int(v) not in benign19 for v in y["label19"].tolist()], device=device)
            xs = {"K1": x, f"K{k}": x}
            if eps > 0 and is_attack.any():
                a1, ak = best_of_restarts(model, x[is_attack], p[is_attack], y["label19"][is_attack], eps, steps,
                                          rc["pgd_step_frac"], mask, lower, upper, k, rc.get("momentum", 0.0))
                x1 = x.clone(); x1[is_attack] = a1
                xk = x.clone(); xk[is_attack] = ak
                xs = {"K1": x1, f"K{k}": xk}
            for name, xa in xs.items():
                with torch.no_grad():
                    logits, _ = model(xa, p)
                for kk in ("label2", "label6", "label19"):
                    acc[name][0][kk].append(logits[kk].softmax(-1).cpu().numpy())
                    acc[name][1][kk].append(y[kk].cpu().numpy())
        for name in out:
            probs = {kk: np.concatenate(v) for kk, v in acc[name][0].items()}
            ys = {kk: np.concatenate(v) for kk, v in acc[name][1].items()}
            m = evaluate_levels(ys, probs, wd.hierarchy, cfg["evaluation"]["recall_at_fpr"])
            out[name][str(eps)] = {"macro_f1_19": m["label19"]["macro_f1"], "macro_f1_6": m["label6"]["macro_f1"],
                                   "macro_f1_2": m["label2"]["macro_f1"]}
        print(f"  eps={eps:<5} " + "  ".join(f"{n}: F1={out[n][str(eps)]['macro_f1_19']:.4f}" for n in out), flush=True)
    return out


def auc_rob(curve):
    f1s = [curve[e]["macro_f1_19"] for e in EPS_STR]
    return float(np.trapezoid(f1s, EPS_LIST)) / (EPS_LIST[-1] - EPS_LIST[0])


def main():
    args, cfg, log = setup("PGD restarts20", "pgd_restarts20", add_args)
    assert torch.cuda.is_available(), "GPU required (project rule: never train or attack on CPU)"
    device = resolve_device(cfg["train"]["device"])
    T = cfg["windows"]["length"]
    outdir = pathlib.Path(cfg["paths"]["results_dir"]) / f"pgd_restarts20_{args.date}"
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_prepared(cfg)
    for seed in args.seeds:
        set_seed(seed)
        wd = None
        starts = None
        for mname in args.models:
            out_path = outdir / f"{mname}_seed{seed}.json"
            if out_path.exists():
                print(f"[{mname} seed {seed}] exists, not overwriting: {out_path}", flush=True)
                continue
            model, wd = load_or_train_deep(df, cfg, mname, args.regime, seed, "main", log, strict=True, wd=wd)
            if starts is None:
                starts = attack_eval_starts(wd, cfg["robustness"]["max_eval_windows"], seed, 0)
            print(f"\n[{mname} seed {seed}] {len(starts):,} windows, steps={args.steps}, restarts={args.restarts}", flush=True)
            t0 = time.time()
            cv = curves(model, wd, cfg, device, starts, args.restarts, args.steps)
            secs = time.time() - t0
            model.cpu(); del model
            torch.cuda.empty_cache()
            orig_dir = latest_run_dir(cfg, "robustness", f"{mname}_{args.regime}_T{T}_seed{seed}")
            orig = None
            if orig_dir is not None and (orig_dir / "metrics.json").exists():
                orig = json.loads((orig_dir / "metrics.json").read_text(encoding="utf-8"))["curve_clean_model"]
            kk = f"K{args.restarts}"
            res = {"model": mname, "seed": seed, "steps": args.steps, "restarts": args.restarts, "n_windows": int(len(starts)),
                   "attack_seconds": round(secs, 1), "regime": args.regime,
                   "curve_K1": cv["K1"], f"curve_{kk}": cv[kk],
                   "auc_rob_K1": auc_rob(cv["K1"]), f"auc_rob_{kk}": auc_rob(cv[kk]),
                   "f1_eps05_K1": cv["K1"]["0.5"]["macro_f1_19"], f"f1_eps05_{kk}": cv[kk]["0.5"]["macro_f1_19"],
                   "original_single_start": None if orig is None else {
                       "auc_rob": float(np.trapezoid([orig[e]["label19"]["macro_f1"] for e in EPS_STR], EPS_LIST) / (EPS_LIST[-1] - EPS_LIST[0])),
                       "f1_eps05": orig["0.5"]["label19"]["macro_f1"]}}
            out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"  saved {out_path}  ({secs:.0f}s)  AUC-rob K1={res['auc_rob_K1']:.4f} {kk}={res['auc_rob_'+kk]:.4f}", flush=True)


if __name__ == "__main__":
    main()
