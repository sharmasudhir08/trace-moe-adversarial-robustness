"""Router check ( TRACE-MoE only, no retraining, exploratory).

Question: does the hard top-1 router hide worst-case vulnerability from the standard gradient attack?
The attack gradient normally reaches the router only through the gate probability of the chosen expert.
Three single-start 20-step PGD attacks on the SAME saved clean-trained TRACE-MoE model, the same 4,905 balanced
windows and the same epsilons (attack windows only are perturbed, as in the main evaluation). Every adversarial
window is always scored by the TRUE hard-routed model.
  standard  : the main-evaluation attack (hard top-1 routing, gradient through the chosen expert only).
  soft      : straight-through style surrogate; the attack forward pass uses the soft mixture
              out = h + sum_e p_e * expert_e(h) over all 4 experts, so the gradient sees every expert and the router.
  eot       : expectation over transformation; S noisy hard-routing draws (Gaussian noise, sigma on the router
              logits), logits averaged over the draws, gradient through the average.
Parameters fixed BEFORE any result: S = 4, sigma = 1.0 (router logits), single start, 20 steps, step size from config.
Also reported: share of attacked windows whose true top-1 expert differs from the clean one.
Nothing is trained, no saved result is touched. Output: results_v3_paper2/router_attack_<date>/trace_moe_seed<k>.json
(refuses to overwrite).

Usage (GPU needed):
    python scripts/router_attack.py --config configs/paper2_robustness.yaml --seeds 43 --date 20261124
"""
import json, sys, time, pathlib
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import setup
from trace_iomt.attacks import pgd, constraint_tensors, attack_eval_starts
from trace_iomt.experiment import load_or_train_deep, load_prepared
from trace_iomt.metrics import evaluate_levels
from trace_iomt.train import iterate
from trace_iomt.utils import resolve_device

EPS_LIST = [0.0, 0.05, 0.1, 0.25, 0.5]
EPS_STR = ["0.0", "0.05", "0.1", "0.25", "0.5"]
S_DRAWS = 4
SIGMA = 1.0


def add_args(p):
    p.add_argument("--regime", default="official")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--date", required=True)
    p.add_argument("--max-windows", type=int, default=None, help="pilot only: limit the number of windows")


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class RouterAttackModel(nn.Module):
    """Wraps a saved TRACEMoE (learned routing). Used only to compute attack gradients."""

    def __init__(self, base, mode):
        super().__init__()
        self.base, self.mode = base, mode
        assert base.routing == "learned", "router check needs learned routing"

    def forward(self, x, proto=None):
        b = self.base
        h = b.encode(x, proto)
        last = proto[:, -1] if proto is not None else torch.zeros(len(h), dtype=torch.long, device=h.device)
        rl = b.router(torch.cat([h, b.router_proto(last)], dim=-1)).float()
        if self.mode == "soft":
            probs = torch.softmax(rl, dim=-1).to(h.dtype)
            out = h.clone()
            for e, expert in enumerate(b.experts):
                out = out + probs[:, e:e + 1] * expert(h)
            return b.heads(out), out
        logits_sum, out_last = None, None
        for _ in range(S_DRAWS):
            probs = torch.softmax(rl + SIGMA * torch.randn_like(rl), dim=-1)
            gate, idx = probs.max(dim=-1)
            gate = gate.to(h.dtype)
            out = h.clone()
            for e, expert in enumerate(b.experts):
                sel = idx == e
                if sel.any():
                    out[sel] = h[sel] + gate[sel].unsqueeze(-1) * expert(h[sel])
            lg = b.heads(out)
            logits_sum = {k: v.float() for k, v in lg.items()} if logits_sum is None else {k: logits_sum[k] + lg[k].float() for k in lg}
            out_last = out
        return {k: v / S_DRAWS for k, v in logits_sum.items()}, out_last


def evaluate(model, wd, cfg, device, starts, steps):
    rc = cfg["robustness"]
    mask, lower, upper = constraint_tensors(wd, rc["mutable_features"], device)
    benign19 = {i for i, c in enumerate(wd.hierarchy.classes["label19"])
                if wd.hierarchy.parent6[wd.hierarchy.parent19[i]] == 0}
    model.eval()
    wrappers = {"standard": model, "soft": RouterAttackModel(model, "soft"), "eot": RouterAttackModel(model, "eot")}
    out = {k: {} for k in wrappers}
    for eps in EPS_LIST:
        acc = {k: ({kk: [] for kk in ("label2", "label6", "label19")}, {kk: [] for kk in ("label2", "label6", "label19")}, [0, 0])
               for k in wrappers}
        for x, p, y in iterate(wd, starts, 512, device):
            is_attack = torch.tensor([int(v) not in benign19 for v in y["label19"].tolist()], device=device)
            with torch.no_grad():
                model(x, p)
                clean_route = model.last_route.clone()
            for name, w in wrappers.items():
                xa = x
                if eps > 0 and is_attack.any():
                    xa = x.clone()
                    xa[is_attack] = pgd(w, x[is_attack], p[is_attack], y["label19"][is_attack], eps, steps,
                                        rc["pgd_step_frac"], mask, lower, upper, rand_init=True, momentum=rc.get("momentum", 0.0))
                with torch.no_grad():
                    logits, _ = model(xa, p)          # TRUE hard-routed model scores the windows
                    changed = (model.last_route != clean_route)
                for kk in ("label2", "label6", "label19"):
                    acc[name][0][kk].append(logits[kk].softmax(-1).cpu().numpy())
                    acc[name][1][kk].append(y[kk].cpu().numpy())
                if eps > 0 and is_attack.any():
                    acc[name][2][0] += int(changed[is_attack].sum()); acc[name][2][1] += int(is_attack.sum())
        for name in wrappers:
            probs = {kk: np.concatenate(v) for kk, v in acc[name][0].items()}
            ys = {kk: np.concatenate(v) for kk, v in acc[name][1].items()}
            m = evaluate_levels(ys, probs, wd.hierarchy, cfg["evaluation"]["recall_at_fpr"])
            ch, n = acc[name][2]
            out[name][str(eps)] = {"macro_f1_19": m["label19"]["macro_f1"], "macro_f1_6": m["label6"]["macro_f1"],
                                   "macro_f1_2": m["label2"]["macro_f1"],
                                   "route_change_rate_attack_windows": (ch / n) if n else 0.0}
        print(f"  eps={eps:<5} " + "  ".join(f"{k}: F1={out[k][str(eps)]['macro_f1_19']:.4f}" for k in out), flush=True)
    return out


def auc_rob(curve):
    f1s = [curve[e]["macro_f1_19"] for e in EPS_STR]
    return float(np.trapezoid(f1s, EPS_LIST)) / (EPS_LIST[-1] - EPS_LIST[0])


def main():
    args, cfg, log = setup("Router attack", "router_attack", add_args)
    assert torch.cuda.is_available(), "GPU required (project rule)"
    device = resolve_device(cfg["train"]["device"])
    outdir = pathlib.Path(cfg["paths"]["results_dir"]) / f"router_attack_{args.date}"
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_prepared(cfg)
    wd = None
    for seed in args.seeds:
        out_path = outdir / f"trace_moe_seed{seed}.json"
        if out_path.exists():
            print(f"exists, not overwriting: {out_path}", flush=True)
            continue
        set_seed(seed)
        model, wd = load_or_train_deep(df, cfg, "trace_moe", args.regime, seed, "main", log, strict=True, wd=wd)
        starts = attack_eval_starts(wd, cfg["robustness"]["max_eval_windows"], seed, 0)
        if args.max_windows:
            starts = starts[: args.max_windows]
        print(f"\n[trace_moe seed {seed}] {len(starts):,} windows, steps={args.steps}, S={S_DRAWS}, sigma={SIGMA}", flush=True)
        t0 = time.time()
        cv = evaluate(model, wd, cfg, device, starts, args.steps)
        secs = time.time() - t0
        model.cpu(); del model
        torch.cuda.empty_cache()
        res = {"model": "trace_moe", "seed": seed, "steps": args.steps, "S_draws": S_DRAWS, "sigma": SIGMA,
               "n_windows": int(len(starts)), "pilot_limited": bool(args.max_windows), "seconds": round(secs, 1),
               "curves": cv, "auc_rob": {k: auc_rob(v) for k, v in cv.items()},
               "f1_eps05": {k: v["0.5"]["macro_f1_19"] for k, v in cv.items()}}
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"  saved {out_path} ({secs:.0f}s)  AUC-rob " + "  ".join(f"{k}={v:.4f}" for k, v in res["auc_rob"].items()), flush=True)


if __name__ == "__main__":
    main()
