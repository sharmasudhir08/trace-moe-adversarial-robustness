"""Table 13 (component ablation) on up to five seeds, from the saved 20-step runs. CPU only, reads metrics only.

For every variant (dense_expert, protocol_routing, no_experts, no_balance_loss, no_hierarchy, plain_ce_loss, no_protocol_token) and the full TRACE-MoE
baseline: per-seed macro-F1 at eps 0.25 and AUC-robustness after adversarial fine-tuning (curve_adv_finetuned; AUC = trapezoid over
eps [0, 0.05, 0.1, 0.25, 0.5] divided by 0.5), the mean AUC change relative to the full model over the seeds available for BOTH,
a paired bootstrap 95% CI over those seeds (percentile, 10,000 resamples, numpy rng seed 20261124), and the number of seeds with higher AUC.
Only runs whose config.json has robustness.pgd_steps == 20 and n_attack_windows >= 4000 are used (newest such run per seed).
Usage:  python scripts/component_ablation_five_seed.py --print-only        (prints the table and the LaTeX rows, writes nothing)
        python scripts/component_ablation_five_seed.py <date>              (also writes results_v3_paper2/component_ablation_<date>/ ; refuses to overwrite)
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results_v3_paper2"
SEEDS = [42, 43, 44, 45, 46]
ES = ["0.0", "0.05", "0.1", "0.25", "0.5"]
EPS = [0.0, 0.05, 0.1, 0.25, 0.5]
VARIANTS = [("dense_expert", "Dense expert", "trace_moe"), ("protocol_routing", "Protocol routing only", "trace_moe"),
            ("no_experts", "No expert pool", "trace"), ("no_balance_loss", "No balance loss", "trace_moe"),
            ("no_hierarchy", "No hierarchy", "trace_moe"), ("plain_ce_loss", "Plain CE loss only", "trace_moe"),
            ("no_protocol_token", "No protocol token", "trace_moe")]
rng = np.random.default_rng(20261124)


def newest20(base, stem):
    best = None
    for p in sorted(base.glob(stem + "*")):
        if p.name != stem and not p.name.startswith(stem + "__v"):
            continue
        mj, cj = p / "metrics.json", p / "config.json"
        if not (mj.exists() and cj.exists()):
            continue
        m = json.loads(mj.read_text(encoding="utf-8"))
        c = json.loads(cj.read_text(encoding="utf-8"))
        if c.get("robustness", {}).get("pgd_steps") == 20 and m.get("n_attack_windows", 0) >= 4000 and sorted(m["curve_adv_finetuned"]) == ES:
            best = (m, p.name)
    return best


def auc(c):
    return float(np.trapezoid([c[e]["label19"]["macro_f1"] for e in ES], EPS)) / 0.5


def boot(v, n=10000):
    v = np.asarray(v, float)
    m = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


full = {s: newest20(R / "robustness", f"trace_moe_official_T16_seed{s}") for s in SEEDS}
rows, out = [], {}
for key, label, prefix in VARIANTS:
    var = {s: newest20(R / "robustness_variant", f"{prefix}_official_T16_{key}_seed{s}") for s in SEEDS}
    seeds_ok = [s for s in SEEDS if var[s] and full[s]]
    per = {s: dict(f1_var=var[s][0]["curve_adv_finetuned"]["0.25"]["label19"]["macro_f1"], auc_var=auc(var[s][0]["curve_adv_finetuned"]),
                   f1_full=full[s][0]["curve_adv_finetuned"]["0.25"]["label19"]["macro_f1"], auc_full=auc(full[s][0]["curve_adv_finetuned"]),
                   run=var[s][1]) for s in seeds_ok}
    d = [per[s]["auc_var"] - per[s]["auc_full"] for s in seeds_ok]
    lo, hi = boot(d) if len(d) >= 2 else (float("nan"), float("nan"))
    out[key] = dict(label=label, seeds=seeds_ok, mean_delta_auc=float(np.mean(d)) if d else None, ci95=[lo, hi],
                    seeds_higher=int(sum(x > 0 for x in d)), per_seed=per)
    rows.append((label, seeds_ok, per, d, lo, hi))
print("Component ablation after adversarial fine-tuning (20-step PGD); delta AUC = variant minus full TRACE-MoE")
print("%-24s %-16s %8s  %-18s %s" % ("variant", "seeds", "mean dAUC", "95% CI", "higher/n"))
for label, so, per, d, lo, hi in rows:
    print("%-24s %-16s %+8.3f  [%+.3f, %+.3f]    %d/%d" % (label, ",".join(map(str, so)), np.mean(d) if d else float("nan"), lo, hi, sum(x > 0 for x in d), len(d)))
print("\nLaTeX rows (variant & F1 per seed & AUC-rob per seed & mean dAUC & CI & finding):")
for label, so, per, d, lo, hi in rows:
    f1s = " & ".join("%.3f" % per[s]["f1_var"] for s in so)
    aus = " & ".join("%.3f" % per[s]["auc_var"] for s in so)
    print("%s & %s & %s & $%+.3f$ & [$%+.3f$, $%+.3f$] & %d/%d higher \\\\" % (label, f1s, aus, np.mean(d), lo, hi, sum(x > 0 for x in d), len(d)))
print("Full TRACE-MoE per seed (F1 at eps 0.25 | AUC):", {s: (round(full[s][0]["curve_adv_finetuned"]["0.25"]["label19"]["macro_f1"], 3), round(auc(full[s][0]["curve_adv_finetuned"]), 3)) for s in SEEDS if full[s]})
if len(sys.argv) > 1 and sys.argv[1] != "--print-only":
    D = R / f"component_ablation_{sys.argv[1]}"
    assert not D.exists(), "output exists; not overwriting"
    D.mkdir(parents=True)
    (D / "table14_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("written", D)
