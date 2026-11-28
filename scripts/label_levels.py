r"""2-class and 6-class robustness (exploratory, CPU, saved metrics only), same method as the 19-class Tables 5 to 8.

For every label level (label2, label6, label19 for comparison): macro-F1 under PGD at eps in [0, 0.05, 0.1, 0.25, 0.5], clean-trained and adversarially
fine-tuned models, five seeds (42 to 46), AUC-robustness (trapezoid over eps divided by 0.5), worst-case macro-F1 at eps = 0.5, mean rank per eps,
per-seed rank of TRACE-MoE by AUC-robustness, paired bootstrap 95% CI of TRACE-MoE minus each baseline (percentile, 10,000 resamples, numpy rng seed 20261124).
Only runs with config.json robustness.pgd_steps == 20 and n_attack_windows >= 4000 (newest per seed) are used.
Output: results_v3_paper2/label_levels_<date>/ (levels_summary.csv, levels_per_seed.csv, levels_bootstrap.csv; refuses to overwrite).
Usage: python scripts/label_levels.py <date>
"""
import json, glob, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results_v3_paper2" / "robustness"
OUT = ROOT / "results_v3_paper2" / f"label_levels_{sys.argv[1]}"
assert not OUT.exists(), "output exists; not overwriting"
OUT.mkdir(parents=True)
MODELS = ["trace_moe", "transformer", "bilstm_dnn", "tfsage_lite"]
SEEDS = [42, 43, 44, 45, 46]
ES = ["0.0", "0.05", "0.1", "0.25", "0.5"]
EPS = [0.0, 0.05, 0.1, 0.25, 0.5]
LEVELS = ["label2", "label6", "label19"]
rng = np.random.default_rng(20261124)


def load(m, s):
    best = None
    for p in sorted(glob.glob(str(R / f"{m}_official_T16_seed{s}*"))):
        try:
            d = json.load(open(p + "/metrics.json"))
            c = json.load(open(p + "/config.json"))
        except Exception:
            continue
        if d.get("n_attack_windows", 0) >= 4000 and c["robustness"]["pgd_steps"] == 20:
            best = d
    assert best, (m, s)
    return best


def boot(v, n=10000):
    v = np.asarray(v, float)
    x = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


D = {m: {s: load(m, s) for s in SEEDS} for m in MODELS}
per_rows, sum_rows, boot_rows = [], [], []
for lv in LEVELS:
    for cond, key in (("clean_trained", "curve_clean_model"), ("fine_tuned", "curve_adv_finetuned")):
        f1 = {m: {s: [D[m][s][key][e][lv]["macro_f1"] for e in ES] for s in SEEDS} for m in MODELS}
        auc = {m: {s: float(np.trapezoid(f1[m][s], EPS)) / 0.5 for s in SEEDS} for m in MODELS}
        worst = {m: {s: f1[m][s][-1] for s in SEEDS} for m in MODELS}
        # per-eps mean rank
        rank_eps = {m: [] for m in MODELS}
        for i in range(len(ES)):
            rk = {m: [] for m in MODELS}
            for s in SEEDS:
                order = sorted(MODELS, key=lambda mm: -f1[mm][s][i])
                for m in MODELS:
                    rk[m].append(order.index(m) + 1)
            for m in MODELS:
                rank_eps[m].append(float(np.mean(rk[m])))
        auc_rank_trace = [sorted(MODELS, key=lambda mm: -auc[mm][s]).index("trace_moe") + 1 for s in SEEDS]
        for m in MODELS:
            sum_rows.append(dict(level=lv, condition=cond, model=m, auc_mean=np.mean(list(auc[m].values())), auc_sd=np.std(list(auc[m].values()), ddof=1),
                                 worst_f1_eps05_mean=np.mean(list(worst[m].values())), worst_sd=np.std(list(worst[m].values()), ddof=1),
                                 f1_eps0_mean=np.mean([f1[m][s][0] for s in SEEDS]), f1_eps025_mean=np.mean([f1[m][s][3] for s in SEEDS]),
                                 **{f"mean_rank_eps{e}": r for e, r in zip(ES, rank_eps[m])}))
            for s in SEEDS:
                per_rows.append(dict(level=lv, condition=cond, model=m, seed=s, auc=auc[m][s], worst_f1_eps05=worst[m][s],
                                     **{f"f1_eps{e}": v for e, v in zip(ES, f1[m][s])}))
        for b in MODELS[1:]:
            for name, dd in (("auc", [auc["trace_moe"][s] - auc[b][s] for s in SEEDS]), ("worst_f1", [worst["trace_moe"][s] - worst[b][s] for s in SEEDS])):
                lo, hi = boot(dd)
                boot_rows.append(dict(level=lv, condition=cond, baseline=b, metric=name, mean_diff=float(np.mean(dd)), ci_lo=lo, ci_hi=hi,
                                      seeds_trace_ahead=int(sum(x > 0 for x in dd)), excludes_zero=bool(lo > 0 or hi < 0)))
        print(f"\n== {lv} {cond}: TRACE-MoE rank by AUC per seed {auc_rank_trace}")

import csv
for name, rows in (("levels_summary.csv", sum_rows), ("levels_per_seed.csv", per_rows), ("levels_bootstrap.csv", boot_rows)):
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
print("\nFINE-TUNED summary (AUC-robustness | worst-case F1 at eps 0.5 | mean rank at eps 0.25):")
for lv in LEVELS:
    print(lv)
    for r in sum_rows:
        if r["level"] == lv and r["condition"] == "fine_tuned":
            print(f"  {r['model']:12s} AUC {r['auc_mean']:.3f} (sd {r['auc_sd']:.3f}) | worst {r['worst_f1_eps05_mean']:.3f} | rank@0.25 {r['mean_rank_eps0.25']:.1f} | ranks per eps " + " ".join(f"{r['mean_rank_eps'+e]:.1f}" for e in ES))
    for b in boot_rows:
        if b["level"] == lv and b["condition"] == "fine_tuned":
            print(f"    TRACE-MoE minus {b['baseline']:12s} {b['metric']:8s} {b['mean_diff']:+.4f} [{b['ci_lo']:+.3f}, {b['ci_hi']:+.3f}] ahead {b['seeds_trace_ahead']}/5 {'EXCLUDES 0' if b['excludes_zero'] else ''}")
print("\nwritten", OUT)
