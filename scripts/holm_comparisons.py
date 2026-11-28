r"""Multiplicity correction for the TRACE-MoE versus baseline comparisons (CPU, saved metrics only).

Per-seed differences (TRACE-MoE minus baseline, five seeds) in AUC-robustness and in worst-case macro-F1 at eps 0.5, after adversarial fine-tuning, at the
19-class, 6-category and binary levels (same runs and method as label_levels.py: newest full-depth run with pgd_steps == 20).
For every comparison: mean difference; unadjusted percentile bootstrap 95% CI (100,000 resamples, numpy rng seed 20261124); exact two-sided sign-flip
permutation p-value (all 2^5 sign patterns; the smallest attainable value with five seeds is 2/32 = 0.0625); paired t-test two-sided p-value (sensitivity,
assumes approximately normal differences); Holm step-down adjusted p-values for each family; and a Bonferroni-adjusted bootstrap interval at level 1 - 0.05/m.
Families: A = the six pre-specified 19-class comparisons (H2 and H3, 3 baselines x 2 measures); B = the twelve exploratory comparisons at the binary and
6-category levels; C = all eighteen together (most conservative).
Output: results_v3_paper2/holm_comparisons_<date>/holm_comparisons.csv and holm_summary.json (refuses to overwrite).
Usage: python scripts/holm_comparisons.py <date>
"""
import csv, glob, itertools, json, sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results_v3_paper2" / "robustness"
OUT = ROOT / "results_v3_paper2" / f"holm_comparisons_{sys.argv[1]}"
assert not OUT.exists(), "output exists; not overwriting"
OUT.mkdir(parents=True)
MODELS = ["trace_moe", "transformer", "bilstm_dnn", "tfsage_lite"]
SEEDS = [42, 43, 44, 45, 46]
ES = ["0.0", "0.05", "0.1", "0.25", "0.5"]
EPS = [0.0, 0.05, 0.1, 0.25, 0.5]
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


D = {m: {s: load(m, s) for s in SEEDS} for m in MODELS}


def metric(m, s, lv, kind):
    f = [D[m][s]["curve_adv_finetuned"][e][lv]["macro_f1"] for e in ES]
    return float(np.trapezoid(f, EPS)) / 0.5 if kind == "auc" else f[-1]


def signflip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    n = len(d)
    cnt = 0
    for signs in itertools.product([1, -1], repeat=n):
        if abs(np.mean(d * np.array(signs))) >= obs - 1e-15:
            cnt += 1
    return cnt / 2 ** n


def boot_ci(d, alpha, n=100000):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


rows = []
for lv, fam in (("label19", "A"), ("label6", "B"), ("label2", "B")):
    for b in MODELS[1:]:
        for kind in ("auc", "worst_f1"):
            d = [metric("trace_moe", s, lv, kind) - metric(b, s, lv, kind) for s in SEEDS]
            rows.append(dict(family=fam, level=lv, baseline=b, measure=kind, mean_diff=float(np.mean(d)), seeds_ahead=int(sum(x > 0 for x in d)),
                             diffs=d, p_signflip=signflip_p(d), p_ttest=float(stats.ttest_1samp(d, 0.0).pvalue)))
for r in rows:
    r["ci95"] = boot_ci(r["diffs"], 0.05)
for name, members in (("A", [r for r in rows if r["family"] == "A"]), ("B", [r for r in rows if r["family"] == "B"]), ("C", rows)):
    for key in ("p_signflip", "p_ttest"):
        adj = holm([r[key] for r in members])
        for r, a in zip(members, adj):
            r[f"holm{name}_{key}"] = float(a)
    for r in members:
        r[f"ci_bonf{name}"] = boot_ci(r["diffs"], 0.05 / len(members))
cols = ["family", "level", "baseline", "measure", "mean_diff", "seeds_ahead", "ci95_lo", "ci95_hi", "p_signflip", "p_ttest", "holmA_p_signflip", "holmA_p_ttest",
        "holmB_p_signflip", "holmB_p_ttest", "holmC_p_signflip", "holmC_p_ttest", "ciBonfA_lo", "ciBonfA_hi", "ciBonfB_lo", "ciBonfB_hi", "ciBonfC_lo", "ciBonfC_hi"]
with open(OUT / "holm_comparisons.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    for r in rows:
        w.writerow([r["family"], r["level"], r["baseline"], r["measure"], round(r["mean_diff"], 5), r["seeds_ahead"], round(r["ci95"][0], 5), round(r["ci95"][1], 5),
                    round(r["p_signflip"], 5), round(r["p_ttest"], 5)] + [round(r.get(k, float("nan")), 5) for k in ("holmA_p_signflip", "holmA_p_ttest", "holmB_p_signflip",
                    "holmB_p_ttest", "holmC_p_signflip", "holmC_p_ttest")] + [round(x, 5) for k in ("ci_bonfA", "ci_bonfB", "ci_bonfC") for x in r.get(k, (float("nan"), float("nan")))])
json.dump([{k: v for k, v in r.items()} for r in rows], open(OUT / "holm_summary.json", "w"), indent=1, default=float)
print("FAMILY level baseline measure | mean diff | ahead | boot95 | p_signflip p_t | HolmFam p_signflip p_t | Bonferroni-CI(fam)")
for r in rows:
    f = r["family"]
    adj_s, adj_t = r.get(f"holm{f}_p_signflip"), r.get(f"holm{f}_p_ttest")
    cb = r.get(f"ci_bonf{f}")
    print(f"{f} {r['level']:7s} {r['baseline']:12s} {r['measure']:8s} | {r['mean_diff']:+.4f} | {r['seeds_ahead']}/5 | [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] | {r['p_signflip']:.4f} {r['p_ttest']:.4f} | {adj_s:.4f} {adj_t:.4f} | [{cb[0]:+.3f},{cb[1]:+.3f}]")
print("\nwritten", OUT)
