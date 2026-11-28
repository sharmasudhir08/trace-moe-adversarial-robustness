"""Table 14 on five seeds: single-start 20-step PGD versus five restarts of the 5-step PGD (clean-trained models). CPU only.

Reads results_v3_paper2/e1_pgd_restarts/restarts5_seed{42..46}.json (single-start values come from the stored robustness runs,
as in scripts/e1_pgd_restarts.py). Writes table17_five_seed.csv and table17_five_seed_summary.json into the same folder
(refuses to overwrite). Delta = (5 restarts of 5-step) minus (single-start 20-step); positive Delta = the restart attack is weaker.
Bootstrap: percentile, 10,000 resamples over the five per-seed values, numpy rng seed 20261125.
"""
import json, pathlib
import numpy as np

D = pathlib.Path(__file__).resolve().parents[1] / "results_v3_paper2" / "e1_pgd_restarts"
out_csv, out_json = D / "table17_five_seed.csv", D / "table17_five_seed_summary.json"
assert not out_csv.exists() and not out_json.exists(), "output exists; not overwriting"
MODELS = ["trace_moe", "transformer", "tfsage_lite", "bilstm_dnn"]
SEEDS = [42, 43, 44, 45, 46]
rng = np.random.default_rng(20261125)


def ci(v, n=10000):
    v = np.asarray(v, float)
    m = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


data = {s: json.loads((D / f"restarts5_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS}
rows, summ = [], {}
for m in MODELS:
    a1 = [data[s][m]["auc_rob_single"] for s in SEEDS]
    a5 = [data[s][m]["auc_rob_multi"] for s in SEEDS]
    f1 = [data[s][m]["f1_at_05_single"] for s in SEEDS]
    f5 = [data[s][m]["f1_at_05_multi"] for s in SEEDS]
    da = [b - a for a, b in zip(a1, a5)]
    df = [b - a for a, b in zip(f1, f5)]
    secs = [data[s][m].get("attack_seconds") for s in SEEDS if data[s][m].get("attack_seconds") is not None]
    for i, s in enumerate(SEEDS):
        rows.append(dict(model=m, seed=s, auc_single20=a1[i], auc_5x5=a5[i], delta_auc=da[i], f1_05_single20=f1[i],
                         f1_05_5x5=f5[i], delta_f1_05=df[i]))
    lo, hi = ci(da)
    lo2, hi2 = ci(df)
    summ[m] = dict(mean_auc_single20=float(np.mean(a1)), mean_auc_5x5=float(np.mean(a5)), mean_delta_auc=float(np.mean(da)),
                   delta_auc_ci95=[lo, hi], seeds_delta_auc_positive=int(sum(x > 0 for x in da)),
                   mean_f1_05_single20=float(np.mean(f1)), mean_f1_05_5x5=float(np.mean(f5)), mean_delta_f1_05=float(np.mean(df)),
                   delta_f1_05_ci95=[lo2, hi2], seeds_delta_f1_positive=int(sum(x > 0 for x in df)),
                   attack_seconds_mean_seeds_43_46=float(np.mean(secs)) if secs else None,
                   attack_seconds_range=[float(min(secs)), float(max(secs))] if secs else None)
with open(out_csv, "w", encoding="utf-8") as fh:
    keys = list(rows[0].keys())
    fh.write(",".join(keys) + "\n")
    for r in rows:
        fh.write(",".join(str(r[k]) for k in keys) + "\n")
out_json.write_text(json.dumps(summ, indent=2), encoding="utf-8")
for m, v in summ.items():
    print(m, "AUC %.3f -> %.3f  d=%+.3f CI[%+.3f,%+.3f] pos %d/5 | F1@0.5 %.3f -> %.3f d=%+.3f CI[%+.3f,%+.3f] pos %d/5 | attack s mean %s" % (
        v["mean_auc_single20"], v["mean_auc_5x5"], v["mean_delta_auc"], *v["delta_auc_ci95"], v["seeds_delta_auc_positive"],
        v["mean_f1_05_single20"], v["mean_f1_05_5x5"], v["mean_delta_f1_05"], *v["delta_f1_05_ci95"], v["seeds_delta_f1_positive"],
        None if v["attack_seconds_mean_seeds_43_46"] is None else round(v["attack_seconds_mean_seeds_43_46"], 1)))
for r in rows:
    print(r["model"], r["seed"], round(r["auc_single20"], 3), round(r["auc_5x5"], 3), "%+.3f" % r["delta_auc"])
