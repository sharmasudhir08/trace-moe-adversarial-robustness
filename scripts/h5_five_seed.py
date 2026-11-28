"""H5 secondary analysis on 5 seeds (42 to 46), exploratory, CPU only, reads saved metrics only.

Rule fixed BEFORE the new data (recorded before the seed 42, 45 and 46 runs):
per-seed gap closure at eps = 0.25 after adversarial fine-tuning, same definition as scripts/analyze_h5.py:
  gap_moe   = F1(full TRACE-MoE) - F1(Transformer);  gap_dense = F1(dense_expert) - F1(Transformer)
  closure   = |gap_moe| - |gap_dense|;  pct_closed = closure / |gap_moe| * 100
SUPPORTED if mean pct_closed >= 50 and the paired bootstrap 95% CI lower bound > 0;
NOT SUPPORTED if mean pct_closed < 50; otherwise INCONCLUSIVE. The original 2-seed verdict (seeds 43, 44) is unchanged
and is reported next to this one. Additional descriptive quantities: dense_expert minus full MoE at eps 0.25 and 0.5 and
in AUC-robustness (per seed, mean, bootstrap CI over the 5 seeds).
Run folders: the full-depth run (n_attack_windows >= 4000) with the newest __vN suffix; paths are written to the output.
Output: results_v3_paper2/h5_five_seed_<date>/ (refuses to overwrite).
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results_v3_paper2"
date = sys.argv[1] if len(sys.argv) > 1 else "20261124"
OUT = R / f"h5_five_seed_{date}"
assert not OUT.exists(), "output exists; not overwriting"
OUT.mkdir(parents=True)
SEEDS = [42, 43, 44, 45, 46]
EPS = [0.0, 0.05, 0.1, 0.25, 0.5]
ES = ["0.0", "0.05", "0.1", "0.25", "0.5"]


def full_run(base, stem):
    best = None
    for p in sorted(base.glob(stem + "*")):
        mj = p / "metrics.json"
        if mj.exists():
            m = json.loads(mj.read_text(encoding="utf-8"))
            if m.get("n_attack_windows", 0) >= 4000 and sorted(m["curve_adv_finetuned"].keys()) == ES:
                best = (m, str(p.relative_to(ROOT)))
    return best


def auc(c):
    return float(np.trapezoid([c[e]["label19"]["macro_f1"] for e in ES], EPS)) / (EPS[-1] - EPS[0])


rng = np.random.default_rng(20261124)


def boot_ci(v, n=10000):
    v = np.asarray(v, float)
    means = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


rows, paths = [], {}
for s in SEEDS:
    d = full_run(R / "robustness_variant", f"trace_moe_official_T16_dense_expert_seed{s}")
    f = full_run(R / "robustness", f"trace_moe_official_T16_seed{s}")
    t = full_run(R / "robustness", f"transformer_official_T16_seed{s}")
    assert d and f and t, f"missing full-depth run for seed {s}: dense={bool(d)} full={bool(f)} transformer={bool(t)}"
    paths[s] = {"dense_expert": d[1], "full_moe": f[1], "transformer": t[1]}
    de, fm, tx = (x[0]["curve_adv_finetuned"] for x in (d, f, t))
    g_moe = fm["0.25"]["label19"]["macro_f1"] - tx["0.25"]["label19"]["macro_f1"]
    g_de = de["0.25"]["label19"]["macro_f1"] - tx["0.25"]["label19"]["macro_f1"]
    clos = abs(g_moe) - abs(g_de)
    rows.append(dict(seed=s, dense_f1_025=de["0.25"]["label19"]["macro_f1"], full_f1_025=fm["0.25"]["label19"]["macro_f1"],
                     tx_f1_025=tx["0.25"]["label19"]["macro_f1"], gap_moe_minus_tx=g_moe, gap_dense_minus_tx=g_de,
                     closure=clos, pct_closed=(clos / abs(g_moe) * 100) if abs(g_moe) > 1e-4 else float("nan"),
                     direction="closed" if clos > 0 else "widened",
                     dense_minus_full_025=de["0.25"]["label19"]["macro_f1"] - fm["0.25"]["label19"]["macro_f1"],
                     dense_minus_full_050=de["0.5"]["label19"]["macro_f1"] - fm["0.5"]["label19"]["macro_f1"],
                     dense_minus_full_auc=auc(de) - auc(fm)))

pc = [r["pct_closed"] for r in rows]
ok = not any(np.isnan(pc))
mean_pc = float(np.mean(pc)) if ok else float("nan")
lo, hi = boot_ci(pc) if ok else (float("nan"), float("nan"))
if not ok:
    verdict = "ERROR (a seed has |gap_moe| < 0.0001)"
elif mean_pc >= 50 and lo > 0:
    verdict = "SUPPORTED"
elif mean_pc < 50:
    verdict = "NOT SUPPORTED"
else:
    verdict = "INCONCLUSIVE"

summ = {"rule": "recorded before the seed 42, 45 and 46 runs", "seeds": SEEDS, "verdict_5seed_secondary": verdict,
        "mean_pct_closed": mean_pc, "bootstrap95_pct_closed": [lo, hi],
        "seeds_closed_direction": sum(r["direction"] == "closed" for r in rows),
        "seeds_closed_50_or_more": sum((r["direction"] == "closed" and r["pct_closed"] >= 50) for r in rows),
        "dense_minus_full_025_mean": float(np.mean([r["dense_minus_full_025"] for r in rows])),
        "dense_minus_full_025_boot95": boot_ci([r["dense_minus_full_025"] for r in rows]),
        "dense_minus_full_050_mean": float(np.mean([r["dense_minus_full_050"] for r in rows])),
        "dense_minus_full_050_boot95": boot_ci([r["dense_minus_full_050"] for r in rows]),
        "dense_minus_full_auc_mean": float(np.mean([r["dense_minus_full_auc"] for r in rows])),
        "dense_minus_full_auc_boot95": boot_ci([r["dense_minus_full_auc"] for r in rows]),
        "two_seed_verdict_unchanged": "NOT SUPPORTED (seeds 43, 44; results_v3_paper2/robustness_variant/h5_verdict.json)",
        "per_seed": rows, "run_folders": paths,
        "note": "Seed 42 dense-expert clean-trained model was unusually robust at eps 0.5 (0.747 vs 0.45 for seeds 43, 44); not explained."}
(OUT / "h5_5seed_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
with open(OUT / "h5_5seed_per_seed.csv", "w", encoding="utf-8") as fh:
    keys = list(rows[0].keys())
    fh.write(",".join(keys) + "\n")
    for r in rows:
        fh.write(",".join(str(r[k]) for k in keys) + "\n")
print("verdict", verdict, "mean_pct_closed", round(mean_pc, 1), "CI", round(lo, 1), round(hi, 1))
for r in rows:
    print(r["seed"], round(r["dense_f1_025"], 4), round(r["full_f1_025"], 4), round(r["tx_f1_025"], 4), round(r["pct_closed"], 1), r["direction"])
