r"""H1 clean cost on the full test set (exploratory, CPU, saved metrics only).

Clean-trained model: results_v2/main/<model>_official_T16_seed<k>/metrics.json, block test.label19 (full natural test split).
Adversarially fine-tuned model at eps = 0: results_v3_paper2/robustness/<model>_official_T16_seed<k>[__v2]/metrics.json, block test.label19
(same full test split). Drop = clean minus fine-tuned, in percentage points; the balanced-subset drop (4,905 windows, eps = 0; Table 4 of the manuscript)
is recomputed alongside. Output: results_v3_paper2/h1_full_test_<date>/H1_clean_cost.csv and H1_summary.json (refuses to overwrite).
Usage: python scripts/h1_full_test.py <date>
"""
import json, glob, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R, V2 = ROOT / "results_v3_paper2" / "robustness", ROOT / "results_v2" / "main"
out = ROOT / "results_v3_paper2" / f"h1_full_test_{sys.argv[1]}"
assert not out.exists(), "output exists; not overwriting"
out.mkdir(parents=True)
rows, summ = [], {}
for m in ["trace_moe", "transformer", "bilstm_dnn", "tfsage_lite"]:
    sub, full = [], []
    for s in range(42, 47):
        best = None
        for p in sorted(glob.glob(str(R / f"{m}_official_T16_seed{s}*"))):
            try:
                d = json.load(open(p + "/metrics.json"))
                c = json.load(open(p + "/config.json"))
            except Exception:
                continue
            if d.get("n_attack_windows", 0) >= 4000 and c["robustness"]["pgd_steps"] == 20:
                best = d
        a, b = best["curve_clean_model"]["0.0"]["label19"]["macro_f1"], best["curve_adv_finetuned"]["0.0"]["label19"]["macro_f1"]
        ca = json.load(open(V2 / f"{m}_official_T16_seed{s}" / "metrics.json"))["test"]["label19"]["macro_f1"]
        fb = best["test"]["label19"]["macro_f1"]
        sub.append((a - b) * 100)
        full.append((ca - fb) * 100)
        rows.append((m, s, a, b, (a - b) * 100, ca, fb, (ca - fb) * 100))
    summ[m] = dict(subset_mean_pt=float(np.mean(sub)), subset_worst_pt=float(max(sub)), full_mean_pt=float(np.mean(full)),
                   full_sd_pt=float(np.std(full, ddof=1)), full_worst_pt=float(max(full)), full_seeds_above_1pt=int(sum(x > 1 for x in full)))
with open(out / "H1_clean_cost.csv", "w") as fh:
    fh.write("model,seed,subset_clean,subset_finetuned,subset_drop_pt,full_clean,full_finetuned,full_drop_pt\n")
    for r in rows:
        fh.write(",".join(str(round(x, 6)) if isinstance(x, float) else str(x) for x in r) + "\n")
(out / "H1_summary.json").write_text(json.dumps(summ, indent=2))
for m, v in summ.items():
    print(m, {k: round(x, 3) for k, x in v.items()})
