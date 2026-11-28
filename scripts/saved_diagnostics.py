"""Saved-result diagnostics (exploratory, post hoc), saved files only, CPU only, no model is loaded or trained.

Inputs (read only): results_v3_paper2/robustness/<model>_official_T16_seed<k>*/metrics.json (curve_clean_model,
curve_adv_finetuned; 4,905-window balanced attack set) and results_v3_paper2/e4_routing_stability/routing_instability.json
(clean-trained TRACE-MoE, 5-step PGD, seeds 42 to 46).
Outputs: results_v3_paper2/saved_diagnostics_20261124/ (refuses to overwrite):
  B1_per_class_f1.csv          per-class F1 (19 classes) by model, condition, eps, mean and sd over seeds
  B2_macro_vs_micro.csv        macro-F1, accuracy (= micro-F1 for single-label data), weighted-F1, balanced accuracy by model, condition, eps
  B3_routing_under_attack.csv  routing change rate, Jaccard, expert shares, normalised entropy by eps (mean, sd over seeds)
  B4_weakest_classes_eps05.csv five lowest per-class F1 at eps 0.5 by model and condition
  README.md                    what each file is and what could not be computed
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results_v3_paper2"
OUT = R / "saved_diagnostics_20261124"
assert not OUT.exists(), "output folder exists; not overwriting"
OUT.mkdir(parents=True)
MODELS = ["trace_moe", "transformer", "bilstm_dnn", "tfsage_lite"]
SEEDS = list(range(42, 47))
EPS = ["0.0", "0.05", "0.1", "0.25", "0.5"]
CONDS = {"clean_trained": "curve_clean_model", "adv_finetuned": "curve_adv_finetuned"}


def load(m, s):
    # newest run folder for the stem (append-only __vN), same convention as latest_run_dir
    stem = f"{m}_official_T16_seed{s}"
    ds = sorted(p for p in (R / "robustness").glob(stem + "*") if (p / "metrics.json").exists())
    assert ds, f"missing {stem}"
    return json.loads((ds[-1] / "metrics.json").read_text(encoding="utf-8")), ds[-1].name


rows1, rows2, used = [], [], []
for m in MODELS:
    for s in SEEDS:
        d, name = load(m, s)
        used.append(f"{m} seed {s}: {name}")
        for cname, key in CONDS.items():
            for e in EPS:
                lv = d[key][e]["label19"]
                rows2.append(dict(model=m, cond=cname, seed=s, eps=float(e), macro_f1=lv["macro_f1"],
                                  accuracy=lv["accuracy"], weighted_f1=lv["weighted_f1"],
                                  balanced_accuracy=lv["balanced_accuracy"]))
                for cls, v in lv["per_class"].items():
                    rows1.append(dict(model=m, cond=cname, seed=s, eps=float(e), cls=cls, f1=v["f1"], recall=v["recall"],
                                      support=v["support"]))
df1 = pd.DataFrame(rows1)
df2 = pd.DataFrame(rows2)

g1 = df1.groupby(["model", "cond", "eps", "cls"]).agg(f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
                                                       recall_mean=("recall", "mean"), n_seeds=("seed", "nunique")).reset_index()
g1.to_csv(OUT / "B1_per_class_f1.csv", index=False)

g2 = df2.groupby(["model", "cond", "eps"]).agg(
    macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
    accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
    weighted_f1_mean=("weighted_f1", "mean"), balanced_acc_mean=("balanced_accuracy", "mean")).reset_index()
g2.to_csv(OUT / "B2_macro_vs_micro.csv", index=False)

w = g1[g1.eps == 0.5].sort_values(["model", "cond", "f1_mean"]).groupby(["model", "cond"]).head(5)
w.to_csv(OUT / "B4_weakest_classes_eps05.csv", index=False)

r = json.loads((R / "e4_routing_stability" / "routing_instability.json").read_text(encoding="utf-8"))
rows3 = []
for s in SEEDS:
    sd = r[str(s)]
    clean = np.array(sd["clean_expert_dist"], float)
    for e in EPS:
        a = np.array(sd[e]["adv_expert_dist"], float)
        ent = float(-(a[a > 0] * np.log(a[a > 0])).sum() / math.log(len(a)))
        rows3.append(dict(seed=s, eps=float(e), change_rate=sd[e]["instability_rate"], jaccard=sd[e]["jaccard"],
                          max_share=float(a.max()), min_share=float(a.min()), norm_entropy=ent,
                          **{f"share_e{i}": float(a[i]) for i in range(len(a))}, clean_max_share=float(clean.max())))
d3 = pd.DataFrame(rows3)
g3 = d3.groupby("eps").agg(change_rate_mean=("change_rate", "mean"), change_rate_sd=("change_rate", "std"),
                           jaccard_mean=("jaccard", "mean"), max_share_mean=("max_share", "mean"),
                           min_share_mean=("min_share", "mean"), norm_entropy_mean=("norm_entropy", "mean"),
                           n_seeds=("seed", "nunique")).reset_index()
g3.to_csv(OUT / "B3_routing_under_attack.csv", index=False)
d3.to_csv(OUT / "B3_routing_under_attack_per_seed.csv", index=False)

(OUT / "README.md").write_text(
    "# Saved-result diagnostics B (exploratory, post hoc)\n\n"
    "Script scripts/saved_diagnostics.py. CPU only, saved files only, nothing trained, nothing overwritten.\n\n"
    "Run folders used (newest __vN per stem):\n" + "\n".join("- " + u for u in used) + "\n\n"
    "Files: B1 per-class F1 (mean and sd over 5 seeds, 4,905-window balanced attack set); B2 macro-F1 vs accuracy "
    "(accuracy equals micro-F1 for single-label data) vs weighted-F1; B3 routing change under 5-step PGD for clean-trained "
    "TRACE-MoE (e4 file); B4 five weakest classes at eps 0.5.\n\n"
    "Not computable from saved files (stated, not estimated): routing change and expert-output similarity for the "
    "ADVERSARIALLY FINE-TUNED models (models and per-window outputs were not saved), expert-output similarity for any model, "
    "routing statistics for the dense-expert variant, and anything on the full test set (the balanced subset is 4,905 windows, "
    "so macro-F1 and accuracy here are not full-test micro/macro values).\n", encoding="utf-8")
print("done", OUT)
print(g2[g2.model.isin(["trace_moe"])].round(4).to_string())
print(g3.round(4).to_string())
