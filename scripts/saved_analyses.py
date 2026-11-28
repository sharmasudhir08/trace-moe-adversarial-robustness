"""S1 to S8: exploratory analyses of SAVED artifacts, CPU only. No model is loaded, trained or attacked.

Inputs (read only):
  results_v2/main/<model>_official_T16_seed<k>/{predictions.npz, history.csv, metrics.json}   (clean-trained, full test set)
  results_v3_paper2/robustness/*/metrics.json, robustness_variant/*/metrics.json, ablation/*/{history.csv,metrics.json}
  results_v3_paper2/pgd_restarts20_20261124/*.json, router_attack_20261124/*.json
Output: results_v3_paper2/saved_analyses_<date>/ (refuses to overwrite). Exploratory, post hoc; no verdict is changed.
Usage: python scripts/saved_analyses.py <date> [S1 S2 ...]
"""
import json, sys, glob, math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trace_iomt.data.windows import class_balanced_sample  # noqa: E402

R = ROOT / "results_v3_paper2"
V2 = ROOT / "results_v2" / "main"
date = sys.argv[1]
which = set(sys.argv[2:]) or {f"S{i}" for i in range(1, 9)}
OUT = R / f"saved_analyses_{date}"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["trace_moe", "transformer", "bilstm_dnn", "tfsage_lite"]
SEEDS = [42, 43, 44, 45, 46]
ES = ["0.0", "0.05", "0.1", "0.25", "0.5"]
EPS = [0.0, 0.05, 0.1, 0.25, 0.5]
rng = np.random.default_rng(20261125)
LOG = []


def log(s):
    print(s, flush=True)
    LOG.append(s)


def boot_ci(v, n=10000):
    v = np.asarray(v, float)
    m = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main_dir(m, s):
    ds = sorted(p for p in V2.glob(f"{m}_official_T16_seed{s}*") if (p / "predictions.npz").exists())
    assert ds, (m, s)
    return ds[-1]


def full_runs(base, stem):
    """all full-depth runs (n_attack_windows >= 4000), oldest first (base name, then __v2, ...)"""
    res = []
    for p in sorted(base.glob(stem + "*")):
        if p.name != stem and not p.name.startswith(stem + "__v"):
            continue
        mj = p / "metrics.json"
        if mj.exists():
            m = json.loads(mj.read_text(encoding="utf-8"))
            if m.get("n_attack_windows", 0) >= 4000 and sorted(m["curve_adv_finetuned"]) == ES:
                res.append((p, m))
    return res


def confusion(y, p, k):
    return np.bincount(y.astype(np.int64) * k + p.astype(np.int64), minlength=k * k).reshape(k, k)


def prf(cm):
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1).astype(float)
    pred = cm.sum(0).astype(float)
    rec = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1, sup


def class_names(m, s):
    mj = json.loads((main_dir(m, s) / "metrics.json").read_text(encoding="utf-8"))
    return list(mj["test"]["label19"]["per_class"].keys())


def auc(curve_f1):
    return float(np.trapezoid(curve_f1, EPS)) / (EPS[-1] - EPS[0])


# ------------------------------------------------------------------ S1, S2, S6, S7 (need predictions.npz)
rows1, rowspc, rows2, rows6, rows7, rows7c = [], [], [], [], [], []
names = class_names("trace_moe", 43)
if which & {"S1", "S2", "S6", "S7"}:
    for m in MODELS:
        for s in SEEDS:
            d = main_dir(m, s)
            z = np.load(d / "predictions.npz")
            y = z["y_true_label19"]
            pr = z["proba_label19"].astype(np.float32)
            yp = z["y_pred_label19"]
            mj = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["test"]["label19"]
            cm = confusion(y, yp, 19)
            prec, rec, f1, sup = prf(cm)
            present = sup > 0
            macro = float(f1[present].mean())
            acc = float(np.trace(cm) / cm.sum())
            wf1 = float((f1 * sup).sum() / sup.sum())
            bal = float(rec[present].mean())
            if "S1" in which:
                rows1.append(dict(model=m, seed=s, run=d.name, n_test=int(cm.sum()), macro_f1=macro, micro_f1_accuracy=acc,
                                  weighted_f1=wf1, balanced_acc=bal, saved_macro_f1=mj["macro_f1"], saved_accuracy=mj["accuracy"],
                                  abs_diff_macro=abs(macro - mj["macro_f1"]), abs_diff_acc=abs(acc - mj["accuracy"]),
                                  n_classes_present=int(present.sum())))
                for i, c in enumerate(names):
                    rowspc.append(dict(model=m, seed=s, cls=c, support=int(sup[i]), base_rate=float(sup[i] / sup.sum()),
                                       precision=prec[i], recall=rec[i], f1=f1[i]))
            if "S2" in which:
                idx = np.sort(class_balanced_sample(y, max(1, 5000 // len(np.unique(y))), s))
                cmb = confusion(y[idx], yp[idx], 19)
                _, recb, f1b, supb = prf(cmb)
                macro_b = float(f1b[supb > 0].mean())
                rb = [p for p in sorted((R / "robustness").glob(f"{m}_official_T16_seed{s}*")) if (p / "metrics.json").exists()]
                rb = [p for p in rb if json.loads((p / "metrics.json").read_text(encoding="utf-8")).get("n_attack_windows", 0) >= 4000]
                ref = None
                if rb:
                    ref = json.loads((rb[-1] / "metrics.json").read_text(encoding="utf-8"))["curve_clean_model"]["0.0"]["label19"]["macro_f1"]
                rows2.append(dict(model=m, seed=s, n_subset=int(len(idx)), subset_macro_f1_from_saved_predictions=macro_b,
                                  saved_clean_macro_f1_eps0_on_attack_set=ref,
                                  abs_diff_alignment_check=None if ref is None else abs(macro_b - ref),
                                  full_test_macro_f1=macro, subset_minus_full=macro_b - macro,
                                  subset_accuracy=float(np.trace(cmb) / cmb.sum()), full_accuracy=acc))
            if "S6" in which:
                n = len(y)
                conf = pr.max(1)
                corr = (pr.argmax(1) == y).astype(np.float32)
                bins = np.linspace(0, 1, 16)
                ece = 0.0
                bi = np.clip(np.digitize(conf, bins[1:-1]), 0, 14)
                for b in range(15):
                    mk = bi == b
                    if mk.any():
                        ece += mk.sum() / n * abs(corr[mk].mean() - conf[mk].mean())
                oh = np.zeros_like(pr)
                oh[np.arange(n), y] = 1
                brier = float(((pr - oh) ** 2).sum(1).mean())
                nll = float(-np.log(np.clip(pr[np.arange(n), y], 1e-12, 1)).mean())
                rows6.append(dict(model=m, seed=s, ece_15bin=float(ece), saved_ece=mj.get("ece"), brier=brier, nll=nll, accuracy=acc))
            if "S7" in which and m == "trace_moe":
                rt = z["route"].astype(np.int64)
                ne = int(rt.max()) + 1
                tab = np.zeros((19, ne))
                for k in range(19):
                    sel = rt[y == k]
                    if len(sel):
                        tab[k] = np.bincount(sel, minlength=ne) / len(sel)
                share = np.bincount(rt, minlength=ne) / len(rt)
                ent = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum() / math.log(len(p)))
                rows7.append(dict(seed=s, **{f"share_e{i}": float(share[i]) for i in range(ne)}, max_share=float(share.max()),
                                  norm_entropy=ent(share)))
                for k, c in enumerate(names):
                    rows7c.append(dict(seed=s, cls=c, support=int((y == k).sum()), max_expert=int(tab[k].argmax()),
                                       max_expert_share=float(tab[k].max()), class_norm_entropy=ent(tab[k]),
                                       **{f"share_e{i}": float(tab[k][i]) for i in range(ne)}))
            del z, pr
            log(f"done predictions {m} seed {s}")

if "S1" in which:
    d1 = pd.DataFrame(rows1)
    d1.to_csv(OUT / "S1_full_test_clean_summary.csv", index=False)
    g = d1.groupby("model").agg(macro_mean=("macro_f1", "mean"), macro_sd=("macro_f1", "std"), micro_mean=("micro_f1_accuracy", "mean"),
                               micro_sd=("micro_f1_accuracy", "std"), weighted_mean=("weighted_f1", "mean"), balanced_mean=("balanced_acc", "mean"),
                               max_abs_diff_vs_saved_macro=("abs_diff_macro", "max"), max_abs_diff_vs_saved_acc=("abs_diff_acc", "max")).reset_index()
    g.to_csv(OUT / "S1_full_test_clean_by_model.csv", index=False)
    dpc = pd.DataFrame(rowspc)
    dpc.groupby(["model", "cls"]).agg(support_mean=("support", "mean"), base_rate=("base_rate", "mean"), f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
                                      recall_mean=("recall", "mean"), precision_mean=("precision", "mean")).reset_index().to_csv(OUT / "S1_per_class_full_test_clean.csv", index=False)
    log("S1\n" + g.round(4).to_string())
if "S2" in which:
    d2 = pd.DataFrame(rows2)
    d2.to_csv(OUT / "S2_subset_vs_full_clean.csv", index=False)
    ok = d2["abs_diff_alignment_check"].dropna()
    log(f"S2 alignment check: n={len(ok)}, max abs diff {ok.max():.2e}" if len(ok) else "S2 alignment check: no reference")
    log(d2.groupby("model")[["subset_macro_f1_from_saved_predictions", "full_test_macro_f1", "subset_minus_full"]].mean().round(4).to_string())
if "S6" in which:
    d6 = pd.DataFrame(rows6)
    d6.to_csv(OUT / "S6_calibration_full_test_clean.csv", index=False)
    log("S6\n" + d6.groupby("model")[["ece_15bin", "saved_ece", "brier", "nll"]].mean().round(4).to_string())
if "S7" in which:
    pd.DataFrame(rows7).to_csv(OUT / "S7_trace_moe_clean_expert_load.csv", index=False)
    pd.DataFrame(rows7c).to_csv(OUT / "S7_trace_moe_clean_route_by_class.csv", index=False)
    log("S7 load\n" + pd.DataFrame(rows7).round(4).to_string())

# ------------------------------------------------------------------ S3 and S4 (dense expert vs full MoE)
if which & {"S3", "S4"}:
    dense_all, full_all = {}, {}
    for s in SEEDS:
        dense_all[s] = full_runs(R / "robustness_variant", f"trace_moe_official_T16_dense_expert_seed{s}")
        full_all[s] = full_runs(R / "robustness", f"trace_moe_official_T16_seed{s}")
    rows3 = []
    for s in SEEDS:
        for tag, runs in (("dense_expert", dense_all[s]), ("full", full_all[s])):
            for j, (p, m) in enumerate(runs):
                rec = dict(variant=tag, seed=s, run=p.name, order_oldest_first=j)
                for cond, key in (("clean", "curve_clean_model"), ("advft", "curve_adv_finetuned")):
                    f1s = [m[key][e]["label19"]["macro_f1"] for e in ES]
                    rec.update({f"{cond}_f1_{e}": f for e, f in zip(ES, f1s)}, **{f"{cond}_auc": auc(f1s)})
                # training history from the clean-trained model folder
                hist = None
                if tag == "dense_expert":
                    stem = f"trace_moe_official_T16_dense_expert_seed{s}"
                    hs = sorted(p2 for p2 in (R / "ablation").glob(stem + "*") if (p2 / "history.csv").exists())
                    hist = hs[min(j, len(hs) - 1)] if hs else None
                else:
                    hist = main_dir("trace_moe", s)
                if hist is not None:
                    h = pd.read_csv(hist / "history.csv")
                    rec.update(history_folder=hist.name, epochs_run=int(len(h)), best_epoch=int(h["val_macro_f1_label19"].idxmax() + 1),
                               best_val_f1=float(h["val_macro_f1_label19"].max()), last_train_loss=float(h["train_loss"].iloc[-1]))
                rows3.append(rec)
    d3 = pd.DataFrame(rows3)
    d3.to_csv(OUT / "S3_dense_vs_full_runs_and_training.csv", index=False)
    log("S3\n" + d3[["variant", "seed", "run", "epochs_run", "best_epoch", "clean_f1_0.5", "advft_f1_0.25", "advft_f1_0.5", "advft_auc"]].round(4).to_string())
    # per-class seed 42 versus others (dense expert, oldest run)
    pcs = []
    for s in SEEDS:
        if dense_all[s]:
            p, m = dense_all[s][0]
            for cond, key in (("clean", "curve_clean_model"), ("advft", "curve_adv_finetuned")):
                for e in ("0.25", "0.5"):
                    for c, v in m[key][e]["label19"]["per_class"].items():
                        pcs.append(dict(seed=s, cond=cond, eps=float(e), cls=c, f1=v["f1"]))
    dpc = pd.DataFrame(pcs)
    pv = dpc.pivot_table(index=["cond", "eps", "cls"], columns="seed", values="f1")
    pv["seed42_minus_mean_others"] = pv[42] - pv[[43, 44, 45, 46]].mean(axis=1)
    pv.reset_index().to_csv(OUT / "S3_dense_expert_per_class_seed42_vs_others.csv", index=False)
    if "S4" in which:
        rows4 = []
        for e in ("0.25", "0.5"):
            dif = {}
            for s in SEEDS:
                if not dense_all[s] or not full_all[s]:
                    continue
                d_pc = dense_all[s][0][1]["curve_adv_finetuned"][e]["label19"]["per_class"]
                f_pc = full_all[s][-1][1]["curve_adv_finetuned"][e]["label19"]["per_class"]
                for c in d_pc:
                    dif.setdefault(c, []).append(d_pc[c]["f1"] - f_pc[c]["f1"])
            for c, v in dif.items():
                lo, hi = boot_ci(v)
                rows4.append(dict(eps=float(e), cls=c, n_seeds=len(v), mean_dense_minus_full=float(np.mean(v)), boot95_lo=lo, boot95_hi=hi,
                                  seeds_dense_better=int(sum(x > 0 for x in v))))
        d4 = pd.DataFrame(rows4).sort_values(["eps", "mean_dense_minus_full"], ascending=[True, False])
        d4.to_csv(OUT / "S4_h5_per_class_dense_minus_full.csv", index=False)
        log("S4 top classes eps 0.25\n" + d4[d4.eps == 0.25].head(6).round(4).to_string())
        log("S4 bottom classes eps 0.25\n" + d4[d4.eps == 0.25].tail(4).round(4).to_string())

# ------------------------------------------------------------------ S5 (paired statistics on the C1 files)
if "S5" in which:
    rest = {}
    for m in MODELS:
        for s in SEEDS:
            f = R / "pgd_restarts20_20261124" / f"{m}_seed{s}.json"
            rest[(m, s)] = json.loads(f.read_text(encoding="utf-8"))
    rows5 = []
    for m in MODELS:
        d1_ = [rest[(m, s)]["auc_rob_K1"] for s in SEEDS]
        d5_ = [rest[(m, s)]["auc_rob_K5"] for s in SEEDS]
        drop = [a - b for a, b in zip(d1_, d5_)]
        lo, hi = boot_ci(drop)
        f1d = [rest[(m, s)]["f1_eps05_K1"] - rest[(m, s)]["f1_eps05_K5"] for s in SEEDS]
        lo2, hi2 = boot_ci(f1d)
        rows5.append(dict(analysis="restart_drop", model=m, mean_auc_K1=float(np.mean(d1_)), mean_auc_K5=float(np.mean(d5_)), mean_auc_drop=float(np.mean(drop)),
                          auc_drop_lo=lo, auc_drop_hi=hi, seeds_with_drop=int(sum(x > 0 for x in drop)), mean_f1_eps05_drop=float(np.mean(f1d)),
                          f1_drop_lo=lo2, f1_drop_hi=hi2))
    for K in ("K1", "K5"):
        for b in MODELS[1:]:
            dif = [rest[("trace_moe", s)]["auc_rob_" + K] - rest[(b, s)]["auc_rob_" + K] for s in SEEDS]
            lo, hi = boot_ci(dif)
            rows5.append(dict(analysis=f"trace_moe_minus_baseline_auc_{K}", model=b, mean_auc_K1=float(np.mean(dif)), auc_drop_lo=lo, auc_drop_hi=hi,
                              seeds_with_drop=int(sum(x > 0 for x in dif))))
    rank_rows = []
    for K in ("K1", "K5"):
        for s in SEEDS:
            order = sorted(MODELS, key=lambda mm: -rest[(mm, s)]["auc_rob_" + K])
            rank_rows.append(dict(K=K, seed=s, order=" > ".join(order), trace_moe_rank=order.index("trace_moe") + 1))
    rt = {}
    for s in SEEDS:
        rt[s] = json.loads((R / "router_attack_20261124" / f"trace_moe_seed{s}.json").read_text(encoding="utf-8"))
    for var in ("soft", "eot"):
        dif = [rt[s]["auc_rob"][var] - rt[s]["auc_rob"]["standard"] for s in SEEDS]
        lo, hi = boot_ci(dif)
        rows5.append(dict(analysis=f"router_{var}_minus_standard_auc", model="trace_moe", mean_auc_K1=float(np.mean(dif)), auc_drop_lo=lo, auc_drop_hi=hi,
                          seeds_with_drop=int(sum(x < 0 for x in dif))))
    d5 = pd.DataFrame(rows5)
    d5.to_csv(OUT / "S5_paired_statistics.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(OUT / "S5_model_ranking_per_seed.csv", index=False)
    log("S5\n" + d5.round(4).to_string())
    log("S5 ranking\n" + pd.DataFrame(rank_rows).to_string())

# ------------------------------------------------------------------ S8 (training length vs robustness)
if "S8" in which:
    rows8 = []
    for m in MODELS:
        for s in SEEDS:
            d = main_dir(m, s)
            h = pd.read_csv(d / "history.csv")
            rb = [p for p in sorted((R / "robustness").glob(f"{m}_official_T16_seed{s}*")) if (p / "metrics.json").exists()]
            full = [(p, json.loads((p / "metrics.json").read_text(encoding="utf-8"))) for p in rb]
            full = [x for x in full if x[1].get("n_attack_windows", 0) >= 4000]
            p, mm = full[-1]
            rows8.append(dict(model=m, seed=s, epochs_run=int(len(h)), best_epoch=int(h["val_macro_f1_label19"].idxmax() + 1),
                              best_val_f1=float(h["val_macro_f1_label19"].max()),
                              auc_clean_trained=auc([mm["curve_clean_model"][e]["label19"]["macro_f1"] for e in ES]),
                              auc_advft=auc([mm["curve_adv_finetuned"][e]["label19"]["macro_f1"] for e in ES])))
    d8 = pd.DataFrame(rows8)
    d8.to_csv(OUT / "S8_training_length_vs_robustness.csv", index=False)
    from scipy.stats import spearmanr
    cr = []
    for m in MODELS:
        x = d8[d8.model == m]
        for col in ("auc_clean_trained", "auc_advft"):
            r_, p_ = spearmanr(x["epochs_run"], x[col])
            cr.append(dict(model=m, target=col, spearman_rho=float(r_), p_exact_n5=float(p_), n=len(x)))
    pd.DataFrame(cr).to_csv(OUT / "S8_spearman_epochs_vs_auc.csv", index=False)
    log("S8\n" + d8.round(4).to_string())
    log("S8 spearman (n=5, descriptive)\n" + pd.DataFrame(cr).round(3).to_string())

(OUT / ("README_" + "_".join(sorted(which)) + ".md")).write_text(
    "# Analyses S1 to S8 (exploratory, post hoc, CPU only, saved artifacts only)\n\n"
    f"Script scripts/saved_analyses.py {date}. Nothing trained, attacked or overwritten. Executed: {sorted(which)}.\n\n"
    "Notes: S1, S2, S6, S7 use FULL-TEST CLEAN predictions of the clean-trained models (results_v2/main) and say nothing about attacked data. "
    "S2 reproduces the balanced evaluation sample with class_balanced_sample(labels, 5000//19, seed) and checks that the macro-F1 on it equals the saved eps = 0 value; "
    "see abs_diff_alignment_check. S3 and S4 pin the OLDEST full-depth dense-expert run per seed (seed 42 original), and list any repeat separately in S3. "
    "S5 and S8 have n = 5 seeds (bootstrap percentile intervals, Spearman p exact only for n = 5, descriptive). Per-window attacked predictions and fine-tuned "
    "models were not saved, so nothing about them is computed.\n\n```\n" + "\n".join(LOG) + "\n```\n", encoding="utf-8")
print("done", OUT)
