"""Step 6b. Adversarial robustness on ABLATION variants (H5).

For each specified ablation variant (defined under cfg.ablation.variants):
  1. Apply the variant's config overrides to build the correct architecture
  2. Load the pre-trained variant weights from results/ablation/<name>/model.pt
     (produced by Script 05) via load_or_train_deep(strict=True)
  3. Run PGD curve on clean model
  4. 3-epoch adversarial fine-tune
  5. Run PGD curve on adv-FT model
  6. Save to results/robustness_variant/<model>_<regime>_T<T>_<variant>_seed<k>/

Does NOT retrain the ablation variants — strict=True ensures loading only.
No transfer matrix; focus is on per-variant pre/post adv-FT robustness curves.
"""
import time

from _common import setup
from trace_iomt.attacks import adversarial_finetune, attack_eval_starts, robustness_curve
from trace_iomt.config import apply_overrides
from trace_iomt.experiment import load_or_train_deep, load_prepared, run_dir, save_run
from trace_iomt.train import evaluate
from trace_iomt.utils import now_iso, resolve_device, set_seed


def add(p):
    p.add_argument("--variants", nargs="+", required=True,
                   help="Ablation variant names (e.g. dense_expert no_experts)")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--regime", default="official")


def main():
    args, cfg, log = setup(
        "Adversarial robustness on ablation variants", "06b_robustness_variant", add)
    rc = cfg["robustness"]
    T = cfg["windows"]["length"]
    base_model = cfg["ablation"].get("model", cfg["main"]["reference_model"])
    device = resolve_device(cfg["train"]["device"])
    df = load_prepared(cfg)

    for seed in args.seeds:
        wd = None
        for variant in args.variants:
            overrides = cfg["ablation"]["variants"].get(variant)
            if overrides is None:
                log.warning(f"Variant '{variant}' not found in cfg.ablation.variants; skipping")
                continue

            # Apply variant's architecture overrides (e.g. model.moe.routing=dense for dense_expert)
            c = apply_overrides({**cfg, "model": {**cfg["model"], "name": base_model}}, overrides)
            model_name = c["model"]["name"]

            # Load the pre-trained variant model from results/ablation/<name>/model.pt
            # strict=True: fail loudly if variant model.pt is missing
            model, wd = load_or_train_deep(
                df, c, model_name, args.regime, seed, "ablation",
                log, T=T, tag=variant, wd=wd, strict=True)

            # Compute attack windows (same subsample policy as Script 06)
            starts = attack_eval_starts(wd, rc["max_eval_windows"], seed, 0)

            log.info(f"[{variant} seed {seed}] PGD on {len(starts):,} test windows")
            set_seed(seed)
            started_at = now_iso()
            t0 = time.time()
            curve = robustness_curve(model, wd, c, device, starts, log)
            attack_s = time.time() - t0

            # Adversarial fine-tune (3 epochs by default per cfg.robustness.adv_finetune_epochs)
            c2 = {**c, "train": {**c["train"], "seed": seed}}
            model = adversarial_finetune(model, wd, c2, device, log)
            clean_after, _, _ = evaluate(model, wd, "test", device, c)

            # Second PGD curve on adv-FT'd model
            curve_adv = robustness_curve(model, wd, c, device, starts, log)

            name = f"{model_name}_{args.regime}_T{T}_{variant}_seed{seed}"
            meta = dict(
                experiment="robustness_variant", run=name, model=model_name, family="deep",
                regime=args.regime, seed=seed, T=T, tag=variant, started_at=started_at,
                attack_seconds=round(attack_s, 1), n_attack_windows=int(len(starts)),
                epsilons=rc["epsilons"], mutable_features=rc["mutable_features"],
                curve_clean_model=curve, curve_adv_finetuned=curve_adv,
                ablation_variant=variant, source_model_path=str(
                    _source_path(c, model_name, args.regime, T, variant, seed)))
            save_run(run_dir(c, "robustness_variant", name), c, meta, clean_after)


def _source_path(cfg, model_name, regime, T, variant, seed):
    """Documented path to the source model.pt for provenance in metrics.json."""
    from pathlib import Path
    rd = cfg.get("paths", {}).get("results_dir", "results")
    return Path(rd) / "ablation" / f"{model_name}_{regime}_T{T}_{variant}_seed{seed}" / "model.pt"


if __name__ == "__main__":
    main()
