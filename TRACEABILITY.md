# Traceability: paper tables and figures to release files

Maps each table and figure of the paper to the result file it comes from and the script that produced it. Paths are relative to the root of this release. Per-run `metrics.json` and `transfer_matrix.json` files are under `results/runs/`; run-folder names follow the study's working layout, and `__v2` marks a rerun that was used. Model checkpoints and per-window predictions are not bundled.

| Paper item | Content | Source file(s) | Producing script |
|---|---|---|---|
| Table 1 | Architectures: parameters, MFLOPs per window | Analytic count (see paper); parameter counts in `results/runs/clean_trained/*/metrics.json` and `results/runs/ablation_dense_expert/*/metrics.json` (`n_params`) | none |
| Table 2 | Configuration of the evaluated TRACE-MoE | `src/trace_iomt/config.py`, `src/trace_iomt/models/networks.py`, `scripts/04_train_deep.py` | none |
| Table 3 | Hypotheses and decision rules | Manuscript | none |
| Table 4 (H1) | Clean macro-F1 change after adversarial fine-tuning, balanced set and full test split | `results/runs/robustness/*/metrics.json`; full test split `results/h1_full_test/H1_clean_cost.csv`, `H1_summary.json` | `scripts/06_robustness.py`, `scripts/h1_full_test.py` |
| Table 5 (H2, H3) | AUC-robustness and worst-case F1, five seeds | `results/runs/robustness/*/metrics.json` | `scripts/06_robustness.py` |
| Table 6 | Paired bootstrap 95% CIs and Holm-adjusted paired t-tests | `results/bootstrap_cis.json`, `results/bootstrap_cis.md`, `results/label_levels/holm_comparisons.csv` | `scripts/06_robustness.py`, `scripts/holm_comparisons.py` |
| Table 7 (H4) | Macro-F1 at eps 0.25 per seed after fine-tuning | `results/runs/robustness/*/metrics.json` | `scripts/06_robustness.py` |
| Table 8 | Mean macro-F1 rank per budget after fine-tuning | `results/runs/robustness/*/metrics.json` | `scripts/06_robustness.py` |
| Table 9 (H5) | Dense-expert variant versus full TRACE-MoE and Transformer, five seeds | `results/h5_five_seed/`; inputs `results/runs/robustness_variant/*dense_expert*/metrics.json`, `results/runs/robustness/*/metrics.json` | `scripts/h5_five_seed.py` |
| Section 5.4 (H5 per class) | Dense minus full per class at eps 0.25 | `results/saved_analyses_S/S4_h5_per_class_dense_minus_full.csv` | `scripts/saved_analyses.py` |
| Table 10 | Routing instability under 5-step PGD (clean-trained TRACE-MoE) | `results/e4_routing_stability/routing_instability.json` | `scripts/e4_routing_stability.py` |
| Table 11 | Transfer-attack matrix at eps 0.25 | `results/runs/robustness/transfer_matrix_*/transfer_matrix.json` | `scripts/06_robustness.py` |
| Table 12 | White-box and cross-architecture ASR by budget | `results/e6_transfer_multi_eps/transfer_multi_eps.json` | `scripts/e6_transfer_multi_eps.py` |
| Table 13 | Component ablation, five seeds | `results/component_ablation_five_seed/component_ablation_summary.json`, `results/runs/robustness_variant/*/metrics.json`, `results/ablation_history/` | `scripts/05_ablation.py`, `scripts/06b_robustness_variant.py`, `scripts/ablation_driver.py`, `scripts/component_ablation_five_seed.py` |
| Table 14 | Single-start 20-step PGD versus five restarts of 5-step PGD, five seeds | `results/e1_pgd_restarts/restarts5_seed*.json`, `restarts5_five_seed.csv`, `restarts5_five_seed_summary.json` | `scripts/e1_pgd_restarts.py`, `scripts/e1_pgd_restarts_seeds.py`, `scripts/restarts5_five_seed.py` |
| Table 15 | Five restarts of the 20-step PGD, clean-trained models | `results/pgd_restarts20/*.json`, `results/saved_analyses_S/S5_paired_statistics.csv`, `S5_model_ranking_per_seed.csv` | `scripts/pgd_restarts20.py`, `scripts/saved_analyses.py` |
| Table 16 | Class-wise F1 after fine-tuning | `results/saved_artifact_analyses/s2_classwise_long.csv` | `scripts/classwise_f1.py` |
| Table 17 | Robustness at the binary, six-category and 19-class levels | `results/label_levels/levels_summary.csv`, `levels_per_seed.csv` | `scripts/label_levels.py` |
| Table 18 | Paired comparisons at the binary and six-category levels | `results/label_levels/levels_bootstrap.csv`, `holm_comparisons.csv`, `holm_summary.json` | `scripts/label_levels.py`, `scripts/holm_comparisons.py` |
| Fig 1 | TRACE-MoE data-flow architecture | none (drawing) | `figures/gen_fig1_dataflow.py` |
| Fig 2 | Evaluation workflow | none (drawing) | `figures/gen_fig2_workflow.py` |
| Fig 3 | Robustness curves, mean +/- 1 SD over five seeds | `results/runs/robustness/*/metrics.json` | `figures/gen_fig3_robustness.py` |
| Fig 4 | Compute cost versus AUC-robustness | Tables 1 and 5 | `figures/gen_fig4_cost_robustness.py` |

## Statements in the text that rest on analyses of saved results

| Text item | Source file(s) | Producing script |
|---|---|---|
| Router-aware attacks against the standard attack | `results/router_attack/trace_moe_seed*.json`, `results/saved_analyses_S/S5_paired_statistics.csv` | `scripts/router_attack.py`, `scripts/saved_analyses.py` |
| Full-test clean macro-F1 and micro-F1, subset-versus-full difference, calibration error (Section 4.2) | `results/saved_analyses_S/S1_*.csv`, `S2_subset_vs_full_clean.csv`, `S6_calibration_full_test_clean.csv`; binary and six-category clean values in `results/label_levels/` | `scripts/saved_analyses.py`, `scripts/label_levels.py` |
| Router instability versus eps 0.25 deficit | `results/saved_artifact_analyses/s3_routing_vs_deficit.csv` | `scripts/routing_vs_deficit.py` |
| Conditional ASR bounds, per-class degradation, class variance, transfer asymmetry, clean versus attacked F1 | `results/saved_artifact_analyses/a_suite/` | `scripts/saved_artifact_suite.py` |
| Routing change rate under 5-step PGD, per-class diagnostics, where attacked windows go | `results/saved_diagnostics_B/` | `scripts/saved_diagnostics.py` |
| Dense-expert training histories, expert load, training length versus robustness | `results/ablation_history/*dense_expert*`, `results/saved_analyses_S/S3_*.csv`, `S7_*.csv`, `S8_*.csv` | `scripts/saved_analyses.py` |

## Checksums

`SHASUMS` lists the SHA-256 of every file in this release except itself. Verify with `sha256sum -c SHASUMS` from the release root.
