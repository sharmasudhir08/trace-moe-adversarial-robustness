# Adversarial Robustness of a Mixture-of-Experts Network Intrusion Detector: A Multi-Seed Evaluation on Medical IoT Traffic

Code, figures, summary result files and saved-result analyses for the paper above (Sudhir Kumar Sharma, Sneha Vasishth and Ankit Agrawal, 2026). The compiled manuscript is not part of this repository.

## Overview

The study evaluates the adversarial robustness of TRACE-MoE, a mixture-of-experts intrusion detector, and three comparison architectures (Transformer, BiLSTM-DNN, TF-SAGE-lite) under white-box, feature-space 20-step PGD on the CICIoMT2024 Wi-Fi/MQTT dataset, before and after adversarial fine-tuning.

**Five seeds (42 to 46), five hypotheses (H1 to H5).**

## Hypotheses

| ID | Topic | Verdict |
|---|---|---|
| H1 | Adversarial fine-tuning costs at most 1 pt clean macro-F1 per model | Supported |
| H2 | TRACE-MoE has higher AUC-robustness than each baseline after adversarial fine-tuning | Mixed |
| H3 | TRACE-MoE has higher worst-case macro-F1 at eps = 0.5 than each baseline after adversarial fine-tuning | Mixed |
| H4 | TRACE-MoE has the best mean macro-F1 rank at eps = 0.25 | Not supported |
| H5 | A dense-expert variant (no routing) closes at least 50% of the TRACE-MoE versus Transformer gap at eps = 0.25 | Not supported |

Hypothesis labels inside the code (for example in `scripts/06_robustness.py` and `src/trace_iomt/reporting.py`) follow the numbering of the original pipeline and are not the H1 to H5 of the paper.

## Repository structure

```
├── figures
│   ├── Fig1_dataflow.pdf / .tif, Fig2_workflow.pdf / .tif, Fig3_robustness.pdf / .tif, Fig4_cost_robustness.pdf / .tif
│   └── gen_fig1_dataflow.py, gen_fig2_workflow.py, gen_fig3_robustness.py, gen_fig4_cost_robustness.py
├── results
│   ├── runs/                         (per-run metrics.json and transfer_matrix.json: robustness/, robustness_variant/, clean_trained/, ablation_dense_expert/)
│   ├── component_ablation_five_seed/ (Table 13 summary, with the run used for each variant and seed)
│   ├── ablation_history/             (per-epoch training histories of the ablation runs)
│   ├── h5_five_seed/                 (H5 on five seeds, Table 9)
│   ├── h1_full_test/                 (clean cost of fine-tuning on the full test split, Table 4)
│   ├── label_levels/                 (binary and six-category levels, Holm comparisons, Tables 6, 17 and 18)
│   ├── e1_pgd_restarts/              (five restarts of 5-step PGD, five seeds, Table 14)
│   ├── pgd_restarts20/               (five restarts of 20-step PGD, Table 15)
│   ├── router_attack/                (router-aware attacks on clean-trained TRACE-MoE)
│   ├── e4_routing_stability/, e6_transfer_multi_eps/   (Tables 10 and 12)
│   ├── saved_diagnostics_B/, saved_analyses_S/, saved_artifact_analyses/   (analyses of saved results)
│   ├── bootstrap_cis.json / .md          (paired bootstrap intervals, Table 6)
├── scripts                           (training, attack, aggregation and analysis scripts; see TRACEABILITY.md)
├── src/trace_iomt                    (data loading, windowing, models, training, PGD attack, metrics)
├── CITATION.cff, LICENSE, NOTICE, SHASUMS, TRACEABILITY.md, data_access.md, requirements.txt
```

## Training and attack settings

| Parameter | Value |
|---|---|
| Seeds | 42, 43, 44, 45, 46 |
| Window length T | 16 consecutive flows |
| Training windows per class | Up to 60,000 |
| PGD (evaluation) | 20 steps, step size 0.1 eps, l-infinity, 18 mutable features, single random start |
| Adversarial fine-tuning | 3 epochs; eps uniform in [0, 0.25] per batch; 5-step PGD with step size 0.2 eps; class-balanced, up to 15,000 windows per class per epoch |
| TRACE-MoE | d = 128, E = 4 experts, top-1 routing, expert hidden dimension 256 (Table 2 of the paper) |
| Component ablation | Eight configurations, all on seeds 42 to 46 |

For each cell of the component ablation, the run that is used is listed in `results/component_ablation_five_seed/component_ablation_summary.json`. Where a variant has more than one valid run for a seed, the newest valid 20-step run is used, a rule fixed before the runs; only the runs used are bundled.

## Steps to run

1. Install dependencies: `pip install -r requirements.txt`
2. Download CICIoMT2024: see `data_access.md`.
3. Train clean models: `python scripts/04_train_deep.py --regime official`
4. Attack and adversarially fine-tune: `python scripts/06_robustness.py --set robustness.pgd_steps=20`
5. Component ablation, one variant and seed at a time (resumable): `python scripts/ablation_driver.py --seeds 46 --variants no_hierarchy`
6. Aggregations: `python scripts/h5_five_seed.py <date>`, `python scripts/component_ablation_five_seed.py <date>`, `python scripts/label_levels.py`, `python scripts/holm_comparisons.py`, `python scripts/h1_full_test.py`

Scripts 04 to 06 need a YAML configuration file with local paths, which is not included. Always pass `--set robustness.pgd_steps=20` for the attack stage, because the study configuration sets 5 steps for a separate analysis. The aggregation scripts read the working layout of the study (`results_v3_paper2/` with per-run folders), which is not bundled; their outputs are bundled under `results/`.

The restart, router and full-test checks use the clean-trained models only (the adversarially fine-tuned models were not stored) and are exploratory.

## Verifying checksums

```bash
sha256sum -c SHASUMS
```

`SHASUMS` lists every file except itself.

## What is NOT included

- Raw PCAP captures and processed flow feature files
- Model checkpoints and per-window prediction files
- Configuration files (contain local paths)
- Manuscript source and compiled PDF
- Preprocessing scripts (contain local paths to raw data)

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
