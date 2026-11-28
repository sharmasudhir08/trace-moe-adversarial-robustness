# Saved-result diagnostics B (exploratory, post hoc)

Script scripts/saved_diagnostics.py. CPU only, saved files only, nothing trained, nothing overwritten.

Run folders used (newest __vN per stem):
- trace_moe seed 42: trace_moe_official_T16_seed42__v2
- trace_moe seed 43: trace_moe_official_T16_seed43
- trace_moe seed 44: trace_moe_official_T16_seed44
- trace_moe seed 45: trace_moe_official_T16_seed45
- trace_moe seed 46: trace_moe_official_T16_seed46
- transformer seed 42: transformer_official_T16_seed42
- transformer seed 43: transformer_official_T16_seed43
- transformer seed 44: transformer_official_T16_seed44
- transformer seed 45: transformer_official_T16_seed45
- transformer seed 46: transformer_official_T16_seed46
- bilstm_dnn seed 42: bilstm_dnn_official_T16_seed42__v2
- bilstm_dnn seed 43: bilstm_dnn_official_T16_seed43
- bilstm_dnn seed 44: bilstm_dnn_official_T16_seed44
- bilstm_dnn seed 45: bilstm_dnn_official_T16_seed45
- bilstm_dnn seed 46: bilstm_dnn_official_T16_seed46
- tfsage_lite seed 42: tfsage_lite_official_T16_seed42
- tfsage_lite seed 43: tfsage_lite_official_T16_seed43
- tfsage_lite seed 44: tfsage_lite_official_T16_seed44
- tfsage_lite seed 45: tfsage_lite_official_T16_seed45
- tfsage_lite seed 46: tfsage_lite_official_T16_seed46

Files: B1 per-class F1 (mean and sd over 5 seeds, 4,905-window balanced attack set); B2 macro-F1 vs accuracy (accuracy equals micro-F1 for single-label data) vs weighted-F1; B3 routing change under 5-step PGD for clean-trained TRACE-MoE (e4 file); B4 five weakest classes at eps 0.5.

Not computable from saved files (stated, not estimated): routing change and expert-output similarity for the ADVERSARIALLY FINE-TUNED models (models and per-window outputs were not saved), expert-output similarity for any model, routing statistics for the dense-expert variant, and anything on the full test set (the balanced subset is 4,905 windows, so macro-F1 and accuracy here are not full-test micro/macro values).
