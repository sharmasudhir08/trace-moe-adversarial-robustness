# Analyses S1 to S8 (exploratory, post hoc, CPU only, saved artifacts only)

Script scripts/saved_analyses.py 20261125. Nothing trained, attacked or overwritten. Executed: ['S1', 'S2', 'S6', 'S7'].

Notes: S1, S2, S6, S7 use FULL-TEST CLEAN predictions of the clean-trained models (results_v2/main) and say nothing about attacked data. S2 reproduces the balanced evaluation sample with class_balanced_sample(labels, 5000//19, seed) and checks that the macro-F1 on it equals the saved eps = 0 value; see abs_diff_alignment_check. S3 and S4 pin the OLDEST full-depth dense-expert run per seed (seed 42 original), and list any repeat separately in S3. S5 and S8 have n = 5 seeds (bootstrap percentile intervals, Spearman p exact only for n = 5, descriptive). Per-window attacked predictions and fine-tuned models were not saved, so nothing about them is computed.

```
done predictions trace_moe seed 42
done predictions trace_moe seed 43
done predictions trace_moe seed 44
done predictions trace_moe seed 45
done predictions trace_moe seed 46
done predictions transformer seed 42
done predictions transformer seed 43
done predictions transformer seed 44
done predictions transformer seed 45
done predictions transformer seed 46
done predictions bilstm_dnn seed 42
done predictions bilstm_dnn seed 43
done predictions bilstm_dnn seed 44
done predictions bilstm_dnn seed 45
done predictions bilstm_dnn seed 46
done predictions tfsage_lite seed 42
done predictions tfsage_lite seed 43
done predictions tfsage_lite seed 44
done predictions tfsage_lite seed 45
done predictions tfsage_lite seed 46
S1
         model  macro_mean  macro_sd  micro_mean  micro_sd  weighted_mean  balanced_mean  max_abs_diff_vs_saved_macro  max_abs_diff_vs_saved_acc
0   bilstm_dnn      0.7232    0.0034      0.9782    0.0003         0.9799         0.7437                          0.0                        0.0
1  tfsage_lite      0.7925    0.0047      0.9870    0.0009         0.9867         0.8220                          0.0                        0.0
2    trace_moe      0.8153    0.0069      0.9898    0.0005         0.9887         0.8255                          0.0                        0.0
3  transformer      0.7892    0.0132      0.9877    0.0014         0.9872         0.8183                          0.0                        0.0
S2 alignment check: n=20, max abs diff 8.72e-04
             subset_macro_f1_from_saved_predictions  full_test_macro_f1  subset_minus_full
model                                                                                     
bilstm_dnn                                   0.7328              0.7232             0.0096
tfsage_lite                                  0.8036              0.7925             0.0111
trace_moe                                    0.8069              0.8153            -0.0084
transformer                                  0.8018              0.7892             0.0126
S6
             ece_15bin  saved_ece   brier     nll
model                                            
bilstm_dnn      0.0176     0.0176  0.0373  0.2285
tfsage_lite     0.0118     0.0118  0.0245  0.2443
trace_moe       0.0090     0.0090  0.0191  0.1735
transformer     0.0071     0.0071  0.0222  0.0863
S7 load
   seed  share_e0  share_e1  share_e2  share_e3  max_share  norm_entropy
0    42    0.0227    0.4452    0.2980    0.2341     0.4452        0.8273
1    43    0.2865    0.1303    0.3364    0.2468     0.3364        0.9634
2    44    0.1171    0.1789    0.6070    0.0969     0.6070        0.7850
3    45    0.1655    0.5083    0.1456    0.1806     0.5083        0.8882
4    46    0.1769    0.3957    0.2733    0.1541     0.3957        0.9493
```
