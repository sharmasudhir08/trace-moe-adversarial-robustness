# Analyses S1 to S8 (exploratory, post hoc, CPU only, saved artifacts only)

Script scripts/saved_analyses.py 20261125d. Nothing trained, attacked or overwritten. Executed: ['S3', 'S4'].

Notes: S1, S2, S6, S7 use FULL-TEST CLEAN predictions of the clean-trained models (results_v2/main) and say nothing about attacked data. S2 reproduces the balanced evaluation sample with class_balanced_sample(labels, 5000//19, seed) and checks that the macro-F1 on it equals the saved eps = 0 value; see abs_diff_alignment_check. S3 and S4 use the dense-expert run with pgd_steps = 20 (newest such run per seed); S3 also lists the superseded 5-step runs. S5 and S8 have n = 5 seeds (bootstrap percentile intervals, Spearman p exact only for n = 5, descriptive). Per-window attacked predictions and fine-tuned models were not saved, so nothing about them is computed.

```
S3
         variant  seed                                             run  epochs_run  best_epoch  clean_f1_0.5  advft_f1_0.25  advft_f1_0.5  advft_auc
0   dense_expert    42      trace_moe_official_T16_dense_expert_seed42          28          18        0.7471         0.7855        0.7019     0.7687
1   dense_expert    42  trace_moe_official_T16_dense_expert_seed42__v2          28          18        0.4574         0.7082        0.4905     0.6840
2           full    42               trace_moe_official_T16_seed42__v2          38          28        0.3967         0.7034        0.4944     0.6853
3   dense_expert    43  trace_moe_official_T16_dense_expert_seed43__v2          27          17        0.4526         0.7580        0.5507     0.7200
4           full    43                   trace_moe_official_T16_seed43          29          19        0.3347         0.7164        0.4619     0.6783
5   dense_expert    44      trace_moe_official_T16_dense_expert_seed44          31          21        0.4553         0.7579        0.5253     0.7113
6           full    44                   trace_moe_official_T16_seed44          23          13        0.4486         0.7490        0.4313     0.6857
7   dense_expert    45      trace_moe_official_T16_dense_expert_seed45          21          11        0.6115         0.8004        0.6979     0.7777
8   dense_expert    45  trace_moe_official_T16_dense_expert_seed45__v2          21          11        0.3735         0.7157        0.4529     0.6814
9           full    45                   trace_moe_official_T16_seed45          25          15        0.3820         0.7400        0.5329     0.7099
10  dense_expert    46      trace_moe_official_T16_dense_expert_seed46          29          19        0.6755         0.7920        0.7542     0.7859
11  dense_expert    46  trace_moe_official_T16_dense_expert_seed46__v2          29          19        0.3972         0.7356        0.5856     0.7198
12          full    46                   trace_moe_official_T16_seed46          22          12        0.3680         0.7582        0.5190     0.7123
S4 top classes eps 0.25
     eps                      cls  n_seeds  mean_dense_minus_full  boot95_lo  boot95_hi  seeds_dense_better
15  0.25          TCP_IP-DoS-ICMP        5                 0.1272    -0.0736     0.4047                   3
16  0.25           TCP_IP-DoS-SYN        5                 0.0581    -0.3332     0.4640                   4
12  0.25          TCP_IP-DDoS-SYN        5                 0.0481    -0.0928     0.1935                   4
11  0.25         TCP_IP-DDoS-ICMP        5                 0.0434    -0.0678     0.1626                   3
2   0.25  MQTT-DDoS-Connect_Flood        5                 0.0129    -0.0255     0.0727                   1
4   0.25   MQTT-DoS-Connect_Flood        5                 0.0077    -0.0217     0.0530                   1
S4 bottom classes eps 0.25
     eps              cls  n_seeds  mean_dense_minus_full  boot95_lo  boot95_hi  seeds_dense_better
7   0.25    Recon-OS_Scan        5                -0.0028    -0.0340     0.0234                   3
1   0.25           Benign        5                -0.0310    -0.0488    -0.0158                   0
14  0.25  TCP_IP-DDoS-UDP        5                -0.0739    -0.1986     0.0568                   2
18  0.25   TCP_IP-DoS-UDP        5                -0.1716    -0.3978     0.0546                   2
```
