# Review follow-up (M2/M4/M5) — DEV only



bal_acc / auroc / spec / sens: recording-level mean ± SD over held-out recordings. fpr / f1 / pooled_auroc: pooled over windows. trial_auroc: per schedule segment (mean p over its windows). Threshold 0.5, except bal_acc_thr / fpr_thr which use a threshold chosen by inner LORO on the TRAINING recordings only (Youden). DEV recordings only; locked test untouched.

| id | view | model | auroc | trial_auroc | pooled_auroc | bal_acc | spec | sens | fpr | f1 | bal_acc_thr | fpr_thr | n_win | time_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R_csp_8-20_nobase | within_CD | csp_slda | 0.830 ± 0.064 | 0.909 | 0.807 | 0.704 ± 0.025 | 0.773 | 0.636 | 0.212 | 0.620 | 0.758 ± 0.080 | 0.335 | 3061 | 1.2 |
| R_csp_8-20_nobase | within_D | csp_slda | 0.844 ± 0.089 | 0.930 | 0.837 | 0.765 ± 0.085 | 0.796 | 0.734 | 0.205 | 0.707 | 0.781 ± 0.104 | 0.317 | 2468 | 0.4 |
| R_csp_8-20_nobase | pooled | csp_slda | 0.787 ± 0.132 | 0.810 | 0.803 | 0.679 ± 0.101 | 0.801 | 0.557 | 0.192 | 0.623 | 0.698 ± 0.113 | 0.319 | 5068 | 21.4 |
| R_csp_8-20_nobase | S1_to_S2 | csp_slda | 0.669 ± 0.021 | 0.829 | 0.672 | 0.614 ± 0.023 | 0.694 | 0.535 | 0.306 | 0.523 | 0.621 ± 0.022 | 0.570 | 2468 | 0.8 |
| R_csp_8-20_nobase | object_to_noobject | csp_slda | 0.695 ± 0.104 | 0.823 | 0.686 | 0.618 ± 0.057 | 0.770 | 0.466 | 0.237 | 0.492 | 0.646 ± 0.064 | 0.445 | 3061 | 0.6 |
| R_csp_erd_8-20_nobase | within_A | csp_erd_slda | 0.684 ± 0.116 | 0.709 | 0.671 | 0.563 ± 0.055 | 0.891 | 0.236 | 0.108 | 0.316 | 0.654 ± 0.078 | 0.323 | 1016 | 1.5 |
| R_csp_erd_8-20_nobase | within_CD | csp_erd_slda | 0.787 ± 0.128 | 0.880 | 0.785 | 0.704 ± 0.072 | 0.767 | 0.640 | 0.219 | 0.630 | 0.743 ± 0.109 | 0.326 | 3061 | 0.7 |
| R_csp_erd_8-20_nobase | within_D | csp_erd_slda | 0.838 ± 0.092 | 0.914 | 0.824 | 0.772 ± 0.096 | 0.796 | 0.747 | 0.206 | 0.713 | 0.767 ± 0.097 | 0.296 | 2468 | 0.4 |
| R_csp_erd_8-20_nobase | pooled | csp_erd_slda | 0.727 ± 0.130 | 0.758 | 0.762 | 0.635 ± 0.099 | 0.839 | 0.431 | 0.179 | 0.579 | 0.678 ± 0.103 | 0.296 | 5068 | 19.2 |
| R_csp_erd_8-20_nobase | S1_to_S2 | csp_erd_slda | 0.832 ± 0.088 | 0.934 | 0.832 | 0.618 ± 0.076 | 0.959 | 0.277 | 0.040 | 0.400 | 0.737 ± 0.083 | 0.144 | 2468 | 0.7 |
| R_csp_erd_8-20_nobase | object_to_noobject | csp_erd_slda | 0.800 ± 0.093 | 0.905 | 0.801 | 0.621 ± 0.080 | 0.903 | 0.339 | 0.090 | 0.447 | 0.745 ± 0.089 | 0.250 | 3061 | 0.6 |
