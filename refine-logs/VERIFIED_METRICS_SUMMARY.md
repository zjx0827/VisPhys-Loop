# Verified Metrics Summary (Extracted Verbatim from `results/*.json`)

## 0. Stage 2A Counterfactual Probe (`stage2a_probe.json`)
- Wall sec: `297.22`, Counts: `{'train': 400, 'val': 100, 'test_s2': 150}`, Gates: `{'G0_observation_replay': True, 'G0_privileged_invariance': True, 'G0_metadata_veto': True, 'G1_identifiable': True, 'G2_f1_gain_over_best_baseline_pp': 5.05, 'G2_pair_acc_gain_over_best_baseline_pp': 8.45, 'G2_passed': True}`

## 1. Track A (E1): Post-Action Interaction Verification (`stage2b_e1_vpost.json` & `stage2d_s7_external.json`)
- Split counts: `{'S0_train': {'total': 1200, 'identifiable': 1200, 'unidentifiable': 0}, 'S0_val': {'total': 260, 'identifiable': 240, 'unidentifiable': 20}, 'S0_test': {'total': 260, 'identifiable': 240, 'unidentifiable': 20}, 'S1_inst': {'total': 260, 'identifiable': 240, 'unidentifiable': 20}, 'S2_geom': {'total': 325, 'identifiable': 300, 'unidentifiable': 25}, 'S3_comp': {'total': 195, 'identifiable': 180, 'unidentifiable': 15}, 'S5_sensor': {'total': 260, 'identifiable': 240, 'unidentifiable': 20}, 'S6_dyn': {'total': 260, 'identifiable': 240, 'unidentifiable': 20}}`
- Gates: `{'G0_observation_replay': True, 'G0_privileged_invariance': True, 'G0_metadata_veto_all_splits': False, 'G0_metadata_veto_per_split': {'S0_test': False, 'S1_inst': True, 'S2_geom': False, 'S3_comp': False, 'S5_sensor': True, 'S6_dyn': True}, 'G1_identifiable_s2_f1': 0.992, 'G1_passed': True, 'G2_f1_gain_over_best_baseline_pp': 5.34, 'G2_pair_gain_over_best_baseline_pp': 12.0, 'G2_passed': True}`
- Paired Stats S2_geom: `{'vs_B5_MLP_3DFeat': {'acc_bootstrap_95ci': {'mean_diff': 0.06, 'ci_low': 0.0333, 'ci_high': 0.09}, 'mcnemar_p': 4e-05}, 'vs_B5_HistGBDT_3DFeat': {'acc_bootstrap_95ci': {'mean_diff': 0.07, 'ci_low': 0.04, 'ci_high': 0.1}, 'mcnemar_p': 6e-06}, 'vs_B7_RGBD2FrameCNN': {'acc_bootstrap_95ci': {'mean_diff': 0.0933, 'ci_low': 0.06, 'ci_high': 0.1267}, 'mcnemar_p': 0.0}, 'vs_B8_GenericPointNet': {'acc_bootstrap_95ci': {'mean_diff': 0.0633, 'ci_low': 0.0367, 'ci_high': 0.0933}, 'mcnemar_p': 2.1e-05}, 'vs_B4_DiMuReStyle': {'acc_bootstrap_95ci': {'mean_diff': 0.1067, 'ci_low': 0.07, 'ci_high': 0.1433}, 'mcnemar_p': 0.0}}`
- Paired Stats S5_sensor: `{'vs_B5_MLP_3DFeat': {'acc_bootstrap_95ci': {'mean_diff': 0.0417, 'ci_low': -0.025, 'ci_high': 0.1083}, 'mcnemar_p': 0.281979}, 'vs_B5_HistGBDT_3DFeat': {'acc_bootstrap_95ci': {'mean_diff': 0.0958, 'ci_low': 0.025, 'ci_high': 0.1625}, 'mcnemar_p': 0.011673}, 'vs_B7_RGBD2FrameCNN': {'acc_bootstrap_95ci': {'mean_diff': -0.0583, 'ci_low': -0.1167, 'ci_high': 0.0042}, 'mcnemar_p': 0.059463}, 'vs_B8_GenericPointNet': {'acc_bootstrap_95ci': {'mean_diff': 0.2917, 'ci_low': 0.2167, 'ci_high': 0.3667}, 'mcnemar_p': 0.0}, 'vs_B4_DiMuReStyle': {'acc_bootstrap_95ci': {'mean_diff': 0.1417, 'ci_low': 0.075, 'ci_high': 0.2083}, 'mcnemar_p': 4.5e-05}}`

### E1 Macro-F1 / Matched-Pair Acc / ECE across Splits (Identifiable)
| Method | S0_test | S1_inst | S2_geom | S3_comp | S5_sensor | S6_dyn | S7_ext (E1) |
|---|---|---|---|---|---|---|---|
| `B0_Majority` | 0.0800 / 0.0000 / 0.7500 | 0.0800 / 0.0000 / 0.7500 | 0.0791 / 0.0000 / 0.7533 | 0.0800 / 0.0000 / 0.7500 | 0.0800 / 0.0000 / 0.7500 | 0.0779 / 0.0083 / 0.7583 | — |
| `B1_ControllerOnly` | 0.2667 / 0.0000 / 0.5000 | 0.2667 / 0.0000 / 0.5000 | 0.2619 / 0.0000 / 0.5100 | 0.2667 / 0.0000 / 0.5000 | 0.2667 / 0.0000 / 0.5000 | 0.2506 / 0.0083 / 0.5333 | 0.2667 / 0.0000 / 0.5000 |
| `B2_TargetDispThresh` | 0.3734 / 0.1167 / 0.4417 | 0.3564 / 0.0917 / 0.4542 | 0.3124 / 0.0400 / 0.4900 | 0.3701 / 0.1111 / 0.4444 | 0.3225 / 0.0500 / 0.4792 | 0.3618 / 0.1167 / 0.4667 | — |
| `B3_CoMotionResidual` | 0.9133 / 0.8250 / 0.0685 | 0.9165 / 0.8333 / 0.0620 | 0.8801 / 0.7267 / 0.0988 | 0.9068 / 0.7889 / 0.0890 | 0.5904 / 0.3583 / 0.2954 | 0.8102 / 0.6500 / 0.1550 | 0.8898 / 0.8000 / 0.0710 |
| `B4_DiMuReStyle` | 0.9520 / 0.8833 / 0.0583 | 0.9596 / 0.9000 / 0.0500 | 0.9097 / 0.8267 / 0.1133 | 0.9005 / 0.8111 / 0.1222 | 0.7137 / 0.5417 / 0.2958 | 0.9109 / 0.8417 / 0.1083 | 0.9396 / 0.8833 / 0.0750 |
| `B5_HistGBDT_3DFeat` | 0.9933 / 0.9833 / 0.0077 | 0.9958 / 0.9917 / 0.0040 | 0.9293 / 0.8533 / 0.0647 | 0.9766 / 0.9444 / 0.0241 | 0.7469 / 0.5167 / 0.2207 | 0.9241 / 0.8667 / 0.0749 | 0.9355 / 0.8500 / 0.0616 |
| `B5_MLP_3DFeat` | 0.9967 / 0.9917 / 0.0034 | 1.0000 / 1.0000 / 0.0019 | 0.9386 / 0.8667 / 0.0445 | 0.9822 / 0.9556 / 0.0208 | 0.8268 / 0.6083 / 0.1729 | 0.9421 / 0.9000 / 0.0476 | 0.9933 / 0.9833 / 0.0074 |
| `B6_RGB2FrameCNN` | 0.9154 / 0.8833 / 0.0191 | 0.9000 / 0.8917 / 0.0112 | 0.8564 / 0.8467 / 0.0181 | 0.8466 / 0.8556 / 0.0197 | 0.8537 / 0.8500 / 0.0147 | 0.8413 / 0.8167 / 0.0328 | — |
| `B7_RGBD2FrameCNN` | 0.9041 / 0.8750 / 0.0107 | 0.8791 / 0.8417 / 0.0106 | 0.8757 / 0.8267 / 0.0283 | 0.8768 / 0.8333 / 0.0197 | 0.8746 / 0.8333 / 0.0148 | 0.8593 / 0.8083 / 0.0243 | — |
| `B8_GenericPointNet` | 0.9958 / 0.9917 / 0.0018 | 0.9891 / 0.9833 / 0.0058 | 0.9249 / 0.8600 / 0.0394 | 0.9515 / 0.9222 / 0.0317 | 0.5080 / 0.2917 / 0.3122 | 0.9335 / 0.8833 / 0.0457 | — |
| `MetadataOnly_Control` | 0.5523 / 0.3167 / 0.2702 | 0.4682 / 0.2083 / 0.3449 | 0.5343 / 0.2867 / 0.2926 | 0.5498 / 0.2889 / 0.2571 | 0.5387 / 0.2500 / 0.2862 | 0.5120 / 0.2250 / 0.3325 | 0.5790 / 0.3167 / 0.2596 |
| `B10_VisPhysNet_Ours_3SeedMean` | 1.0000 ± 0.0000 / 1.0000 / 0.0003 | 0.9986 ± 0.0020 / 0.9972 / 0.0014 | 0.9920 ± 0.0001 / 0.9867 / 0.0064 | 1.0000 ± 0.0000 / 1.0000 / 0.0001 | 0.8505 ± 0.0089 / 0.7083 / 0.1317 | 0.9653 ± 0.0056 / 0.9334 / 0.0379 | 0.9978 ± 0.0032 / 0.9944 / 0.0041 |
| `B11_Oracle` | 1.0000 / 1.0000 / 0.0000 | 1.0000 / 1.0000 / 0.0000 | 1.0000 / 1.0000 / 0.0000 | 1.0000 / 1.0000 / 0.0000 | 1.0000 / 1.0000 / 0.0000 | 1.0000 / 1.0000 / 0.0000 | 1.0000 / 1.0000 / 0.0000 |

### E1 S2_geom Full Metrics
| Method | Macro-F1 | Acc | PairAcc | BenignVsJam | FalseInt | MissedJam | ECE | Brier | AURC |
|---|---|---|---|---|---|---|---|---|---|
| `B0_Majority` | 0.0791 | 0.2467 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.7533 | 1.5067 | 0.7653 |
| `B1_ControllerOnly` | 0.2619 | 0.4900 | 0.0000 | 0.5000 | 0.9737 | 0.0000 | 0.5100 | 1.0200 | 0.5121 |
| `B2_TargetDispThresh` | 0.3124 | 0.5100 | 0.0400 | 0.5000 | 0.9868 | 0.0000 | 0.4900 | 0.9800 | 0.4838 |
| `B3_CoMotionResidual` | 0.8801 | 0.8567 | 0.7267 | 0.7548 | 0.2105 | 0.2667 | 0.0988 | 0.2362 | 0.0405 |
| `B4_DiMuReStyle` | 0.9097 | 0.8867 | 0.8267 | 0.7888 | 0.3158 | 0.1067 | 0.1133 | 0.2267 | 0.1938 |
| `B5_HistGBDT_3DFeat` | 0.9293 | 0.9233 | 0.8533 | 0.8935 | 0.0263 | 0.1733 | 0.0647 | 0.1329 | 0.0090 |
| `B5_MLP_3DFeat` | 0.9386 | 0.9333 | 0.8667 | 0.9001 | 0.0132 | 0.1867 | 0.0445 | 0.1028 | 0.0098 |
| `B6_RGB2FrameCNN` | 0.8564 | 0.9033 | 0.8467 | 0.9535 | 0.0000 | 0.0267 | 0.0181 | 0.1200 | 0.0121 |
| `B7_RGBD2FrameCNN` | 0.8757 | 0.9000 | 0.8267 | 0.9468 | 0.0000 | 0.0400 | 0.0283 | 0.1260 | 0.0126 |
| `B8_GenericPointNet` | 0.9249 | 0.9300 | 0.8600 | 0.9668 | 0.0132 | 0.0533 | 0.0394 | 0.1081 | 0.0077 |
| `MetadataOnly_Control` | 0.5343 | 0.5433 | 0.2867 | 0.5226 | 0.3947 | 0.5467 | 0.2926 | 0.7090 | 0.4494 |
| `B10_VisPhysNet_Ours_3SeedMean` | 0.9920 ± 0.0001 | 0.9933 | 0.9867 | 0.9889 | 0.0000 | 0.0133 | 0.0064 | 0.0130 | 0.0017 |
| `B11_Oracle` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 2. Track B (E2): Pre-Execution Chain Feasibility (`stage2b_e2_vpre.json` & `stage2d_s7_external.json`)
- Gates: `{'G3_visphys_s2_top1_exec': 0.3796, 'G3_stap_s2_top1_exec': 0.2963, 'G3_swept_s2_top1_exec': 0.287, 'G3_gain_over_STAP_pp': 8.33, 'G3_gain_over_SweptVolume_pp': 9.26, 'G3_passed': True}`
- Paired Stats S2_geom: `{'vs_STAP_ChainProduct': {'top1_exec_bootstrap_95ci': {'mean_diff': 0.1296, 'ci_low': 0.037, 'ci_high': 0.2315}, 'mcnemar_p': 0.024307}, 'vs_Observed_SweptVolume': {'top1_exec_bootstrap_95ci': {'mean_diff': 0.1389, 'ci_low': 0.0463, 'ci_high': 0.2315}, 'mcnemar_p': 0.005925}, 'vs_PerSkill_PointNet_LiangStyle': {'top1_exec_bootstrap_95ci': {'mean_diff': 0.0926, 'ci_low': 0.037, 'ci_high': 0.1574}, 'mcnemar_p': 0.006348}, 'vs_NonRelational_ChainMLP': {'top1_exec_bootstrap_95ci': {'mean_diff': 0.0833, 'ci_low': 0.0093, 'ci_high': 0.1574}, 'mcnemar_p': 0.049042}}`
- Subfamily Top-1 Exec S2_geom: `{'all_fail_control': {'Observed_SweptVolume': 0.0, 'STAP_ChainProduct': 0.0, 'PerSkill_PointNet_LiangStyle': 0.0, 'NonRelational_ChainMLP': 0.0, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.0, 'Oracle_BestChain': 0.0}, 'all_succeed_control': {'Observed_SweptVolume': 0.6667, 'STAP_ChainProduct': 0.6667, 'PerSkill_PointNet_LiangStyle': 0.3333, 'NonRelational_ChainMLP': 0.5, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.5278, 'Oracle_BestChain': 1.0}, 'finger_clearance_tight': {'Observed_SweptVolume': 0.25, 'STAP_ChainProduct': 0.3333, 'PerSkill_PointNet_LiangStyle': 0.0833, 'NonRelational_ChainMLP': 0.0833, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.0555, 'Oracle_BestChain': 0.6667}, 'identical_bbox_concavity': {'Observed_SweptVolume': 0.0833, 'STAP_ChainProduct': 0.0833, 'PerSkill_PointNet_LiangStyle': 0.25, 'NonRelational_ChainMLP': 0.3333, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.3056, 'Oracle_BestChain': 0.6667}, 'lip_overhang_entry': {'Observed_SweptVolume': 0.5, 'STAP_ChainProduct': 0.6667, 'PerSkill_PointNet_LiangStyle': 0.75, 'NonRelational_ChainMLP': 0.6667, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.75, 'Oracle_BestChain': 0.75}, 'orientation_narrow_passage': {'Observed_SweptVolume': 0.1667, 'STAP_ChainProduct': 0.0, 'PerSkill_PointNet_LiangStyle': 0.0833, 'NonRelational_ChainMLP': 0.25, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.3611, 'Oracle_BestChain': 0.5833}, 'rear_cavity_obstruction': {'Observed_SweptVolume': 0.1667, 'STAP_ChainProduct': 0.1667, 'PerSkill_PointNet_LiangStyle': 0.25, 'NonRelational_ChainMLP': 0.1667, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.1667, 'Oracle_BestChain': 0.8333}, 'tall_closure_interference': {'Observed_SweptVolume': 0.0833, 'STAP_ChainProduct': 0.0, 'PerSkill_PointNet_LiangStyle': 0.5, 'NonRelational_ChainMLP': 0.5, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.4722, 'Oracle_BestChain': 0.75}, 'wrist_housing_overhang': {'Observed_SweptVolume': 0.6667, 'STAP_ChainProduct': 0.75, 'PerSkill_PointNet_LiangStyle': 0.75, 'NonRelational_ChainMLP': 0.5833, 'VisPhysNet_Vpre_Ours_3SeedMean': 0.7778, 'Oracle_BestChain': 0.8333}}`

### E2 Top-1 Executed Success / Candidate AUROC / Pairwise Ranking Acc
| Method | S0_test | S2_geom | S5_sensor | S6_dyn | S7_ext | S2 identical_bbox |
|---|---|---|---|---|---|---|
| `HeightOnly` | 0.3750 / 0.6310 / 0.5674 | 0.2870 / 0.5944 / 0.5174 | 0.3194 / 0.6364 / 0.6555 | 0.3472 / 0.5564 / 0.5260 | — | 0.0833 / 0.6250 |
| `OBB_Clearance` | 0.3750 / 0.6310 / 0.5674 | 0.2870 / 0.5944 / 0.5174 | 0.3194 / 0.6364 / 0.6555 | 0.3472 / 0.5564 / 0.5260 | — | 0.0833 / 0.6250 |
| `Observed_SweptVolume` | 0.3750 / 0.6310 / 0.5674 | 0.2870 / 0.5944 / 0.5174 | 0.3194 / 0.6372 / 0.6555 | 0.3472 / 0.5558 / 0.5130 | 0.2222 / 0.5586 / 0.4628 | 0.0833 / 0.6250 |
| `PerSkill_PointNet_LiangStyle` | 0.5417 / 0.8491 / 0.8440 | 0.3333 / 0.7767 / 0.6522 | 0.3333 / 0.6897 / 0.7227 | 0.4028 / 0.8066 / 0.7273 | — | 0.2500 / 0.4861 |
| `STAP_ChainProduct` | 0.3333 / 0.8188 / 0.6028 | 0.2963 / 0.7672 / 0.6261 | 0.1944 / 0.7012 / 0.5294 | 0.3472 / 0.8337 / 0.6429 | 0.3889 / 0.7807 / 0.7190 | 0.0833 / 0.5949 |
| `NonRelational_ChainMLP` | 0.5278 / 0.8884 / 0.8652 | 0.3426 / 0.8041 / 0.7217 | 0.2500 / 0.7350 / 0.7311 | 0.3750 / 0.8324 / 0.7532 | 0.2778 / 0.8072 / 0.6612 | 0.3333 / 0.5833 |
| `VisPhysNet_Vpre_Ours_3SeedMean` | 0.5324 ± 0.0066 / 0.8724 / 0.8700 | 0.3796 ± 0.0346 / 0.7979 / 0.7188 | 0.1759 ± 0.0262 / 0.6677 / 0.7283 | 0.4074 ± 0.0066 / 0.8534 / 0.7619 | 0.3241 ± 0.0173 / 0.7901 / 0.6805 | 0.3056 ± 0.0786 / 0.5810 |
| `VisPhysNet_Vpre_Ours_MedianSeed` | 0.5417 / 0.8765 / 0.8936 | 0.4259 / 0.7990 / 0.7174 | 0.1944 / 0.6954 / 0.7311 | 0.4028 / 0.8643 / 0.7468 | — | 0.4167 / 0.5949 |
| `Oracle_BestChain` | 0.6667 / 1.0000 / 1.0000 | 0.6759 / 1.0000 / 1.0000 | 0.5556 / 1.0000 / 1.0000 | 0.6806 / 1.0000 / 1.0000 | 0.5694 / 1.0000 / 1.0000 | 0.6667 / 1.0000 |

## 3. Track A/C (E3): Active Re-Observation & Runtime Profile (`stage2c_e3_active.json`)
- Runtime Profile: `{'vpost_latency_ms_p50': 5.103, 'vpost_latency_ms_p95': 6.425, 'vpre_latency_ms_p50': 4.542, 'vpre_latency_ms_p95': 5.685, 'peak_vram_mb': 116.02}`
- E3-B Unidentifiable Detection: `{'S2_geom': {'n_total': 325, 'n_unidentifiable': 25, 'Entropy_Only': {'auroc': 0.9776, 'auroc_std': 0.0075, 'auprc': 0.7493, 'auprc_std': 0.0819}, 'VisPhys_Sufficiency_PreReobs': {'auroc': 0.8962, 'auroc_std': 0.0232, 'auprc': 0.486, 'auprc_std': 0.1284}, 'VisPhys_Sufficiency_PostActiveView': {'auroc': 0.9034, 'auroc_std': 0.0099, 'auprc': 0.2923, 'auprc_std': 0.0177}}, 'S5_sensor': {'n_total': 260, 'n_unidentifiable': 20, 'Entropy_Only': {'auroc': 0.6831, 'auroc_std': 0.0417, 'auprc': 0.1453, 'auprc_std': 0.0337}, 'VisPhys_Sufficiency_PreReobs': {'auroc': 0.8504, 'auroc_std': 0.0251, 'auprc': 0.3932, 'auprc_std': 0.0346}, 'VisPhys_Sufficiency_PostActiveView': {'auroc': 0.8249, 'auroc_std': 0.0199, 'auprc': 0.5015, 'auprc_std': 0.0049}}}`

### E3-A Policies at Operating Budget
| Split | Policy | Macro-F1 | PairAcc | ECE | AURC |
|---|---|---|---|---|---|
| **S2_geom** | budget=0.35 | — | — | — | — |
| S2_geom | `No_Reobs` | 0.9666 ± 0.0000 | 0.9167 | 0.0399 | 0.0228 |
| S2_geom | `SameView_WaitControl` | 0.9643 ± 0.0032 | 0.9111 | 0.0414 | 0.0233 |
| S2_geom | `Visibility_Threshold` | 1.0000 ± 0.0000 | 1.0000 | 0.0002 | 0.0000 |
| S2_geom | `Entropy_Trigger` | 0.9867 ± 0.0000 | 0.9667 | 0.0165 | 0.0148 |
| S2_geom | `VisPhys_ActiveView_Ours` | 0.9867 ± 0.0000 | 0.9667 | 0.0164 | 0.0139 |
| S2_geom | `Always_Reobs` | 0.9955 ± 0.0032 | 0.9889 | 0.0052 | 0.0011 |
| S2_geom | `Random_Reobs_BudgetMatched` | 0.9763 ± 0.0072 | 0.9408 | 0.0276 | 0.0148 |
| **S5_sensor** | budget=0.35 | — | — | — | — |
| S5_sensor | `No_Reobs` | 0.8477 ± 0.0126 | 0.6806 | 0.1467 | 0.0969 |
| S5_sensor | `SameView_WaitControl` | 0.8365 ± 0.0088 | 0.6667 | 0.1599 | 0.0976 |
| S5_sensor | `Visibility_Threshold` | 0.8774 ± 0.0257 | 0.7500 | 0.1283 | 0.0494 |
| S5_sensor | `Entropy_Trigger` | 0.8435 ± 0.0137 | 0.6944 | 0.1487 | 0.0904 |
| S5_sensor | `VisPhys_ActiveView_Ours` | 0.8609 ± 0.0170 | 0.7292 | 0.1213 | 0.0840 |
| S5_sensor | `Always_Reobs` | 0.8525 ± 0.0284 | 0.7292 | 0.1244 | 0.0689 |
| S5_sensor | `Random_Reobs_BudgetMatched` | 0.8491 ± 0.0151 | 0.6920 | 0.1402 | 0.0915 |

## 4. Track C (E4): Closed-Loop K<=3 Factorial Ablation (`stage2c_e4_closedloop.json`)
- Scenes: `n_cal_scenes=54`, `n_scenes=180`, `k_max=3`, Calibrator: `{'auroc_mean': 0.9062, 'auroc_std': 0.0089, 'thr_cal_mean': 0.4152}`
- Gates: `{'G4_vs_stateless_pp': 7.22, 'G4_mcnemar_p': 0.006611, 'G4_passed': True, 'G5_all_splits_positive_vs_vpre': True, 'G6_gain_vs_VpreOnly_pp': 9.07, 'G6_gain_vs_VpostOnly_pp': 18.88, 'G6_gain_vs_RuleBased_pp': 9.62, 'G6_passed': True}`
- Paired Stats (Median Seed): `{'vs_Stateless_Replanning': {'e2e_bootstrap_95ci': {'mean_diff': 0.0778, 'ci_low': 0.0278, 'ci_high': 0.1333}, 'mcnemar_p': 0.006611}, 'vs_MaskOnly_NoCausalRev': {'e2e_bootstrap_95ci': {'mean_diff': 0.0056, 'ci_low': -0.0111, 'ci_high': 0.0278}, 'mcnemar_p': 1.0}, 'vs_Vpre_Only': {'e2e_bootstrap_95ci': {'mean_diff': 0.1, 'ci_low': 0.0556, 'ci_high': 0.15}, 'mcnemar_p': 0.000121}, 'vs_Vpost_Only': {'e2e_bootstrap_95ci': {'mean_diff': 0.1944, 'ci_low': 0.1167, 'ci_high': 0.2722}, 'mcnemar_p': 2e-06}, 'vs_RuleBased_Heuristic': {'e2e_bootstrap_95ci': {'mean_diff': 0.0889, 'ci_low': 0.0222, 'ci_high': 0.1556}, 'mcnemar_p': 0.013853}, 'vs_Greedy_OpenLoop': {'e2e_bootstrap_95ci': {'mean_diff': 0.2667, 'ci_low': 0.1833, 'ci_high': 0.35}, 'mcnemar_p': 0.0}}`
- Live 10-scene uncached check: `{'success_rate': 0.7, 'sec_per_episode': 2.03}`

| Policy | Overall E2E | Recovery Rate | Unnec Rec | Failed Acts | Steps/Succ | S2_geom | S5_sensor | S6_dyn |
|---|---|---|---|---|---|---|---|---|
| `Greedy_OpenLoop` | 0.1778 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.8222 ± 0.0000 | 3.000 ± 0.000 | 0.1528 | 0.1481 | 0.2407 |
| `RuleBased_Heuristic` | 0.3556 ± 0.0000 | 0.2895 ± 0.0000 | 0.1333 ± 0.0000 | 1.7278 ± 0.0000 | 5.438 ± 0.000 | 0.4167 | 0.2778 | 0.3519 |
| `Vpre_Only` | 0.3611 ± 0.0136 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.6389 ± 0.0136 | 3.000 ± 0.000 | 0.3796 | 0.3457 | 0.3519 |
| `Vpost_Only` | 0.2630 ± 0.0094 | 0.1644 ± 0.0057 | 0.0296 ± 0.0026 | 1.7611 ± 0.0276 | 4.771 ± 0.133 | 0.2268 | 0.2593 | 0.3148 |
| `Vpre_Plus_Vpost_NoRevision` | 0.3611 ± 0.0136 | 0.0000 ± 0.0000 | 0.0241 ± 0.0114 | 1.6018 ± 0.0233 | 3.403 ± 0.192 | 0.3796 | 0.3457 | 0.3519 |
| `Stateless_Replanning` | 0.3796 ± 0.0114 | 0.0384 ± 0.0050 | 0.0241 ± 0.0114 | 1.5574 ± 0.0266 | 3.604 ± 0.161 | 0.3889 | 0.3766 | 0.3581 |
| `MaskOnly_NoCausalRev` | 0.4537 ± 0.0172 | 0.2154 ± 0.0048 | 0.0407 ± 0.0131 | 1.3815 ± 0.0069 | 4.054 ± 0.036 | 0.4768 | 0.4383 | 0.4382 |
| `Vpre_Vpost_Revision_NoActiveView` | 0.4500 ± 0.0120 | 0.2076 ± 0.0154 | 0.0407 ± 0.0094 | 1.3926 ± 0.0105 | 4.063 ± 0.081 | 0.4768 | 0.4321 | 0.4321 |
| `Full_VisPhys_Loop` | 0.4518 ± 0.0105 | 0.2105 ± 0.0174 | 0.0407 ± 0.0094 | 1.3926 ± 0.0105 | 4.207 ± 0.086 | 0.4815 | 0.4321 | 0.4321 |
| `Oracle_GT_Reference` | 0.5778 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.4222 ± 0.0000 | 3.000 ± 0.000 | 0.5833 | 0.5926 | 0.5556 |

## 5. Architecture Ablations (`stage2b_e5_ablations.json`)
| Variant | E1_S2 F1 | E1_S2 Pair | E1_S5 F1 | E1_S5 Pair | E2_S2 Top1 Exec | E2_S2 AUROC |
|---|---|---|---|---|---|---|
| `VisPhysNet_Full` | 0.9920 ± 0.0001 | 0.9867 | 0.8505 ± 0.0089 | 0.7083 | 0.3796 ± 0.0346 | 0.7979 |
| `Independent_Encoders` | 0.9936 ± 0.0036 | 0.9889 | 0.8414 ± 0.0232 | 0.6778 | 0.3766 ± 0.0286 | 0.8023 |
| `No_Relational_Graph` | 0.9664 ± 0.0093 | 0.9400 | 0.9003 ± 0.0169 | 0.7833 | 0.3704 ± 0.0151 | 0.7975 |
| `No_CrossSurface_Patch_Vectors` | 0.9909 ± 0.0033 | 0.9867 | 0.8841 ± 0.0135 | 0.7639 | 0.3735 ± 0.0116 | 0.7999 |
| `TwoFrame_Only` | 0.9903 ± 0.0025 | 0.9822 | 0.8951 ± 0.0289 | 0.7694 | 0.3642 ± 0.0190 | 0.7932 |
