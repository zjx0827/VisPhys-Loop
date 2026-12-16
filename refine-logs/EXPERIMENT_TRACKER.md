# VisPhys-Loop Experiment Tracker

**Run ID**: `online-skill-phys-verify-20261215`  
**Hardware**: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB) | MuJoCo 4.1.0 | PyTorch 2.12.1+cu130

| Stage / Block | Description | Status | Key Metric Target | Actual Result | Artifact |
|---|---|---|---|---|---|
| **Stage 1 Pilot** | `idea-stage/pilot_env_check.py` | ✅ Done | Verify physics & RGB-D signal | `1.12 s` wall, 31.5× empty-grasp sep, topple saves drawer | `idea-stage/pilot_results.json` |
| **Stage 2A-0/1** | Integrity tests (`G0`) & 150-pair counterfactual probe (`G1`, `G2`) | ✅ Done | 0 GT leakage; `G1` & `G2` pass | `G0` replay/invariance/veto `True`; `G1` & `G2` passed (`+5.05 pp` F1, `+8.45 pp` pair acc) | `results/stage2a_probe.json` |
| **Stage 2B-1 (E1)** | 2,795 counterfactual events (`S0–S6`) & 3-seed `VisPhysNet` | ✅ Done | OOD Macro-F1 / PairAcc gain over B4/B5/B7/B8 | `S2_geom` F1 `0.9920 ± 0.0001`, PairAcc `0.9867` (`+5.34 pp` F1 / `+12.00 pp` pair over `B5_MLP`, McNemar `p=4e-5`) | `results/stage2b_e1_vpost.json` |
| **Stage 2B-2 (E2)** | Hard-geometry chain feasibility (`S0–S6`) & 3-seed `V_pre` | ✅ Done | `G3`: Top-1 Exec `+8 pp` over STAP & SweptVol | `S2_geom` Top-1 Exec `0.3796 ± 0.0346` (`+8.33 pp` vs STAP `p=0.0243`, `+9.26 pp` vs SweptVol `p=0.0059`) | `results/stage2b_e2_vpre.json` |
| **Stage 2B (E5)** | Shared vs. independent & relational graph ablations (3 seeds) | ✅ Done | Verify graph & cross-surface contribution | `VisPhysNet_Full` beats `No_Relational_Graph` (`0.9920` vs `0.9664`), `TwoFrame_Only`, and `No_CrossSurface` on `S2_geom` | `results/stage2b_e5_ablations.json` |
| **Stage 2C-1 (E3)** | Active wrist re-observation & `INSUFFICIENT_EVIDENCE` (3 seeds) | ✅ Done | Superior F1/ECE vs matched budget & wait control | `S2_geom @ 0.35`: `0.9867` vs `0.9643` wait control; `S5_sensor`: `0.8609` vs `0.8365`; latency `5.1 ms`, `116 MB` VRAM | `results/stage2c_e3_active.json` |
| **Stage 2C-2 (E4)** | Closed-loop (`K<=3`, `N=180` OOD, `54` `S0_train` cal, 3 seeds) | ✅ Done | `G4–G6`: `> Stateless`, OOD splits, `+8 pp` E2E | `Full_VisPhys_Loop` `0.4518 ± 0.0105` (`+7.22 pp` vs `Stateless p=0.0066`, `+9.07 pp` vs `Vpre_Only`, `+18.88 pp` vs `Vpost_Only`, `+9.62 pp` vs `RuleBased`; `G4–G6` green; live `0.70`, `2.03 s/ep`) | `results/stage2c_e4_closedloop.json` |
| **Stage 2D (`S7_ext` & Figs)** | Held-out external split `S7_ext` & 4 CVPR 2026 PDF figures | ✅ Done | Zero-shot `S7_ext` + publication PDFs | `S7_ext` E1 F1 `0.9978 ± 0.0032`, E2 `0.3241` vs `0.2222` SweptVol; 4 PDF figures in `paper/figures/` | `results/stage2d_s7_external.json` |
