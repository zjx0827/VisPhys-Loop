# VisPhys-Loop Experiment Tracker

**Run ID**: `online-skill-phys-verify-20261215`  
**Hardware**: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB) | MuJoCo 4.1.0 | PyTorch 2.12.1+cu130

| Stage / Block | Description | Status | Key Metric Target | Actual Result | Notes |
|---|---|---|---|---|---|
| **Stage 1 Pilot** | `idea-stage/pilot_env_check.py` (Phenomena 1 & 2 + FPS) | ✅ Done | Verify physics & RGB-D signal | `1.12 s` wall, 31.5× empty-grasp sep, topple saves drawer | `idea-stage/pilot_results.json` |
| **Stage 2A-0** | Observation contract + 3 Integrity Tests (`G0`) | ⏳ Pending | 0 GT leakage; metadata baseline near chance | — | Gate G0 |
| **Stage 2A-1** | 150+ matched counterfactual pairs P1–P6 (`E1` probe) | ⏳ Pending | Identifiable pairs exist (`G1`) & $V_{\text{post}}$ +8 pp (`G2`) | — | Gate G1, G2 |
| **Stage 2B-1** | Cache 3,000+ interaction events & train $V_{\text{post}}$ (3 seeds) | ⏳ Pending | OOD Macro-F1 +8 pp over DiMuRe / XGBoost / PointNet++ | — | Gate G2 |
| **Stage 2B-2** | Cache 800+ hard $V_{\text{pre}}$ scenes & train $V_{\text{pre}}$ (3 seeds) | ⏳ Pending | Top-1 success +8 pp over swept-vol & STAP (`G3`) | — | Gate G3 |
| **Stage 2C-1** | Active Re-Observation (`E3`) vs `same-view extra frame` | ⏳ Pending | Superior F1/ECE at matched observation budget | — | — |
| **Stage 2C-2** | Closed-Loop Factorial Ablation (`E4`) + `Stateless Replan` | ⏳ Pending | +8 pp E2E success (`G4`, `G6`), McNemar $p < 0.05$ | — | Gate G4, G6 |
| **Stage 2D** | OOD S1–S7 stress tests & publication plots | ⏳ Pending | Consistent OOD gain (`G5`) | — | Gate G5 |
