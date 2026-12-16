# VisPhys-Loop: Geometry-Grounded Interaction Verification and Skill-Chain Revision for Robotic Manipulation

**Built autonomously via the [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) pipeline (Idea Discovery, Novelty/Research Audits, Stage-Gated Experiments, Two-Round Cross-Model Review, and CVPR 2026 LaTeX/PDF Generation).**

- **Paper PDF (CVPR 2026 format, 10 pages incl. References & Supplementary)**: [`paper/main.pdf`](paper/main.pdf)
- **Verified Experiment Artifacts**: [`results/`](results/) & [`refine-logs/VERIFIED_METRICS_SUMMARY.md`](refine-logs/VERIFIED_METRICS_SUMMARY.md)
- **Cross-Model Review Provenance**: [`review-stage/AUTO_REVIEW.md`](review-stage/AUTO_REVIEW.md) & [`review-stage/PAPER_REVIEW.md`](review-stage/PAPER_REVIEW.md)

---

## Overview

Partially observable robotic manipulation fails at two coupled junctures:
1. **Controller-Ambiguous Post-Action Confounding** — Robot controllers report `reached` during offset empty nudges and `blocked` during benign drawer end-stop contact.
2. **Pre-Execution Skill-Chain Myopia** — Locally valid grasps jam downstream under upper-cabinet lips, finger clearance constraints, or drawer closure limits.

**VisPhys-Loop** pairs a compact shared 3D relational graph encoder (**VisPhysNet**, `116.02 MB` peak VRAM, `5.10 ms` V_post / `4.54 ms` V_pre on RTX 5060) with:
- **$V_{\text{post}}$ (Post-Action Interaction Verifier)**: Classifies 3-frame segmented 3D point-patch and cross-surface edge sequences + 16-D proprioception into 5 diagnostic states and selective `INSUFFICIENT_EVIDENCE` abstention.
- **$V_{\text{pre}}$ (Pre-Execution Chain Verifier)**: Scores 4 heterogeneous same-goal skill chains (`Direct-Grasp-Place`, `Topple-and-Regrasp`, `In-Hand-Reorient`, `Clearance-Detour`) via chain-conditioned cross-attention over $G_0$.
- **Uncertainty-Gated Active Wrist View & Closed-Loop Retry**: Requests wrist re-observation under ambiguity ($u_t \ge 0.22$) and performs source-calibrated (`S0_train`, $54 \times 4 = 216$ rollouts) hierarchical verification with persistent retry memory ($K_{\max} = 3$).

---

## Headline Verified Results (3-Seed Means, `results/*.json`)

| Evaluation Track | Split / Benchmark | Key Result | Notes / Negative Findings |
|---|---|---|---|
| **Track A (E1)** | `S2_geom` (300 identifiable pairs) | **0.9920** F1 / **0.9867** PairAcc | **0.9970 / 0.9923** on strict 130-pair subset; **0.9978** F1 on `S7_ext` |
| **Track A (E1)** | `S5_sensor` (extrinsic/depth jitter) | **0.8505** F1 (Ext+Wrist) | `B7_RGBD2FrameCNN` (`0.8746`) & `No_Relational_Graph` (`0.9003`) lead under severe jitter |
| **Track B (E2)** | `S2_geom` (9 hard sub-families) | **0.3796** Top-1 Exec (`0.4259` med.) | +8.33 pp over STAP (`0.2963`), +9.26 pp over SweptVol (`0.2870`); STAP leads on `S7_ext` (`0.3889` vs `0.3241`) |
| **Active View (E3)** | `S2_geom` / `S5_sensor` @ 0.35 budget | **0.9667** Pair / **0.8609** F1 | Beats `No_Reobs` (`0.9167`/`0.8477`) & `SameView_Wait`; `Visibility_Threshold` matches/exceeds at 35% |
| **Closed-Loop (E4)** | `N=180` OOD scenes ($K \le 3$) | **0.4518** E2E (`0.0407` unnec.) | **+9.07 pp** vs `Vpre_Only` (`0.3611`), **+7.22 pp** vs `Stateless` (`0.3796`, med. $p{=}0.0066$); ties `MaskOnly` (`0.4537`) |
| **Live Uncached Check** | 10 unseen `S2_geom` rollouts | **0.70** success (`2.03 s/ep`) | End-to-end physics + segmentation + inference from reset initial scenes |

---

## Repository Structure

```
├── src/visphys/
│   ├── env/            # MuJoCo simulator wrapper, P1-P6 counterfactuals, hard scenes, skill chains
│   ├── perception/     # RGB-D fusion, non-privileged segmentation, relational graph & featurizer
│   ├── models/         # VisPhysNet (V_post + V_pre), baselines (B0-B8, STAP, Liang-style, MLP/HistGBDT)
│   ├── loop/           # BeliefState & Empirical Bayes causal transition reweighting
│   └── eval/           # Metrics, bootstrap CIs, McNemar tests, and Gate G0 integrity audits
├── scripts/            # Stage 2A-2D runners, figure generator, table exporter, forensics audit
├── results/            # Verified JSON outputs for Stage 2A-2D (E1-E5, S7_ext)
├── refine-logs/        # Experiment plan, tracker, proposal, narrative report, verified tables
├── review-stage/       # Independent cross-model Codex Round-1 & Round-2 reviews
└── paper/              # Official CVPR 2026 LaTeX source, figures/*.pdf, and compiled main.pdf
```

---

## Reproducing Experiments & Audits

Requires Python 3.11+ with PyTorch (CUDA), MuJoCo $\ge 3.0$, NumPy, scikit-learn, SciPy, and Matplotlib (and `tectonic` to recompile `paper/main.pdf`).

```bash
# 1. Stage 2A counterfactual probe & G0 integrity checks
python scripts/run_stage2a_probe.py

# 2. Generate Stage 2B datasets (S0-S6) & train 3 seeds + E1/E2 evaluation
python scripts/generate_stage2b_datasets.py
python scripts/train_and_eval_stage2b.py
python scripts/run_stage2b_e5_only.py

# 3. Stage 2C active re-observation (E3) & closed-loop ablation (E4)
python scripts/run_stage2c_e3_active.py
python scripts/run_stage2c_e4_closedloop.py

# 4. Stage 2D external S7_ext evaluation & CVPR PDF figures
python scripts/run_stage2d_s7_and_figures.py

# 5. Forensics claim-vs-JSON & citation audit + PDF compile
python scripts/audit_paper_numbers.py
cd paper && tectonic -X compile main.tex
```
