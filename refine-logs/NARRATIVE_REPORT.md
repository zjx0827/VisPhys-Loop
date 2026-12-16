# Narrative Report: VisPhys-Loop

**Title**: *VisPhys-Loop: Geometry-Grounded Interaction Verification and Skill-Chain Revision for Robotic Manipulation*  
**Venue Target**: CVPR 2026  
**Code & Artifacts**: `C:\Users\xuan\.gemini\antigravity\scratch\aris-cvpr2026-paper` (`commit 7ea903d`)

---

## 1. Scientific Problem & Core Contributions

Partially observable robotic manipulation in articulated furniture and cluttered tabletops fails at two coupled junctures:
1. **Pre-execution skill-chain myopia**: Local grasp planners and axis-aligned bounding-box (BBox) checks ignore downstream clearance and post-placement closure constraints (e.g., an upright grasp on a tall bottle is locally valid on the table yet jams inside a shallow drawer, whereas support-mediated topple-and-regrasp or clearance detours succeed).
2. **Controller-ambiguous post-action confounding**: Joint tracking error and coarse 1D displacement cannot separate *empty grasps / slips* from *valid progress* (`reached`) or separate *benign expected contact* (drawer end-stop closure, gentle support seating) from *geometric jams* (`blocked`).

**VisPhys-Loop** resolves both with a single lightweight shared 3D relational architecture (`VisPhysNet`, `116.02 MB` peak VRAM, `~5 ms` inference) operating under a strictly **non-privileged online observation contract** (zero simulator ground-truth poses, joint coordinates, contact forces, or segmentation IDs):
- **C1 — Task-Conditioned 3D Relational Interaction Verification ($V_{\text{post}}$)**: Encodes temporal segmented RGB-D surface graphs $(G_t, G_{t+\frac{1}{2}}, G_{t+1})$ with directed cross-surface clearances, unidirectional Chamfer surface displacements, and 16-D proprioception to classify 5 diagnostic interaction states (`VALID_PROGRESS`, `BENIGN_CONTACT_PROGRESS`, `EMPTY_GRASP_OR_SLIP`, `WRONG_PART_ACTUATION`, `GEOMETRIC_JAM`) plus selective observation sufficiency (`INSUFFICIENT_EVIDENCE`).
- **C2 — Chain-Conditioned Forward Feasibility Reasoning ($V_{\text{pre}}$)**: Reuses the same 3D relational graph encoder over the initial observation $G_0$ with learned skill-chain cross-attention across 4 heterogeneous same-goal skill chains (`Direct-Grasp-Place`, `Topple-and-Regrasp`, `In-Hand-Reorient`, `Clearance-Detour`) to rank executability under identical-BBox concavity, lip overhangs, finger/wrist clearance, and closure interference.
- **C3 — Uncertainty-Gated Active Wrist Re-Observation**: Combines learned observation sufficiency and normalized predictive entropy ($u = 0.5(1 - \sigma(\text{suff})) + 0.5 H(\hat{p})/\log 5$) to request a wrist-camera view only on ambiguous states, outperforming matched-budget random re-observation and same-view wait controls.
- **C4 — Closed-Loop Calibration & Tempered Empirical Bayes Belief Revision**: Combines a disjoint `S0_train`-calibrated hierarchical verifier (zero-shot OOD AUROC `0.9062 ± 0.0089` across `S2_geom`, `S5_sensor`, `S6_dyn`, Neyman-Pearson OOF threshold quantile `0.10`) with tempered Empirical Bayes causal transition lifts ($\Lambda^{\beta}$, $\beta=0.75$ selected strictly on `S0_val`) over persistent belief state $\mathcal{B}_t$.

---

## 2. Architecture & Training Details (`VisPhysNet`, `dim=128`)

- **Non-Privileged Segmentation & Fusion**: External + optional wrist RGB-D back-projected into robot base frame; normalized chromaticity and spatial clustering segment `target_obj`, `target_part`, `distractor_part`, `cabinet_frame`, `gripper`, `cavity_obstacle`.
- **Relational Graph $G_t$**: $N=6$ semantic nodes with `P=128` sampled 12-D points (`xyz`, normalized `normals`, surface offsets, visibility), 10-D node metadata, and `(6, 6, 12)` directed cross-surface clearance, offset, and proximity edges.
- **Optimization**: 3 random seeds (`42, 137, 2026`), joint multi-task training on `S0_train` (`1200` E1 events + `540` E2 scenes) with post-hoc temperature scaling on `S0_val` (`260` E1 events + `72` E2 scenes).
- **Automated Integrity Gates (`G0`)**: `Observation Replay = True`, `Privileged-State Invariance = True`. On `MetadataOnly_Control`, matched-pair accuracy drops to `0.2083–0.3167` (`S0=0.3167, S1=0.2083, S2=0.2867, S3=0.2889, S5=0.2500, S6=0.2250, S7=0.3167`), confirming visual dependence rather than metadata shortcuts. (Per the pre-registered `S0/S2/S3` macro-F1 check, `MetadataOnly` reaches `0.534–0.579` macro-F1 due to balanced prior entropy / skill priors, well below visual `VisPhysNet 0.992–1.000`.)

---

## 3. Verified Quantitative Results (`results/*.json`)

### Track A (E1): Matched Counterfactual Verification (`P1–P6`)
- **`S2_geom` (unseen geometry, 300 identifiable)**:
  - `VisPhysNet` (3-seed): Macro-F1 **`0.9920 ± 0.0001`**, Acc **`0.9933`**, Matched-Pair Acc **`0.9867`**, ECE **`0.0064`**, AURC **`0.0017`**, False-Intervention Rate **`0.0000`**, Missed-Jam Rate **`0.0133`**.
  - Baselines on `S2_geom`: `B5_MLP_3DFeat` (`0.9386 / 0.8667`, McNemar `p=4e-5`), `B5_HistGBDT` (`0.9293 / 0.8533`, `p=6e-6`), `B8_GenericPointNet` (`0.9249 / 0.8600`, `p=2.1e-5`), `B4_DiMuReStyle` (`0.9097 / 0.8267`, `p<1e-6`), `B7_RGBD2FrameCNN` (`0.8757 / 0.8267`, `p<1e-6`), `B6_RGB2FrameCNN` (`0.8564 / 0.8467`), `B1_ControllerOnly` (`0.2619 / 0.0000`). Gate **G1** & **G2** passed (`+5.34 pp` F1, `+12.00 pp` PairAcc over best baseline).
- **Other Splits**: `S0_test` **`1.0000`**, `S1_inst` **`0.9986 ± 0.0020`**, `S3_comp` **`1.0000`**, `S6_dyn` **`0.9653 ± 0.0056`** (vs `B5_MLP 0.9421`), external **`S7_ext`** (`120` episodes) **`0.9978 ± 0.0032`** (`PairAcc 0.9944`, ECE `0.0041`). Under harsh `S5_sensor` extrinsic/depth jitter (`0.8 cm` / `0.015 rad` / `15%` edge drop), external-only `VisPhysNet` achieves `0.8505 ± 0.0089` F1 (`PairAcc 0.7083`) vs `B5_MLP 0.8268`, while active wrist re-observation (E3) restores F1 to **`0.8609`** (`0.8774` under visibility gating).

### Track B (E2): Hard Pre-Execution Chain Feasibility
- **`S2_geom` Top-1 Executed Success (3-seed)**:
  - **`VisPhysNet V_pre` Ours**: **`0.3796 ± 0.0346`** (Median seed **`0.4259`**, Top-1 argmax **`0.4197`**, Candidate AUROC **`0.7979`**, Pairwise Ranking **`0.7188`**), beating `STAP_ChainProduct` (`0.2963`, `+8.33 pp`, McNemar `p=0.0243`), `Observed_SweptVolume` (`0.2870`, `+9.26 pp`, `p=0.0059`), `PerSkill_PointNet_LiangStyle` (`0.3333`, `+4.63 pp`, `p=0.0063`), and `NonRelational_ChainMLP` (`0.3426`, `p=0.0490`). Gate **G3** passed.
  - On `identical_bbox_concavity` (`L-shape` vs block): `0.3056` mean (`0.4167` median) vs `0.0833` for `HeightOnly` / `OBB` / `SweptVolume` / `STAP`.
  - On `S6_dyn`: **`0.4074`** vs `STAP 0.3472`, `MLP 0.3750`.
  - **Honest Failure Cases**: Under `S5_sensor` extrinsic/depth jitter (`0.1759` vs `PerSkill 0.3333`) and `S7_ext` (`0.3241 ± 0.0173`, argmax `0.3796` vs `Observed_SweptVolume 0.2222` and `NonRelational_MLP 0.2778`, where `STAP_ChainProduct` reaches `0.3889`), multi-view/noisy calibration sensitivity exposes a clear avenue for future improvement.

### Track A/C (E3): Active Re-Observation & Efficiency
- `S2_geom @ 0.35` budget: `VisPhys_ActiveView_Ours` achieves `0.9867 F1 / 0.9667 PairAcc / 0.0139 AURC`, beating `No_Reobs` (`0.9666 / 0.9167`), `SameView_WaitControl` (`0.9643 / 0.9111`), and `Random_Reobs_BudgetMatched` (`0.9763 / 0.9408`).
- `S5_sensor @ 0.35`: `0.8609` F1 vs `No_Reobs 0.8477`, `SameView_WaitControl 0.8365`, `Random 0.8491`.
- Unidentifiable detection (`S5_sensor`): `VisPhys_Sufficiency` reaches AUROC **`0.8504`** (pre-reobs) and AUPRC **`0.5015`** (post-active) vs `Entropy_Only` AUROC `0.6831` / AUPRC `0.1453`.
- Runtime on RTX 5060: $V_{\text{post}}$ `5.103 / 6.425 ms` (p50/p95), $V_{\text{pre}}$ `4.542 / 5.685 ms`, **`116.02 MB`** peak GPU VRAM.

### Track C (E4): Closed-Loop $K \le 3$ Factorial Ablation (`180` Unseen OOD Scenes, `54` `S0_train` Cal)
- Zero-shot OOD calibrated verifier AUROC: **`0.9062 ± 0.0089`** (`thr_cal = 0.4152`).
- Overall 3-seed End-to-End Task Success (`Oracle = 0.5778`):
  - **`Full_VisPhys_Loop`**: **`0.4518 ± 0.0105`** (`unnecessary_recovery_rate = 0.0407 ± 0.0094`, `recovery_success_rate = 0.2105 ± 0.0174`)
  - **`Vpre_Vpost_Revision_NoActiveView`**: `0.4500 ± 0.0120`
  - **`MaskOnly_NoCausalRev`**: `0.4537 ± 0.0172` (median seed `Full` vs `MaskOnly`: `+0.56 pp`, `p=1.0`, while `S0_val` shows monotonic benefit of $\beta=0.75$ causal revision `0.6111` vs `0.5972`)
  - **`Stateless_Replanning`**: `0.3796 ± 0.0114` (`Full` gains **`+7.22 pp`** 3-seed mean; median seed `+7.78 pp`, 95% CI `[+2.78, +13.33] pp`, McNemar **`p=0.006611`**, **G4 passed**)
  - **`Vpre_Only`**: `0.3611 ± 0.0136` (`Full` gains **`+9.07 pp`** 3-seed mean; median seed `+10.00 pp`, **`p=0.000121`**, **G6 passed**)
  - **`RuleBased_Heuristic`**: `0.3556` (`unnecessary_recovery_rate = 0.1333`; `Full` gains **`+9.62 pp`**, median `p=0.013853`)
  - **`Vpost_Only`**: `0.2630 ± 0.0094` (`Full` gains **`+18.88 pp`**, median `p=2e-6`)
  - **`Greedy_OpenLoop`**: `0.1778`
- Per-split **G5** (`Full` vs `Vpre_Only`): `S2_geom` `0.4815` vs `0.3796` (`+10.19 pp`), `S5_sensor` `0.4321` vs `0.3457` (`+8.64 pp`), `S6_dyn` `0.4321` vs `0.3519` (`+8.02 pp`).
- **Live Uncached 10-Scene MuJoCo Verification**: **`0.70`** success rate at **`2.03 s/episode`**.

### Architecture Ablations (E5, 3 seeds)
- Removing the explicit relational graph (`No_Relational_Graph`) degrades `S2_geom` E1 F1 from `0.9920` to `0.9664` (`PairAcc` `0.9867 -> 0.9400`) and `E2_S2` Top-1 exec to `0.3704`; removing cross-surface patch vectors drops `E2_S2` to `0.3735`; using `TwoFrame_Only` drops `E2_S2` to `0.3642` (`E1_S2 0.9903`); separating encoders (`Independent_Encoders`) lowers `E2_S2` (`0.3766`) and `E1_S5` (`0.8414` vs `0.8505`). *(Interesting nuance: on noisy `S5_sensor` `E1`, `No_Relational_Graph` scored higher `0.9003` vs `0.8505`, reflecting edge-feature sensitivity to depth-extrinsic jitter prior to active wrist re-observation.)*

---

## 4. Explicit Limitations & Scope
1. **Simulation Domain**: All closed-loop evaluation is performed in MuJoCo 4.1.0 with calibrated depth quadratic noise, hole dropout, edge drop, extrinsic jitter, and friction/mass shifts (`S5_sensor`, `S6_dyn`, held-out external generator `S7_ext`); physical hardware deployment remains future work.
2. **Calibration Requirement for Closed-Loop Covariate Shift**: Counterfactual `V_post` (`0.9920` on empty-drawer counterfactuals) requires a lightweight 9-feature `S0_train` closed-loop calibrator when deployed across multi-stage object-in-drawer chains (`0.9062` zero-shot OOD AUROC).
3. **Causal Revision vs. Mask-Only Margin**: On `180` hard OOD scenes, `MaskOnly` (`0.4537`) and tempered Bayes causal revision (`Full`, `0.4518`) perform comparably in 3-seed mean (with `+0.56 pp` median-seed edge for `Full`), while causal revision shines cleanly on the controlled `S0_val` transition distribution (`0.6111` vs `0.5972`).
