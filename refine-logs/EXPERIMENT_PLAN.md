# Experiment Plan: VisPhys-Loop (`VisPhys-Bench`)

**Grounded Proposal**: [FINAL_PROPOSAL.md](FINAL_PROPOSAL.md)  
**Hardware Budget**: Single NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM), MuJoCo 4.1.0 offscreen RGB-D (`240x320`, measured `51,170.8 physics steps/s` and `131.5 RGB-D backproj/s` in `idea-stage/pilot_results.json`).  
**Discipline**: Staged Go/No-Go validation (Stage 2A $\rightarrow$ 2D) so flawed assumptions fail fast before large-scale runs.

---

## 1. Benchmark Architecture & Anti-Leakage Splits

### 1.1 Three Core Task Families & Four Same-Goal Skill Chains
All candidate chains within a scene share the exact same task completion goal:
1. **Task Family 1 — Drawer Close / Jam**: Push or close an articulated drawer (with or without a held/placed object inside) when end-stop contact, mid-stroke hidden obstacle jams, or adjacent-drawer confusion can occur.
2. **Task Family 2 — Grasp / Empty / Slip**: Grasp diverse rigid/non-convex objects under partial occlusion, offset error, or mass/friction slip perturbations (including temporal mid-action frames).
3. **Task Family 3 — Constrained Insertion & Closure**: Place objects of varying shapes/concavities into shallow or lip-overhanging articulated drawers/containers and close them, selecting among 4 candidate chains:
   - `Direct-Grasp-Place`
   - `Topple-and-Regrasp`
   - `In-Hand / Support Reorient`
   - `Clearance-Detour`
   *(Plus explicit **paired control scenarios** where `Direct-Grasp-Place` succeeds, and **no-feasible-chain** scenarios where all 4 fail, preventing prior collapse!)*

### 1.2 OOD Generalization Splits (S0–S7)
All counterfactual variants from the same underlying scene are grouped strictly into one split:
- **S0 (IID)**: Held-out seeds on seen geometry families.
- **S1 (Unseen Instances)**: Unseen object dimensions, handle offsets, and textures.
- **S2 (Unseen Geometry Families)**: Held-out non-convex L-shapes, flared necks, lip overhangs, and divider cavities never seen during training.
- **S3 (Unseen Compositions)**: Novel pairings of seen objects and seen receptacles.
- **S4 (Unseen Task Templates)**: Novel multi-step combinations.
- **S5 (Sensor Shift)**: Synthetic Kinects/RealSense depth noise ($\sigma_z \propto z^2$), edge dropout, missing-depth holes, and camera extrinsic jitter ($\pm 1.5\text{ cm}, \pm 2^\circ$).
- **S6 (Dynamics Shift)**: Unseen friction coefficients ($[0.5, 2.5]$), object masses ($0.1\text{–}0.8\text{ kg}$), and controller gain/tracking perturbations.
- **S7 (External Validation)**: Independently parameterized procedural layout generator (distinct cabinet/table geometry rules) + optional captured real RGB-D counterfactual tabletop clips for vision-verifier transfer check.

---

## 2. Five Core Experiment Blocks & Baselines

### Block E1 — Matched-Displacement Interaction Verification (Track A, **Highest Priority**)
- **Claim Tested**: **C1** — Task-conditioned 3D relational reasoning distinguishes benign contact, wrong-part actuation, empty grasp, and jams when low-order motion statistics and controller status match.
- **Matched Counterfactual Pairs (P1–P6)**:
  - **P1**: Normal drawer end-stop (`BENIGN_CONTACT`) vs. mid-stroke obstacle jam (`GEOMETRIC_JAM`) — matched displacement ($\pm 5\text{ mm}$), matched `blocked` status, matched action type.
  - **P2**: Clean grasp+lift vs. empty grasp that nudges object identically (`matched object & EE displacement`).
  - **P3**: Target drawer actuation vs. adjacent wrong-drawer actuation (`matched total displacement & part size`).
  - **P4**: Stable grasp transport vs. post-grasp slip (`matched final pose`, requiring temporal 2–4 frame evidence).
  - **P5**: Benign support-resting contact vs. container-rim collision stall (`matched height & local delta`).
  - **P6**: Benign occlusion vs. occluded drop (`matched visible point count & occlusion ratio`, testing `INSUFFICIENT_EVIDENCE` abstention).
- **Compared Systems (12 total)**:
  - `B0`: Majority / task prior
  - `B1`: Controller status + proprioception (`pos_err`, `q_grip`)
  - `B2`: Target 3D displacement threshold
  - `B3`: Object–EE centroid co-motion residual
  - `B4`: **DiMuRe-style full local geometric verifier** (centroid residual + gripper aperture + support proximity)
  - `B5`: **XGBoost / MLP on strong engineered 3D features** (target/distractor disp, local clearances, displacement direction cosine, visibility ratio, support delta)
  - `B6`: RGB-only temporal CNN/ResNet-18 baseline
  - `B7`: Two-frame RGB-D lightweight CNN
  - `B8`: Generic PointNet++ / DGCNN classifier (no explicit relational graph $G_t$)
  - `B9`: Local open-weight VLM (zero-shot/quantized on 8 GB VRAM, if local weights feasible without API)
  - `B10`: **VisPhys-Loop $V_{\text{post}}$** (shared 3D relational graph $G_t \to G_{t+1}$, w/ and w/o `INSUFFICIENT_EVIDENCE` + active re-observation)
  - `B11`: Oracle state reference (upper bound)
  - *(Plus **Metadata-Only Negative Control** to prove zero label leakage!)*
- **Decisive Metrics**: Macro-F1, Matched-Pair Accuracy (both A and B in pair correct), `BENIGN` vs `JAM` Balanced Accuracy, False-Continuation Rate, False-Intervention Rate, Calibration (Brier, NLL, ECE), Risk-Coverage AUC.

### Block E2 — Hard Pre-Execution Chain Feasibility (Track B)
- **Claim Tested**: **C2** — Shared relational $V_{\text{pre}}$ outperforms BBox rules, swept-volume checks, and per-skill Q composition on hard geometries.
- **7 Hard Geometry Sub-Families**: (1) Identical-BBox concavity (L-shape vs. solid block), (2) Rim/lip overhang blocking exit, (3) Finger clearance violation (object fits, gripper fingers collide), (4) Wrist-housing trajectory collision, (5) Orientation-dependent passage, (6) Occluded rear obstruction, (7) Post-placement closure interference; plus balanced `All-Succeed` and `All-Fail` control scenes.
- **Baselines**: Height-only rule, OBB + clearance rule, Observed-point-cloud occupancy/swept-volume checker, Per-skill PointNet++ precondition (Liang-style), **STAP-style per-skill success product**, Non-relational chain classifier, **VisPhys-Loop $V_{\text{pre}}$**, Oracle candidate evaluator.
- **Metrics**: Top-1 Executed Success, Pairwise Ranking Accuracy, Candidate AUROC/AUPRC, Regret vs. Best Available Chain, Bottleneck-Stage Accuracy, No-Feasible-Chain F1, ECE.

### Block E3 — Uncertainty-Driven Active Re-Observation
- **Claim Tested**: **C3** — Deciding *when* and *where* to acquire an extra wrist RGB-D view improves disambiguation over matched-budget baselines.
- **Baselines (fixed shared candidate view set)**: No re-observation, `Same-view extra frame` (wait control), Always re-observe, Random re-observe (budget-matched), Visibility-threshold trigger, Classification-entropy trigger, **VisPhys-Loop Active View**.
- **Metrics**: Macro-F1 & ECE vs. average observations/episode curve, extra wall-clock latency (p50/p95).

### Block E4 — Closed-Loop Factorial Ablation (Track C)
- **Claim Tested**: **C4** — Full coupled loop (`V_pre + V_post + Belief Revision + Active View`) significantly improves end-to-end task success under identical scene seeds, skill library, action generator, retry cap, and step/observation budgets.
- **Variants**: Greedy Open-Loop, Strong Rule-Based Heuristic System, `V_pre` only, `V_post` only, `V_pre + V_post` (no revision), **Stateless Replanning** (re-run verifiers from scratch without belief history $\mathcal{B}_t$), `V_pre + V_post + Revision` (no active view), **Full VisPhys-Loop**, Oracle-GT Reference.
- **Metrics**: End-to-End Task Success (+ 95% scene-grouped bootstrap CI, paired McNemar test), Recovery Success, Unnecessary Recovery Rate, Failed Actions / Episode, Steps / Success, Latency p50/p95, Peak GPU VRAM.

### Block E5 — Architecture &GT-Isolation Ablations
- Shared vs. independent encoders for $V_{\text{pre}}$ and $V_{\text{post}}$; Explicit relational graph $G_t$ vs. flat concatenation; 2 frames vs. 4 frames; Unsupervised/learned RGB-D part segmentation vs. Oracle segmentation masks; All 3 Integrity Tests (`Observation Replay`, `Privileged-State Invariance`, `Metadata-Only Veto`).

---

## 3. Staged Execution Schedule & Go/No-Go Gates (RTX 5060 8 GB)

Because our pilot achieved `51k steps/s` and `131.5 RGB-D frames/s` (~`1.1 s` for multi-trial physics + rendering), we execute Stage 2 in **4 gated sub-phases**:

| Phase | Scale | Est. Wall Time (RTX 5060) | Gate Checked |
|---|---|---:|---|
| **Stage 2A (Counterfactual Probe)** | 150 matched pairs (P1–P6) + 3 integrity scripts + B4/B5/B8/B10 | ~15–25 min | **G0 (Integrity)**, **G1 (Identifiability)**, **G2 ($V_{\text{post}}$ +8 pp over B4/B5)** |
| **Stage 2B (Offline Data & Model Training)** | 3,000 interaction events ($V_{\text{post}}$) + 800 initial hard scenes $\times$ 4 chains ($V_{\text{pre}}$) cached to `.npz`, 3 seeds FP16 training | ~35–55 min | **G3 ($V_{\text{pre}}$ +8 pp on identical-BBox/unseen over STAP & swept-vol)** |
| **Stage 2C (Closed-Loop & Active View)** | 360+ unseen closed-loop scenes across S0–S6 + E3 + E4 factorial ablation (3 seeds) | ~40–60 min | **G4 (> Stateless Replanning)**, **G5 (OOD S2/S5/S6)**, **G6 (+8 pp E2E success)** |
| **Stage 2D (External Split S7 & Figures)** | External scene generator S7 + calibration/risk-coverage/qualitative plots + real RGB-D check (if captured) | ~20–30 min | Final paper-readiness audit before ARIS `auto-review-loop` |

*Total estimated Stage 2 local compute*: **~2.0–2.8 hours** wall-clock on the single RTX 5060 Laptop GPU, fitting comfortably within a single session with full 3-seed statistical rigor.
