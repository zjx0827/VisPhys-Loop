# Final Research Proposal: VisPhys-Loop

**Title**: *VisPhys-Loop: Geometry-Grounded Interaction Verification and Skill-Chain Revision for Robotic Manipulation*  
**Target Venue**: CVPR 2026 (Computer Vision & Pattern Recognition)  
**Run ID**: `online-skill-phys-verify-20261215`  
**Status**: Stage 1 Refined & Gated (`novelty-check`: `PROCEED`, `research-review`: `PROCEED` with Go/No-Go gates)

---

## 1. Frozen Problem Anchor

In partially observable robotic manipulation under physical constraints (articulated drawers, tight-clearance cavities, overhangs, and multi-object clutter), two coupled visual-physical ambiguities break both open-loop VLM/skill planners and naive controller-driven recovery:
1. **Controller-Ambiguous Post-Action Confounding**: Controller termination signals (`reached` vs. `blocked`) and coarse 1D displacement thresholds fail to distinguish true progress from physical failure—conflating *empty grasps / slips / wrong-part actuation* with valid progress (`reached`), and conflating *benign expected contact* (drawer end-stop closure or support resting) with *geometric jams* (`blocked`), even when displacement magnitudes match.
2. **Pre-Grasp Skill-Chain Myopia**: Locally valid grasps or axis-aligned bounding-box checks fail downstream when full skill chains violate wrist/finger clearance, rim/lip overhangs, non-convex insertion paths, or receptacle closure constraints—requiring non-prehensile reorientation (e.g., support-mediated topple-and-regrasp) or detour chains selected *prior* to execution and revised *during* execution when visual evidence contradicts prior assumptions.

**Core Scientific Question**:
> *In partially observable robotic manipulation, when controller feedback, object displacement, and even local contact geometry are ambiguous, can a vision system perform task-conditioned 3D relational reasoning over partial RGB-D observations to verify whether the intended physical interaction actually progressed—and revise downstream skill-chain decisions accordingly without a digital twin or simulator ground truth?*

---

## 2. Method Thesis & Dominant Contribution

**One-Sentence Verifiable Delta**:
> *VisPhys-Loop couples pre-grasp ranking of heterogeneous manipulation skill chains under partial 3D observations with occlusion-aware, part-level motion verification that distinguishes benign contact from geometric obstruction and wrong-part actuation, enabling evidence-driven revision of the selected chain without a digital twin.*

**Paper Emphasis Allocation** (per external CVPR SAC review):
- **50% — Core Vision Method ($V_{\text{post}}$)**: Task-conditioned 3D relational interaction verification under partial observability and occlusion.
- **25% — Forward Geometric Reasoning ($V_{\text{pre}}$)**: Hard-geometry skill-chain feasibility prediction over the *same* shared relational representation.
- **15% — Decision Application**: Uncertainty-triggered active wrist re-observation & revocable belief-state skill-chain revision.
- **10% — Benchmark & Integrity Audit**: Matched-counterfactual test suite + strict non-privileged observation isolation audits.

---

## 3. Unified Visual-Physical Architecture

### 3.1 Non-Privileged Observation & Sensor Contract
Online inference receives **strictly** a serialized `Observation` struct (zero simulator `xpos`, `qpos`, XML geometry, segmentation IDs, or ground-truth contact forces):
- Calibrated external + wrist RGB-D frames $(I_t^{\text{ext}}, D_t^{\text{ext}}, I_t^{\text{wrist}}, D_t^{\text{wrist}})$ with camera intrinsics and forward-kinematics wrist extrinsics.
- Simulated robot joint encoder / gripper aperture readings $q_t$, commanded action $a_t$, and target specification text/tag.
- Camera-egomotion compensation projects all RGB-D depths into a unified robot-base frame point cloud $P_t \in \mathbb{R}^{N \times 6}$ ($N \in [1024, 2048]$ points per entity/scene crop), paired with online non-GT foreground/part masks (evaluated both with learned/unsupervised RGB-D part grouping and in an explicit Oracle-mask ablation) and ray-cast visibility/occlusion flags.

### 3.2 Shared Task-Conditioned 3D Relational Graph $G_t = (V_t, E_t)$
Rather than building disconnected point-cloud classifiers, both verifiers share a lightweight PointNet++/local-point encoder ($\sim 128\text{–}256$-D features, $< 2\text{ GB}$ VRAM in FP16 on RTX 5060) extracting a **task-conditioned 3D relational graph** $G_t = (V_t, E_t)$:
- **Nodes $V_t$**: `{target_object, distractor_object, target_part, distractor_part, gripper, support_surface, receptacle_cavity, obstacle_lip}`.
- **Directed Edge Features $E_t$**: relative 3D centroid & bounding offsets, local minimum surface clearance, directional swept-clearance along action axis, occlusion-robust unidirectional Chamfer surface motion $\Delta_{\text{surf}}(t \to t{+}1)$, gripper-part co-motion alignment, support-plane contact proximity, visibility coverage ratio $\nu_i \in [0,1]$, and geometric evidence confidence.

### 3.3 Post-Action Visual-Physical Interaction Verifier ($V_{\text{post}}$)
Given short temporal point-cloud windows $(G_t, G_{t+\frac{1}{2}}, G_{t+1})$ (2–4 frames across an action $a_t$), proprioceptive deltas $\Delta q_t$, and prior belief $\mathcal{B}_t$, a 2-layer Transformer relation encoder predicts a **structured multi-task state** $Z_t = (E_t^{\text{evt}}, R_t, T_t, O_t)$:
1. $E_t^{\text{evt}}$ (Interaction Event): `{grasp_attached, slip_or_drop, part_actuated, wrong_part_actuated, clean_place, no_effect}`.
2. $R_t$ (Target Relation Change): `{improved, unchanged, degraded}`.
3. $T_t$ (Termination Semantics): `{nominal_motion, benign_expected_stop, geometric_jam}`.
4. $O_t$ (Observation Sufficiency): calibrated probability of `{SUFFICIENT, INSUFFICIENT_EVIDENCE}` driving selective abstention and uncertainty-aware wrist re-observation when visual evidence is genuinely aliased (e.g., full occlusion).

From $Z_t$, deterministic marginalization yields the 5 actionable diagnostic states:
`{VALID_PROGRESS, BENIGN_CONTACT_PROGRESS, EMPTY_GRASP_OR_SLIP, WRONG_PART_ACTUATION, GEOMETRIC_JAM}` plus `ABSTAIN_REOBSERVE`.

### 3.4 Pre-Execution Skill-Chain Feasibility Verifier ($V_{\text{pre}}$)
Before execution and upon belief revision, $V_{\text{pre}} = g_\phi(G_t, \mathcal{C}_k, \pi)$ predicts full-chain conditional executability $\Pr(\text{success} \mid G_t, \mathcal{C}_k, \pi)$ and bottleneck stage across a unified, shared set of **4 core heterogeneous skill chains** (same goal specification across all candidates):
1. `Direct-Grasp-Place`
2. `Support-Mediated Topple-and-Regrasp`
3. `In-Hand / Support Reorient`
4. `Clearance-Detour` (approach/retract path avoiding rim/lip overhangs or wrist collision)

### 3.5 Active Re-Observation & Revocable Belief Revision
A lightweight belief vector $\mathcal{B}_t$ over part identity, hidden obstacle clearance, and grasp attachment updates after each verified interaction $Z_t$:
- `INSUFFICIENT_EVIDENCE` $\rightarrow$ move wrist camera to next-best-view from a fixed candidate viewpoint set (compared against `same-view extra frame` and `fixed extra view` controls!).
- `BENIGN_CONTACT_PROGRESS` $\rightarrow$ **continue** without false recovery/re-grasp.
- `EMPTY_GRASP_OR_SLIP` $\rightarrow$ local re-approach / re-grasp.
- `WRONG_PART_ACTUATION` $\rightarrow$ update part-identity belief $\mathcal{B}_t$, exclude acted distractor, re-ground target part.
- `GEOMETRIC_JAM` $\rightarrow$ update obstacle/clearance belief $\mathcal{B}_t$, penalize current chain family, and switch to highest-ranked feasible alternative (e.g., `Topple-and-Regrasp` or `Clearance-Detour`).

---

## 4. Intentional Complexity Rejected (Scope Discipline)
1. **Rejected**: 7B+ VLM fine-tuning (`Guardian`/`AHA` style) — fails 8 GB local VRAM, adds multi-second latency, and obscures 3D geometric contributions. (Small open-weight local VLM / RGB baseline is retained strictly as a comparison baseline.)
2. **Rejected**: Full digital-twin physics rollout (`Rehearse, Then Act` style) — requires privileged full-scene physics replica unavailable at test time.
3. **Rejected**: Claiming epistemic vs. aleatoric decomposition from single-network softmax entropy — replaced with honest selective abstention (`INSUFFICIENT_EVIDENCE`) and calibrated ECE / risk-coverage evaluation.
4. **Rejected**: 5+ disparate skill-chain templates in the initial Stage 2A/2B validation — trimmed to 4 same-goal chains across 3 core task families first, expanding only after passing Go/No-Go gates.

---

## 5. Non-Circularity & Integrity Safeguards
1. **Independent Outcome Labeling**: Scene/perturbation generators never emit class labels directly; labels come from an independent offline physical-outcome evaluator. Each perturbation type can trigger multiple outcomes, and each outcome arises from multiple physical mechanisms.
2. **Scene-Grouped Splits & Held-Out Families**: All counterfactual variants from a base scene belong to the same split; test splits hold out unseen object shapes, cabinet clearances, task compositions, sensor noise, and dynamics shifts.
3. **Three Automated Leakage Tests** (reported in paper/appendix):
   - *Observation Replay Test*: run verifiers offline purely from serialized `Observation` logs without MuJoCo.
   - *Privileged-State Invariance Test*: perturb/zero-out offline GT files while fixing `Observation` inputs and assert bit-identical model predictions.
   - *Metadata-Only Veto Test*: train a strong tabular classifier on non-visual metadata (`action_id`, `task_id`, `controller_status`, `step_count`) and verify it fails to match visual $V_{\text{post}}$ on matched counterfactuals.

---

## 6. Claims-to-Evidence Contract & Limitations
| Claim | Primary Evidence Target | Pass Threshold (Pre-Registered) |
|---|---|---|
| **C1**: Task-conditioned 3D relational reasoning disambiguates matched-displacement benign contact, wrong-part motion, empty grasp, and jams under occlusion | Track A (E1): Matched-Counterfactual Benchmark on unseen geometries | Macro-F1 $\ge$ +8 pp over strongest non-Oracle baseline (`DiMuRe-style`, `XGBoost-3D`, `PointNet++`) |
| **C2**: Shared relational $V_{\text{pre}}$ predicts heterogeneous chain executability where axis-aligned BBox and per-skill Q-products fail | Track B (E2): Hard Geometry $V_{\text{pre}}$ Benchmark (identical-BBox concavity, rim overhang, wrist/finger clearance) | Top-1 success $\ge$ +8 pp over swept-volume & STAP-style baselines; lower regret |
| **C3**: Uncertainty-gated active wrist re-observation outperforms fixed/random views at matched observation budget | Track A/C (E3): Active Observation Ablation + `same-view extra frame` control | Significant F1/ECE gain at matched extra-view budget |
| **C4**: Coupling $V_{\text{pre}} \leftrightarrow V_{\text{post}}$ via revocable belief revision outperforms `Pre-only`, `Post-only`, `Pre+Post` (no revision), and `Stateless Replanning` | Track C (E4): Closed-Loop Factorial Ablation across 3+ seeds | $\ge$ +8 pp end-to-end success under equal step/observation budgets |

**Explicit Limitations & Scope Boundaries**: Primary closed-loop experiments are conducted in MuJoCo 4.1.0 physics simulation under calibrated depth noise, sensor dropout, and dynamics perturbations (plus an independent external scene split / real RGB-D verification clips if captured in Stage 2). Claims will explicitly scope physical control validation to simulated manipulation benchmarks without overclaiming unverified real-robot hardware deployment.
