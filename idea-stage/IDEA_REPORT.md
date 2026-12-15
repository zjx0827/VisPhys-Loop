# Idea Discovery Report

**Direction**: Online Skill Generation & Physical Feasibility Verification + Object-Interaction Verification & Autonomous Recovery (CVPR 2026)  
**Date**: 2026-12-15  
**Target Venue**: CVPR 2026  
**Pipeline**: `research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline`  
**Run ID**: `online-skill-phys-verify-20261215`  

## Executive Summary

We completed the full 5-phase ARIS Idea Discovery pipeline (`research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline`) grounded in the user's two manipulation directions: (1) online skill generation & physical feasibility verification, and (2) object-interaction verification & autonomous recovery.

- **Selected Top Proposal**: **VisPhys-Loop: Geometry-Grounded Interaction Verification and Skill-Chain Revision for Robotic Manipulation** — unifying a task-conditioned 3D relational post-action interaction verifier ($V_{\text{post}}$, 50% paper focus) and a forward pre-execution skill-chain feasibility verifier ($V_{\text{pre}}$, 25% focus) over a shared partial-view RGB-D relational graph $G_t = (V_t, E_t)$, coupled via uncertainty-gated active re-observation and revocable belief revision (15% focus) without a digital twin or simulator ground-truth leakage.
- **Empirical Pilot (`idea-stage/pilot_results.json`)**: Verified locally on RTX 5060 + MuJoCo 4.1.0 (`1.12 s` wall time): pre-grasp RGB-D geometry prevents upright tall-bottle drawer jams (`drawer_q=0.175 m` failed vs. topple-regrasp `drawer_q=-0.0007 m` succeeded), while 3D surface displacement separates controller-confounded `reached` empty grasps (`0.0025 m` vs. `0.0788 m` valid lift), wrong-drawer pulls (`0.0018 m` target vs. `0.0609 m` distractor), and `blocked` benign end-stop contact (`0.1620 m` closure).
- **Cross-Model Codex (`gpt-6.3-astra`) Gate Results**: Both independent audits returned **`PROCEED`** (`novelty-check`: `thread_id 01a2793c-db04-7da3-9df0-56973ac11d84`; `research-review`: `thread_id 01a27944-e707-78b3-abc9-2013d1c93582`, current score 4.0/10 pre-experiment with 8.0/10 conditional Clear Accept potential contingent on matched-counterfactual identifiability and OOD generalization gates).
- **Refinement Handoff**: Detailed architecture, anti-leakage safeguards, Go/No-Go gates, and staged RTX 5060 experiment roadmap are finalized in [FINAL_PROPOSAL.md](../refine-logs/FINAL_PROPOSAL.md), [EXPERIMENT_PLAN.md](../refine-logs/EXPERIMENT_PLAN.md), and [EXPERIMENT_TRACKER.md](../refine-logs/EXPERIMENT_TRACKER.md).

## Literature Landscape

We surveyed 2020–2026 literature across arXiv, Semantic Scholar, and web sources (via `arxiv_fetch.py`, `semantic_scholar_fetch.py`, and web search) spanning four coupled research themes relevant to visually grounded robotic manipulation under physical constraints.

### Theme A: Online Skill Generation & Agentic Manipulation
Foundation-model robot coding and reasoning frameworks have shifted manipulation from fixed task-specific policies toward executable programs, spatial value maps, and test-time skill synthesis:
- **Code as Policies** (Liang et al., 2022, `arXiv:2209.07753`) and **VoxPoser** (Huang et al., 2023, `arXiv:2307.05973`) synthesize Python control logic or composable 3D value maps zero-shot from language instructions and perception APIs, yet evaluate constraints step-by-step without verifying multi-step downstream receptacle/articulation clearance before the initial grasp.
- **ReKep** (Huang et al., 2024, `arXiv:2409.01652`) optimizes $SE(3)$ trajectories over VLM-proposed 3D relational keypoint constraints, offering real-time reactive optimization, but assumes the stage decomposition and grasp mode are already physically feasible and relies on open-world keypoints rather than explicit post-contact co-motion verification.
- **SpatialVLM** (Chen et al., 2024, `arXiv:2401.12168`) and **RoboRefer** (Zhou et al., 2025, `arXiv:2506.04308`) endow VLMs with metric 3D spatial reasoning and spatial referring, improving static localization without closing the loop on multi-step physical feasibility or post-execution interaction verification.
- **HexaShell** (Gao et al., 2026, `arXiv:2610.23479`), **RoboSkill** (Xie et al., 2026, `arXiv:2609.37810`), and **Skill2Real** (He et al., 2026, `arXiv:2610.02788`) demonstrate large gains when agents execute or reuse task skills. However, HexaShell's top performance relies on offline human-curated per-task skill guides mined across multiple exploration seeds, and RoboSkill/Skill2Real focus on multi-episode skill consolidation or Proposer-Verifier-Governor sim-to-real transfer rather than zero-prior single-episode online skill-chain feasibility.
- **PEAR** (Tang et al., 2026, `arXiv:2611.18562`) trains reasoning models via simulation RL to command end-effector poses directly, showing strong nominal success at high test-time compute (`xhigh`), yet suffers severe degradation under constrained reasoning budgets and repeated controller-stagnation loops when lacking explicit 3D clearance checks and post-action object-displacement verification.
- **Rehearse, Then Act** (Choi et al., 2026, `arXiv:2612.12095`) catches downstream spatial/temporal violations by rolling forward programs inside a **digital twin** simulator before execution. While effective when a synchronized physics replica exists, it requires a full digital twin of object geometry and articulation physics rather than predicting feasibility directly from noisy online RGB-D observations.

### Theme B: 3D Geometry, Articulated Objects & Physical Feasibility
- **Where2Act** (Mo et al., 2021, `arXiv:2101.02692`), **Contact-GraspNet** (Sundermeyer et al., 2021, `arXiv:2103.14127`), **FormNet** (Zeng et al., 2020, `arXiv:2012.00284`), and **GAPartNet** (Geng et al., 2022, `arXiv:2211.05272`) establish 3D RGB-D / point-cloud affordance, grasp synthesis, and cross-category actionable part pose estimation (handles, drawers, lids). However, local graspability or single-part affordance does not guarantee downstream placement feasibility (e.g., an upright grasp on a tall bottle is locally valid on the table yet physically unplaceable inside a shallow drawer).
- **Feasibility Distance Fields (FDF)** (Cui et al., 2026, `arXiv:2609.24632`) unify heterogeneous robot configuration-space constraints (collision, joint limits, manipulability) via neural distance fields, assuming known scene geometry rather than partial noisy RGB-D perception and omitting semantic skill-chain switching (such as support-mediated toppling and re-grasping).

### Theme C: Post-Execution Failure Verification & Autonomous Recovery
- **Inner Monologue** (Huang et al., 2022, `arXiv:2207.05608`) and **REFLECT** (Liu et al., 2023, `arXiv:2306.15724`) introduced LLM-based closed-loop feedback and hierarchical multi-modal failure explanation/correction.
- **AHA** (Duan et al., 2024, `arXiv:2410.00371`), **RACER** (Dai et al., 2024, `arXiv:2409.14674`), **Phoenix** (Xia et al., 2025, `arXiv:2504.14588`), **Guardian** (Pacaud et al., 2025/2026, `arXiv:2512.01946`), **TCoT** (Li et al., AAAI 2026, `DOI:10.1609/aaai.v40i8.37577`), **Vision-Guided Recovery** (Sivtsov et al., 2026), and **PAR** (Miao et al., ICECAI 2026, `DOI:10.1109/ICECAI72248.2026.11809055`) advance VLM-based failure detection and phase-aware intervention routing.
- **Critical Gap in Theme C**: Existing detectors largely rely on 2D RGB keyframes or global VLM semantic judgment and focus on obvious drops/misses. They rarely exploit calibrated 3D RGB-D point-cloud co-motion residuals against proprioception to cleanly separate **benign expected contact** (e.g., resting an object on a drawer floor or pushing a drawer panel shut, where a motion controller reports `blocked` despite valid task progress) from **wrong-part actuation** (pulling an adjacent drawer while the target stays static), **empty grasps** (controller `reached` with zero target motion), and **geometric jams**—and they do not feed those verified state updates back to re-rank pre-execution skill chains.

### Theme D: Perturbation & Recovery Benchmarks
- **LIBERO-PRO** (Zhou et al., 2025, `arXiv:2510.03827`) exposes memorization in VLA policies via object, initial-state, instruction, and environment perturbations, while **LIBERO-RECOVER** (Liu et al., 2026, `arXiv:2609.05178`) evaluates four levels of post-failure recovery across 1,000+ perturbed scenes. Both highlight that nominal open-loop success collapses under physical mismatches and unmodeled failures.

### Comparative Landscape Matrix

| Method / Work | Year & ID | Pre-Execution Full-Chain Feasibility? | Post-Execution Interaction Verification? | Disentangles Benign Contact vs. Jam? | Zero Offline Skill / Digital Twin? |
|---|---|---|---|---|---|
| Code as Policies (`2209.07753`) / VoxPoser (`2307.05973`) | 2022–2023 | Step-local only | Minimal / None | No | Yes |
| Where2Act (`2101.02692`) / GAPartNet (`2211.05272`) | 2021–2022 | Part/grasp-local only | No | No | Yes |
| ReKep (`2409.01652`) | 2024 | Keypoint trajectory opt. | No explicit contact classifier | No | Yes |
| REFLECT (`2306.15724`) / AHA (`2410.00371`) | 2023–2024 | No | VLM post-hoc explanation | No | Yes |
| Phoenix (`2504.14588`) / Guardian (`2512.01946`) | 2025–2026 | No | Multi-view VLM reflection | Partial (no 3D co-motion) | Yes |
| PAR (`10.1109/ICECAI72248.2026.11809055`) | 2026 | No | Phase-aware VLM routing | No | Yes |
| HexaShell (`2610.23479`) / RoboSkill (`2609.37810`) | 2026 | Offline/multi-run skill files | Basic notes/retry | No | No (offline skill library) |
| Rehearse, Then Act (`2612.12095`) | 2026 | Yes (digital twin rollout) | Via twin state | No (uses twin physics) | No (requires digital twin) |
| **Ours (Target Framework)** | **2026** | **Yes (RGB-D 3D skill-chain verifier)** | **Yes (3D co-motion + proprioceptive residual)** | **Yes (explicit 5-way state)** | **Yes (pure online RGB-D)** |

### Structural Gaps Motivating Our Research
1. **Graspable-but-Unplaceable Pre-Execution Myopia**: Current online skill/grasp predictors score local graspability without verifying downstream 3D receptacle clearance and swept-volume compatibility across the full skill chain (unless given a full physics digital twin or offline human skill files).
2. **Controller-Ambiguous Post-Action Confounding**: Motion controllers conflate *empty grasps* with *valid progress* (both return `reached`) and conflate *benign expected support/panel contact* with *geometric jams* (both return `blocked`), triggering either silent failure or destructive unnecessary re-grasps.
3. **Disconnected Pre-Grasp & Post-Action Verification**: No prior CVPR framework couples an online RGB-D pre-execution skill-chain feasibility verifier with a post-execution 3D visual-physical interaction verifier through a shared revocable belief state.


## Ranked Ideas

To address the three structural gaps identified in the literature while respecting single-GPU (`RTX 5060 8 GB`) compute and zero-ground-truth-leakage constraints, we generated 8 candidate CVPR 2026 research concepts, filtered out 5 weaker/derivative variants, and ran a real MuJoCo 4.1.0 + RGB-D empirical pilot (`idea-stage/pilot_env_check.py`, results saved in `idea-stage/pilot_results.json`).

### Top 3 Ranked Candidates

#### Rank 1 (Top Pick — Unified D1 + D2): **VisPhys-Loop: Online 3D Visual-Physical Skill-Chain Feasibility & Interaction Verification for Autonomous Manipulation Recovery**
- **Core Thesis**: Unify **Direction 1 (pre-execution skill-chain physical feasibility)** and **Direction 2 (post-execution visual-physical interaction verification & recovery)** through a shared, zero-GT online 3D RGB-D perception and revocable belief loop.
- **Technical Architecture (CVPR Vision + Physics Core)**:
  1. **Online Partial-View RGB-D Scene & Articulated-Part Encoder**: Reconstructs calibrated object and receptacle 3D point clouds from RGB-D (wrist + external views) with epistemic occupancy/dimension uncertainty intervals under occlusion—no simulator GT poses, bounding boxes, or joint values.
  2. **Pre-Execution Neural-Geometric Skill-Chain Feasibility Verifier ($V_{\text{pre}}$)**: Before the first grasp, rolls out symbolic/geometric proxies of generic candidate skill modes (`Direct-Grasp-Place`, `Support-Mediated Topple-and-Regrasp`, `In-Hand Reorient`, `Articulated Pull/Push`, `Clearance Detour`) over the reconstructed 3D point cloud and learns a lightweight PointNet++/SE(3)-equivariant-inspired **3D Swept-Volume & Clearance Feasibility Network** (trained on randomized procedural shapes/clearances to predict chain feasibility $\hat{p}_{\text{feas}}$ and bottleneck stage under partial-view occlusion, avoiding brittle single-frame heuristics).
  3. **Post-Execution 3D Co-Motion Interaction Verifier ($V_{\text{post}}$)**: Given pre-/post-action RGB-D point clouds, foreground/part segmentation, and proprioceptive motion deltas ($\Delta \mathbf{x}_{\text{ee}}, \Delta g, e_{\text{pos}}$), computes occlusion-robust 3D surface residuals (unidirectional Chamfer displacement of target vs. distractor parts and gripper-object 3D co-motion) and classifies the outcome into 5 actionable interaction states:
     `{VALID_PROGRESS, BENIGN_CONTACT_PROGRESS, EMPTY_GRASP_OR_SLIP, WRONG_PART_ACTUATION, GEOMETRIC_JAM}`.
  4. **Uncertainty-Aware Active Re-Observation & Revocable Belief Controller**: Triggers an extra wrist-camera glance only when $V_{\text{pre}}$ uncertainty or occlusion is high; updates a revocable manipulation belief state upon $V_{\text{post}}$ feedback (continuing on `BENIGN_CONTACT_PROGRESS`, re-grounding the part on `WRONG_PART_ACTUATION`, re-grasping on `EMPTY_GRASP_OR_SLIP`, or switching to `Topple-and-Regrasp` on `GEOMETRIC_JAM`).
- **Pilot Empirical Signal (`idea-stage/pilot_results.json`)**: Strongly positive across all checks (see table below).
- **CVPR 2026 Fit**: High — combines partial-view 3D point-cloud geometric reasoning, cross-temporal 3D visual-physical interaction classification, and uncertainty-gated active viewpoint selection on a reproducible 8 GB GPU setup.

#### Rank 2 (D1-Focused Alternative): **ChainFeas-3D: Partial-View Swept-Volume Feasibility Prediction for Pre-Grasp Skill Reordering**
- **Core Concept**: Focuses solely on predicting multi-step physical feasibility of manipulation skill chains from noisy single/two-view RGB-D prior to grasping, learning a neural SDF/clearance margin predictor over articulated receptacles and grasp modes.
- **Trade-off vs. Rank 1**: Cleaner single-module scope, but leaves post-execution controller confounding (`EMPTY_GRASP` vs. `VALID_PROGRESS` and `BENIGN_CONTACT` vs. `JAM`) unsolved when execution deviates from plan.

#### Rank 3 (D2-Focused Alternative): **CoMotion-Verify: Disentangling Benign Contact from Manipulation Failures via 3D RGB-D Scene-Flow Residuals**
- **Core Concept**: Focuses solely on post-action 5-way interaction-state verification from pre-/post-RGB-D point clouds and proprioception, with reactive retry/re-grounding recovery.
- **Trade-off vs. Rank 1**: Strong vision classification story, but cannot prevent costly "graspable-but-unplaceable" mistakes before the first grasp (wasting steps lifting objects that cannot fit).

### Real MuJoCo 4.1.0 RGB-D Pilot Evidence (`idea-stage/pilot_results.json`)

Executed locally on `NVIDIA GeForce RTX 5060 Laptop GPU` (`torch 2.12.1+cu130`, `cuda_available=true`, `mujoco 4.1.0`, total wall-clock `1.12 s`; physics `51,170.8 steps/s`, RGB-D back-projection `131.5 frames/s`):

| Pilot Check | Condition / Trial | Controller Status (`pos_err`) | Online RGB-D Measurement (Zero GT) | True Physical Outcome |
|---|---|---|---|---|
| **Check 1 (3D Perception)** | Tall bottle (`0.145 x 0.048 m`) & shallow drawer (`0.085 m`) | — | Est. bottle `0.145 x 0.0463 m` (`0.04 mm` height err); est. clearance `0.0801 m` | Matches geometry within `< 5 mm` |
| **Check 2 (Phenomenon 1)** | Trial 1A: Greedy Upright Grasp $\rightarrow$ Direct Insert | `blocked` at insertion | Pre-grasp upright margin `-0.0648 m` (`feasible=False`) | Grasp ok (`z=0.1799 m`), insertion/closure **FAILED** (`drawer_q=0.175 m`) |
| **Check 2 (Phenomenon 1)** | Trial 1B: Topple $\rightarrow$ Horizontal Re-Grasp $\rightarrow$ Insert | `reached` | Pre-grasp horiz. margin `+0.0339 m` (`feasible=True`); post-topple `h=0.0501 m` | Re-grasp ok (`horizontal_regrasp_ok=True`), inserted & closed (**SUCCEEDED**, `drawer_q=-0.0007 m`) |
| **Check 3a (Phenomenon 2)** | `clean_grasp_lift` (`VALID_PROGRESS`) | `reached` (`0.0019 m`) | Target 3D disp `0.0788 m`, distractor `0.0000 m` | True lift progress |
| **Check 3b (Phenomenon 2)** | `offset_empty_grasp` (`EMPTY_GRASP_OR_SLIP`) | `reached` (`0.0000 m`) | Target 3D disp `0.0025 m`, distractor `0.0000 m` | **Controller fooled (`reached`)**, separated 31.5× by 3D disp |
| **Check 3c (Phenomenon 2)** | `wrong_drawer_pull` (`WRONG_PART_ACTUATION`) | `blocked` (`0.0236 m`) | Target 3D disp `0.0018 m`, distractor `0.0609 m` | Target static while distractor shifted 33.8× more |
| **Check 3d (Phenomenon 2)** | `benign_contact_drawer_close` (`BENIGN_CONTACT_PROGRESS`) | `blocked` (`0.0893 m`) | Target 3D disp `0.1620 m`, distractor `0.0000 m` | **Controller fooled (`blocked`)**, yet 0.162 m true closure |

### Eliminated Candidates (#4–#8)
- **#4 Offline Skill Library Distillation (`SkillBank-VLM`)**: Eliminated — relies on multi-seed offline exploration, violating single-episode unseen-task generalization and duplicating RoboSkill (`2609.37810`) / HexaShell (`2610.23479`).
- **#5 Digital-Twin Rollout Rehearsal (`SimTwin-Plan`)**: Eliminated — directly overlaps with *Rehearse, Then Act* (`2612.12095`) and requires privileged full-physics scene cloning.
- **#6 Pure Analytical BBox Thresholding (`RuleCheck-3D`)**: Eliminated — lacks CVPR deep-learning substance and fails under partial-view occlusion, non-axis-aligned shapes, and cluttered scenes (kept only as an ablation baseline!).
- **#7 End-to-End VLM Fine-Tuning on 7B+ Models (`FailVLM-7B`)**: Eliminated — exceeds 8 GB RTX 5060 VRAM for full training/fast closed-loop iteration and mirrors Guardian (`2512.01946`) / AHA (`2410.00371`).
- **#8 Tactile-Only Slip & Force Recovery (`ForceRecover`)**: Eliminated — requires force-torque/tactile hardware signals unavailable in RGB-D-only camera setups and lacks pre-grasp vision depth.


## Novelty Verification

**Independent Reviewer**: `gpt-6.3-astra` (`openai` family, headless `codex.exe exec`, reasoning effort `high`)  
**Trace & Audit Artifacts**: `.aris/traces/novelty-check.md` and `.aris/traces/novelty-check.jsonl` (`thread_id: 01a2793c-db04-7da3-9df0-56973ac11d84`)

### Verdicts
- **Rank 1 (`VisPhys-Loop`)**: **`PROCEED`** — Part-level 3D interaction verification, controller-feedback disambiguation (especially benign expected contact vs. equal-displacement geometric jam), and evidence-driven revision of heterogeneous skill chains maintain a clear, experimentally verifiable delta.
- **Rank 2 (`ChainFeas-3D`)**: **`PROCEED WITH CAUTION`** — Regrasp planning from partial point clouds, learned skill preconditions, placement-conditioned grasping, and swept-volume checking all have direct precedents; standalone novelty requires proving clear gains on full-chain feasibility over per-skill products and bounding-box rules.

### Closest Prior & Concurrent Works Identified by External Audit
| Paper | Exact Overlap | Concrete Technical Delta of VisPhys-Loop |
|---|---|---|
| **DiMuRe** (Yi et al., `arXiv:2611.04226`, Nov 2026) | Closest to $V_{\text{post}}$: uses RGB-D, robot state, and object/EE displacement residuals (Eq. 2) to verify grasps, re-observe, and route recovery without online simulator GT. | VisPhys-Loop advances beyond global centroid displacement to **part-level 3D surface motion attribution under occlusion** (target vs. distractor), **disambiguates benign expected contact from geometric jams**, and uses post-action evidence to revise pre-grasp skill-chain selection. |
| **Liang et al.** (CoRL 2022 / PMLR v205, 2023) | Closest to skill-chain $V_{\text{pre}}$: PointNet++ contact preconditions for planning push/topple/rotate/pick sequences in occluded shelves. | Predicts full **heterogeneous skill-chain executability** under articulated receptacle constraints and couples pre-execution ranking with post-execution part-level interaction diagnosis. |
| **VA-TAMP** (Chintalapudi et al., `arXiv:2611.16213`, Nov 2026) | Closest to swept-volume & active observation: updates RGB-D occupancy/shape hypotheses and inserts visibility-driven observation actions. | Learns chain-level success probabilities and failure causes rather than passive geometry alone, letting contact and part-motion evidence dynamically change the selected skill chain. |
| **Gualtieri & Platt** (IEEE RA-L 2021) | Joint segmentation/shape-completion uncertainty for multi-step regrasp planning. | Handles heterogeneous non-prehensile topple, articulated receptacle actuation, insertion clearance, and post-execution verification. |
| **Liu et al.** (`arXiv:2609.19946`, Sep 2026) | Pre-execution ranking of grasp-placement candidates from goal-conditioned point clouds. | Must rank heterogeneous multi-step skill chains across skill types, ordering, and intermediate states (beyond fixed grasp-place pairs). |

Additional concurrent neighbors noted for fair comparison/citation: **POT-VLA** (`2607.18016`), **UniManip** (`2602.13086`), **RAFAIL** (`2609.18324`), **Generalized Placeability Metric** (`2510.14584`), and **Rehearse, Then Act** (`2612.12095`).

### One-Sentence Verifiable Delta & Repositioning Adopted
> *VisPhys-Loop couples pre-grasp ranking of heterogeneous manipulation skill chains under partial 3D observations with occlusion-aware, part-level motion verification that distinguishes benign contact from geometric obstruction and wrong-part actuation, enabling evidence-driven revision of the selected chain without a digital twin.*

Key adjustments adopted directly from the Codex novelty audit:
1. **Reposition Title & Vision Core**: *VisPhys-Loop: Geometry-Grounded Interaction Verification and Skill-Chain Revision for Robotic Manipulation*, centering on **part-level 3D interaction verification under occlusion** and **benign contact vs. geometric jam disambiguation** (avoiding overclaiming raw centroid co-motion residual already in DiMuRe Eq. 2).
2. **Matched-Counterfactual Evaluation Mandate**: Include equal-displacement / matched-controller-feedback counterfactual pairs (e.g., normal drawer end-stop vs. mid-stroke obstacle jam; benign table/floor support contact vs. rim collision) so simple threshold heuristics cannot solve the task.
3. **Hard Pre-Grasp Scenarios**: Expand $V_{\text{pre}}$ tasks beyond `h_bottle > h_drawer` to cases where axis-aligned bounding-box rules fail (wrist/gripper-housing clearance, entry-lip obstruction, identical bounding boxes with different surface profiles, and occlusion-resolved chain selection).


## External Critical Review

**Independent Reviewer**: `gpt-6.3-astra` (`openai` family, headless `codex.exe exec`, reasoning effort `high`, CVPR Senior Area Chair persona)  
**Trace & Audit Artifacts**: `.aris/traces/research-review.md` and `.aris/traces/research-review.jsonl` (`thread_id: 01a27944-e707-78b3-abc9-2013d1c93582`)

### Verdict & Scores
- **Bottom-Line Verdict**: **`PROCEED`** (with focused scientific scope and explicit Stage 2 Go/No-Go kill gates).
- **Current Pre-Experiment Score**: **4.0 / 10** (Reject if submitted as pilot-only; Problem Importance 8/10, Technical Feasibility 8/10, Reproducibility Potential 8/10, Visual Contribution 4/10, Experimental Evidence 3/10).
- **Conditional Potential**: **8.0 / 10 (Clear Accept)** if Stage 2 establishes visual identifiability on matched counterfactuals, non-circular OOD generalization, and closed-loop gains over strong geometric/STAP/DiMuRe/stateless-replanning baselines.

### Strongest Case for CVPR Acceptance
The reviewer identified a compelling, unified computer vision core linking all three pilot contradictions:
> *In partially observable robotic manipulation, when controller feedback, object displacement, and even local contact geometry are ambiguous, can a vision system perform task-conditioned 3D relational reasoning to verify whether the intended physical interaction actually progressed—and revise downstream skill-chain decisions accordingly?*

Recommended paper emphasis rebalance: **`V_post` (50%, core vision method)**, **`V_pre` (25%, forward geometric reasoning)**, **Belief Revision (15%, decision application)**, and **Benchmark/Audit (10%)**, unified via a **shared task-conditioned 3D relational graph $G_t = (V_t, E_t)$**.

### Top 5 Named Risks & Concrete Mitigations Adopted
1. **Risk 1 — Benchmark Circularity & Train-Test Leakage (Severity 10/10)**:
   - *Risk*: Mapping perturbation templates 1-to-1 to class labels or deriving labels from verifier inputs (`blocked & Δx < ε`) creates shortcut leakage.
   - *Mitigation*: Separate scene/perturbation generation from independent physical-outcome evaluators; allow each perturbation to yield multiple outcomes and each outcome to arise from multiple mechanisms; group counterfactual variants by underlying scene; hold out unseen geometry families and task templates; and mandate a **Metadata-Only Negative Control** (a classifier using only action ID, task ID, controller status, and metadata must not approach the visual model).
2. **Risk 2 — Vision vs. Heuristics & State Non-Identifiability (Severity 10/10)**:
   - *Risk*: Simple displacement/height thresholds solve naive bottle/drawer cases, and occluded states (e.g., identical displacement for drawer end-stop vs. mid-stroke hidden obstacle) can be sensor-ambiguous.
   - *Mitigation*: Upgrade $V_{\text{post}}$ output to a structured multi-task prediction $Z_t = (E_t, R_t, T_t, O_t)$ (Event, Target Relation Change, Termination Status, Observation Sufficiency) allowing explicit `INSUFFICIENT_EVIDENCE` abstention + active wrist re-observation; evaluate on **matched-displacement counterfactual pairs** where threshold heuristics fail; expand $V_{\text{pre}}$ to identical-BBox concavity, rim/lip overhangs, finger/wrist clearance, and occluded obstructions.
3. **Risk 3 — Baseline Fairness & Newly Surfaced Prior Work (Severity 9.5/10)**:
   - *Risk*: **STAP** (`arXiv:2210.12250`) already composes per-skill feasibility over chains, and **DiMuRe** (`arXiv:2611.04226`) already uses motion residuals + gripper state + re-observation.
   - *Mitigation*: Implement **STAP-style per-skill composition**, **full DiMuRe-style local geometric verifier**, **XGBoost/MLP on strong engineered 3D features**, **observed point-cloud swept-volume collision checking**, and **Stateless Replanning** (no belief history) as mandatory first-class baselines.
4. **Risk 4 — Ground-Truth Isolation & Supervision Provenance (Severity 9.5/10)**:
   - *Risk*: Implicitly leaking MuJoCo `qpos`, segmentation IDs, XML dimensions, or contact flags into `V_pre`/`V_post` or `blocked` signals invalidates non-privileged claims.
   - *Mitigation*: Enforce a strict serialized `Observation` contract (RGB-D + calibrated extrinsics + simulated encoder/gripper readings + robot FK only), prohibit simulator segmentation IDs in the primary pipeline (evaluating learned/unsupervised RGB-D segmentation with an explicit Oracle-mask ablation), and run automated **Observation Replay**, **Privileged-State Invariance**, and **Metadata-Only** tests.
5. **Risk 5 — Sim-Only Defensibility at CVPR (Severity 8.5/10)**:
   - *Risk*: Single-generator sim results may exploit simulator-specific regularities.
   - *Mitigation*: Test under realistic depth noise, sensor dropout, extrinsic calibration jitter, dynamics shifts, an independent held-out scene generator / layout family (S7), and explicitly bound claims to simulated manipulation verification (optionally supplemented by recorded real RGB-D counterfactual clips if hardware/data is captured).

### Stage 2 Go / No-Go Gates Adopted from Review
- **Stage 2A Priority**: Build 120–200 **matched-displacement counterfactual pairs** first and verify Gate **G1 (Identifiability)** and Gate **G2 (Visual Necessity)**: our shared 3D relational verifier must beat strong engineered 3D features (XGBoost/MLP) and DiMuRe-style baselines on unseen matched pairs before full-scale closed-loop expansion.

<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:START -->
## Evidence Gate
**Status:** PASS

All required stage records, review receipts, artifacts, and report sections are present.
<!-- ARIS_IDEA_DISCOVERY_EVIDENCE_GATE:END -->
