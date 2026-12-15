# Research Brief: Online Visual-Physical Verification for Pre-Grasp Feasibility & Post-Action Recovery

## Problem Statement & Context
Vision-language and agentic robotic manipulation systems frequently fail on constrained and articulated tasks (e.g., inserting tall objects into shallow drawers, pulling articulated handles, clearing crowded baskets) for two coupled reasons discovered in empirical failure analyses on LIBERO-PRO (HexaShell and PEAR):

1. **Pre-Grasp Physical Feasibility Myopia ("Graspable-but-Unplaceable")**: Agents select grasps based on local object geometry or top-down heuristics without verifying whether the *full downstream skill chain* (grasp $\rightarrow$ transport $\rightarrow$ insertion $\rightarrow$ release $\rightarrow$ cabinet closure) satisfies 3D receptacle clearance and kinematic feasibility. Consequently, the robot successfully grasps an upright 14.5 cm bottle only to jam over an 8.5 cm shallow drawer, wasting hundreds of steps—whereas an online pre-grasp physical feasibility check would select a support-mediated reorientation (topple-on-table $\rightarrow$ horizontal re-grasp $\rightarrow$ insert). Offline human-reviewed per-task skill files achieve strong performance on seen training seeds, yet fail to generalize to unseen scenes and object dimensions.
2. **Post-Action Interaction Ambiguity ("Reached-but-Missed" vs. "Blocked-but-Placed")**: Raw proprioceptive/controller status (`reached` vs. `blocked`) cannot distinguish true physical task progress from failure modes. In observed trajectories, controllers report `reached` while the gripper closes on empty air or moves an adjacent wrong drawer, yet report `blocked` during *benign expected contact* (e.g., placing a bottle onto a drawer bottom or pushing a drawer panel shut), causing either silent hallucinated completion or destructive over-retraction.

## Core Research Objective
Design a **CVPR 2026** visual-physical perception and verification framework that unifies:
- **Direction 1 — Online Skill Generation & Pre-Execution Physical Feasibility Verification**: From calibrated multi-view/wrist RGB-D observations (zero simulator GT), reconstruct partial 3D object & articulated receptacle geometry, synthesize candidate skill-chain sequences (e.g., direct grasp-place, in-hand reorient, support-mediated topple-regrasp), and predict full-chain physical feasibility (receptacle clearance, swept-volume collision, grasp-mode compatibility) *before* the first grasp.
- **Direction 2 — Post-Execution Visual-Physical Interaction Verification & Autonomous Recovery**: From pre-/post-action RGB-D frames, 3D point-cloud scene-flow/displacement residuals, and proprioceptive motion cues, verify whether the *intended target object/part* achieved the expected physical state change, disentangle benign expected contact from empty grasps, slips, wrong-part actuation, and jams, and trigger targeted recovery or skill-chain switching.

## Constraints
- **Compute**: Single local NVIDIA RTX 5060 Laptop GPU (8 GB VRAM), MuJoCo 4.1.0 offscreen RGB-D rendering. All perception/verifier models must train and evaluate cleanly within a few GPU-hours locally.
- **Reproducibility**: Pure PyTorch + MuJoCo local benchmark; zero closed-source paid VLM API required for reproducing our main results, baselines, and ablations.
- **Target Venue**: CVPR 2026 (strong computer-vision core: RGB-D 3D geometry/articulated-part perception, learned visual-physical verification, uncertainty-aware active re-observation / non-circular evaluation).

## Non-Goals & Anti-Cheating Guarantees
- No per-task hardcoded heuristics or task-name branching (e.g., never `if "bottle" in task: topple()`).
- No offline human-written task skill files used at test time (Oracle skill/GT is strictly an upper-bound reference).
- No simulator ground-truth state leakage (`xpos`, `qpos`, true bounding boxes, contact flags) into the online perception, feasibility scoring, or recovery modules.
