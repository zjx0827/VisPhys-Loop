## Score & Verdict

- Overall Score: 4/10
- Verdict: not ready
- Confidence: 4/5

**Weak reject.** VisPhysNet demonstrates genuinely strong interaction verification on identifiable simulated scenes. However, the paper overstates its integrity guarantees, misses two pre-registered performance thresholds, and fails to establish the incremental value of its causal revision mechanism. The strongest publishable contribution is the matched-counterfactual verification benchmark and relational verifier.

## Claims vs. Evidence Audit

I cross-checked all three requested documents against the underlying result JSONs and evaluation scripts.

| Claim / Gate | Assessment | Evidence and reviewer concerns |
|---|---|---|
| **G0** | 🔴 **Failed in full evaluation** | Replay and privileged invariance return true. However, `G0_metadata_veto_all_splits=False`. MetadataOnly F1/PairAcc on S0, S2, S3 are respectively **0.5523/0.3167, 0.5343/0.2867, 0.5498/0.2889**. All violate the 0.28 PairAcc ceiling. The narrative's 0.5790 belongs to S7. Furthermore, the invariance test constructs corrupted GT without actually substituting it. |
| **C1 / G1** | 🟢 **Strong, scoped evidence** | S2 identifiable F1 0.9920, PairAcc 0.9867, benign-vs-jam accuracy 0.9889. Excellent results, but restricted to 300 identifiable events out of 325. |
| **C1 / G2** | 🟠 **Implementation passes, proposal fails** | Gains over B5-MLP are +5.34 pp F1 and +12.00 pp PairAcc. The proposal requires **+8 pp F1**. The evaluation code uses +4.5 pp F1 and +8 pp PairAcc. With B5 already at 0.9386, the original F1 target is mathematically unattainable. Disclose this discrepancy explicitly. |
| **C1 / E5** | 🟠 **Robustness reversal** | On S5_sensor, VisPhysNet loses to the 2D RGB-D CNN in F1 (**0.8505 vs 0.8746**), PairAcc (0.7083 vs 0.8333), and ECE (0.1317 vs 0.0148). Removing the relational graph improves F1 to **0.9003**. The proposed geometric representation is demonstrably noise-sensitive. |
| **C2 / G3** | 🟢 **Narrow pass** | S2 executed success 0.3796 beats STAP by **8.33 pp** and swept volume by 9.26 pp. The STAP margin clears the gate by only 0.33 pp. The nonrelational MLP trails by 3.70 pp and wins on identical-BBox concavity (0.3333 vs 0.3056). S5 loses badly to PerSkill (0.1759 vs 0.3333), and S7 loses to STAP (**0.3241 vs 0.3889**). |
| **C3** | 🔴 **Insufficient evidence** | At 35% budget, active observation improves F1 over random by 1.04/1.18 pp on S2/S5. However, visibility thresholding wins both (1.0000/0.8774 vs 0.9867/0.8609). Entropy ties S2 F1. No paired significance or matched fixed-view result establishes the original claim. |
| **C4 / G4** | 🟠 **Gate passes, proposal misses** | Full beats Stateless by **7.22 pp** in three-seed mean, below the promised 8 pp. Median-seed gain is 7.78 pp, 95% CI [2.78, 13.33], p=0.006611. This supports persistent retry history. |
| **G5** | 🟢 **Pass** | Full improves over Pre-only by +10.19, +8.64 and +8.02 pp across S2/S5/S6. The gate establishes positive transfer on these three splits. |
| **G6** | 🟢 **Pass with attribution caveat** | Full gains +9.07 pp over Pre-only, +18.88 pp over Post-only and +9.62 pp over rules. No-revision ties Pre-only at 0.3611. |
| **C4 mechanism** | 🔴 **Unsupported** | MaskOnly achieves **0.4537**, exceeding Full's 0.4518. Full's median-seed edge is +0.56 pp, CI [−1.11, +2.78], p=1.0. Revision without active viewing scores 0.4500. The strongest evidence favors simple exclusion of previously tried chains. |

**Additional methodological concerns**

- **Calibration.** The 0.9062 OOD AUROC comes from supervised nine-feature adaptation on 54 disjoint `S0_train` closed-loop scenes. Describe it as source-calibrated OOD evaluation. Report the unadapted verifier separately.
- **Seed selection.** E2's purported median seed is selected using **E1 S2 F1**. Its 0.4259 success produces the +12.96 pp paired STAP comparison and p=0.0243. These statistics cannot establish significance for the three-seed mean gain of 8.33 pp.
- **Closed-loop validity.** E4 evaluates cached chain outcomes from reset initial scenes. Even the ten live MuJoCo checks restart the simulator between attempts. This substantially limits claims of physical recovery under evolving scene states.

## Top 5 Concrete Writing & Framing Fixes for the CVPR 2026 Paper

1. **Recenter the paper on visual interaction verification.** Allocate the main contribution to matched counterfactuals, diagnostic verification and selective prediction. Present chain ranking as a secondary contribution and recovery as an application.

2. **Publish an explicit integrity and threshold reconciliation table.** Report every original threshold, implemented criterion, observed value and failed check. Remove claims that all integrity safeguards passed. Strengthen replay and GT-invariance testing.

3. **Make negative results first-class evidence.** Include the S5 RGB-D CNN victory, graph-removal improvement, S7 STAP victory and visibility-trigger advantage in the main tables. Explain the sensitivity of explicit 3D edges to calibration errors. Correct the E1 “external-only” description, since its feature extractor defaults to wrist fusion.

4. **Replace causal superiority claims with stage-conditioned empirical reweighting.** The implementation uses conditional transition lifts and ignores the diagnostic-class argument during reweighting. Report MaskOnly prominently. Treat the S0_val β=0.75 result as model-selection evidence, insufficient to establish OOD superiority.

5. **Separate statistical evidence and deployment scope.** Report three-seed means, individual seeds, paired scene-level confidence intervals and actual observation costs. Distinguish executed success from argmax success, network latency from episode latency, and reset-based simulated retries from state-preserving physical recovery.

**Bottom line:** A credible vision paper remains possible. The current evidence supports strong controlled verification and useful retry memory. It does not establish robust geometric superiority, superior learned active sensing, or beneficial causal revision.

*Review performed directly against local artifacts without rerunning experiments. File-write approval failed, so the standalone Markdown report and Obsidian memory updates could not be saved.*
