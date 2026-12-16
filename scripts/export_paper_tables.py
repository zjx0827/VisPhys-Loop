"""Export exact verified metrics from all 7 Stage 2A-2D JSON files into refine-logs/VERIFIED_METRICS_SUMMARY.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "refine-logs" / "VERIFIED_METRICS_SUMMARY.md"


def _load(name: str) -> dict[str, Any]:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, (int, float)):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    return str(v)


def _fmt_ms(mean: Any, std: Any = None, digits: int = 4) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{float(mean):.{digits}f}"
    return f"{float(mean):.{digits}f} ± {float(std):.{digits}f}"


def main() -> None:
    s2a = _load("stage2a_probe.json")
    e1 = _load("stage2b_e1_vpost.json")
    e2 = _load("stage2b_e2_vpre.json")
    e5 = _load("stage2b_e5_ablations.json")
    e3 = _load("stage2c_e3_active.json")
    e4 = _load("stage2c_e4_closedloop.json")
    s7 = _load("stage2d_s7_external.json")

    lines: list[str] = [
        "# Verified Metrics Summary (Extracted Verbatim from `results/*.json`)",
        "",
        "## 0. Stage 2A Counterfactual Probe (`stage2a_probe.json`)",
        f"- Wall sec: `{s2a['wall_sec']}`, Counts: `{s2a['dataset_counts']}`, Gates: `{s2a['gates']}`",
        "",
        "## 1. Track A (E1): Post-Action Interaction Verification (`stage2b_e1_vpost.json` & `stage2d_s7_external.json`)",
        f"- Split counts: `{e1['split_counts']}`",
        f"- Gates: `{e1['gates']}`",
        f"- Paired Stats S2_geom: `{e1['paired_stats_s2_geom']}`",
        f"- Paired Stats S5_sensor: `{e1['paired_stats_s5_sensor']}`",
        "",
        "### E1 Macro-F1 / Matched-Pair Acc / ECE across Splits (Identifiable)",
        "| Method | S0_test | S1_inst | S2_geom | S3_comp | S5_sensor | S6_dyn | S7_ext (E1) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    e1_methods = [
        "B0_Majority",
        "B1_ControllerOnly",
        "B2_TargetDispThresh",
        "B3_CoMotionResidual",
        "B4_DiMuReStyle",
        "B5_HistGBDT_3DFeat",
        "B5_MLP_3DFeat",
        "B6_RGB2FrameCNN",
        "B7_RGBD2FrameCNN",
        "B8_GenericPointNet",
        "MetadataOnly_Control",
        "B10_VisPhysNet_Ours_3SeedMean",
        "B11_Oracle",
    ]
    splits_e1 = ["S0_test", "S1_inst", "S2_geom", "S3_comp", "S5_sensor", "S6_dyn"]
    for m in e1_methods:
        cells = []
        for sp in splits_e1:
            d = e1["metrics_by_split"][sp].get(m)
            if d:
                f1 = _fmt_ms(d.get("macro_f1"), d.get("macro_f1_std"))
                pa = _fmt(d.get("matched_pair_acc"))
                ece = _fmt(d.get("ece"))
                cells.append(f"{f1} / {pa} / {ece}")
            else:
                cells.append("—")
        d7 = s7["e1_vpost_s7"].get(m)
        if d7:
            f1 = _fmt_ms(d7.get("macro_f1"), d7.get("macro_f1_std"))
            pa = _fmt(d7.get("matched_pair_acc"))
            ece = _fmt(d7.get("ece"))
            cells.append(f"{f1} / {pa} / {ece}")
        else:
            cells.append("—")
        lines.append(f"| `{m}` | " + " | ".join(cells) + " |")

    lines.extend(["", "### E1 S2_geom Full Metrics", "| Method | Macro-F1 | Acc | PairAcc | BenignVsJam | FalseInt | MissedJam | ECE | Brier | AURC |", "|---|---|---|---|---|---|---|---|---|---|"])
    for m in e1_methods:
        d = e1["metrics_by_split"]["S2_geom"].get(m)
        if d:
            lines.append(
                f"| `{m}` | {_fmt_ms(d.get('macro_f1'), d.get('macro_f1_std'))} | {_fmt(d.get('accuracy'))} | "
                f"{_fmt(d.get('matched_pair_acc'))} | {_fmt(d.get('benign_vs_jam_bal_acc'))} | "
                f"{_fmt(d.get('false_intervention_rate'))} | {_fmt(d.get('missed_jam_rate'))} | "
                f"{_fmt(d.get('ece'))} | {_fmt(d.get('brier'))} | {_fmt(d.get('risk_coverage_aurc'))} |"
            )

    lines.extend([
        "",
        "## 2. Track B (E2): Pre-Execution Chain Feasibility (`stage2b_e2_vpre.json` & `stage2d_s7_external.json`)",
        f"- Gates: `{e2['gates']}`",
        f"- Paired Stats S2_geom: `{e2['paired_stats_s2_geom']}`",
        f"- Subfamily Top-1 Exec S2_geom: `{e2['s2_subfamily_top1_exec']}`",
        "",
        "### E2 Top-1 Executed Success / Candidate AUROC / Pairwise Ranking Acc",
        "| Method | S0_test | S2_geom | S5_sensor | S6_dyn | S7_ext | S2 identical_bbox |",
        "|---|---|---|---|---|---|---|",
    ])
    e2_methods = [
        "HeightOnly",
        "OBB_Clearance",
        "Observed_SweptVolume",
        "PerSkill_PointNet_LiangStyle",
        "STAP_ChainProduct",
        "NonRelational_ChainMLP",
        "VisPhysNet_Vpre_Ours_3SeedMean",
        "VisPhysNet_Vpre_Ours_MedianSeed",
        "Oracle_BestChain",
    ]
    for m in e2_methods:
        cells = []
        for sp in ["S0_test", "S2_geom", "S5_sensor", "S6_dyn"]:
            d = e2["metrics_by_split"][sp].get(m)
            if d:
                t1 = _fmt_ms(d.get("top1_executed_success"), d.get("top1_executed_success_std"))
                auc = _fmt(d.get("candidate_auroc"))
                pw = _fmt(d.get("pairwise_ranking_acc"))
                cells.append(f"{t1} / {auc} / {pw}")
            else:
                cells.append("—")
        d7 = s7["e2_vpre_s7"].get(m)
        if d7:
            t1 = _fmt_ms(d7.get("top1_executed_success"), d7.get("top1_executed_success_std"))
            auc = _fmt(d7.get("candidate_auroc"))
            pw = _fmt(d7.get("pairwise_ranking_acc"))
            cells.append(f"{t1} / {auc} / {pw}")
        else:
            cells.append("—")
        dib = e2["s2_identical_bbox_concavity_metrics"].get(m)
        if dib:
            cells.append(f"{_fmt_ms(dib.get('top1_executed_success'), dib.get('top1_executed_success_std'))} / {_fmt(dib.get('candidate_auroc'))}")
        else:
            cells.append("—")
        lines.append(f"| `{m}` | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. Track A/C (E3): Active Re-Observation & Runtime Profile (`stage2c_e3_active.json`)",
        f"- Runtime Profile: `{e3['runtime_profile']}`",
        f"- E3-B Unidentifiable Detection: `{e3['e3b_unidentifiable_detection']}`",
        "",
        "### E3-A Policies at Operating Budget",
        "| Split | Policy | Macro-F1 | PairAcc | ECE | AURC |",
        "|---|---|---|---|---|---|",
    ])
    for sp, sp_data in e3["e3a_active_view"].items():
        lines.append(f"| **{sp}** | budget={sp_data.get('op_budget')} | — | — | — | — |")
        for pname, d in sp_data.get("policies_at_op_budget", {}).items():
            lines.append(
                f"| {sp} | `{pname}` | {_fmt_ms(d.get('macro_f1'), d.get('macro_f1_std'))} | "
                f"{_fmt(d.get('matched_pair_acc'))} | {_fmt(d.get('ece'))} | {_fmt(d.get('risk_coverage_aurc'))} |"
            )

    lines.extend([
        "",
        "## 4. Track C (E4): Closed-Loop K<=3 Factorial Ablation (`stage2c_e4_closedloop.json`)",
        f"- Scenes: `n_cal_scenes={e4['n_cal_scenes']}`, `n_scenes={e4['n_scenes']}`, `k_max={e4['k_max']}`, Calibrator: `{e4['calibrator_ood_3seed']}`",
        f"- Gates: `{e4['gates']}`",
        f"- Paired Stats (Median Seed): `{e4['paired_stats_median_seed']}`",
        f"- Live 10-scene uncached check: `{e4['live_uncached_10scene_check']}`",
        "",
        "| Policy | Overall E2E | Recovery Rate | Unnec Rec | Failed Acts | Steps/Succ | S2_geom | S5_sensor | S6_dyn |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for pol, d in e4["overall_3seed"].items():
        s2v = e4["by_split_3seed"]["S2_geom"][pol]["e2e_success"]
        s5v = e4["by_split_3seed"]["S5_sensor"][pol]["e2e_success"]
        s6v = e4["by_split_3seed"]["S6_dyn"][pol]["e2e_success"]
        lines.append(
            f"| `{pol}` | {_fmt_ms(d['e2e_success'], d['e2e_success_std'])} | {_fmt_ms(d['recovery_success_rate'], d['recovery_success_rate_std'])} | "
            f"{_fmt_ms(d['unnecessary_recovery_rate'], d['unnecessary_recovery_rate_std'])} | {_fmt_ms(d['failed_actions_per_ep'], d['failed_actions_per_ep_std'])} | "
            f"{_fmt_ms(d['steps_per_success'], d['steps_per_success_std'], 3)} | {s2v:.4f} | {s5v:.4f} | {s6v:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Architecture Ablations (`stage2b_e5_ablations.json`)",
        "| Variant | E1_S2 F1 | E1_S2 Pair | E1_S5 F1 | E1_S5 Pair | E2_S2 Top1 Exec | E2_S2 AUROC |",
        "|---|---|---|---|---|---|---|",
    ])
    for var, ad in e5["ablations"].items():
        e1s2 = ad["E1_S2_geom"]
        e1s5 = ad["E1_S5_sensor"]
        e2s2 = ad["E2_S2_geom"]
        lines.append(
            f"| `{var}` | {_fmt_ms(e1s2['macro_f1'], e1s2.get('macro_f1_std'))} | {_fmt(e1s2['matched_pair_acc'])} | "
            f"{_fmt_ms(e1s5['macro_f1'], e1s5.get('macro_f1_std'))} | {_fmt(e1s5['matched_pair_acc'])} | "
            f"{_fmt_ms(e2s2['top1_executed_success'], e2s2.get('top1_executed_success_std'))} | {_fmt(e2s2['candidate_auroc'])} |"
        )

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
