"""Forensics audit verifying all LaTeX citations, hygiene, and numerical claims match results/*.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TEX_DIR = ROOT / "paper" / "sec"
BIB_PATH = ROOT / "paper" / "main.bib"


def main() -> None:
    tex_texts = {p.name: p.read_text(encoding="utf-8") for p in sorted(TEX_DIR.glob("*.tex"))}
    all_tex = "\n".join(tex_texts.values())

    # 1. Verify every \cite{...} key exists in paper/main.bib with zero unused keys
    bib_txt = BIB_PATH.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_txt))
    cited_raw = re.findall(r"\\cite\{([^}]+)\}", all_tex)
    cited_keys = {k.strip() for grp in cited_raw for k in grp.split(",") if k.strip()}
    missing_cites = sorted(cited_keys - bib_keys)
    unused_cites = sorted(bib_keys - cited_keys)
    assert not missing_cites, f"Missing BibTeX keys: {missing_cites}"
    assert not unused_cites, f"Unused BibTeX keys: {unused_cites}"
    print(f"[Audit 1/4] Citations OK: {len(cited_keys)} unique keys cited, 0 missing, 0 unused.")

    # 2. Check no Markdown backticks, no **bold**, and no unescaped % in non-comment lines
    for name, txt in tex_texts.items():
        assert "`" not in txt, f"Stray backtick in {name}"
        assert "**" not in txt, f"Stray Markdown ** in {name}"
        for lno, ln in enumerate(txt.splitlines(), 1):
            stripped = ln.lstrip()
            if stripped.startswith("%") or ln.rstrip().endswith("{%"):
                continue
            assert not re.search(r"(?<!\\)%", ln), f"Unescaped % in {name}:{lno}: {ln}"
    assert "2,795" not in all_tex and "2{,}795" not in all_tex, "Stale E1 count 2,795 still in TeX!"
    print("[Audit 2/4] LaTeX hygiene OK: 0 backticks, 0 Markdown bold, 0 unescaped %, accurate E1 counts.")

    # 3. Verify all headline quantitative claims against results/*.json
    e1 = json.loads((RES / "stage2b_e1_vpost.json").read_text(encoding="utf-8"))
    e2 = json.loads((RES / "stage2b_e2_vpre.json").read_text(encoding="utf-8"))
    e5 = json.loads((RES / "stage2b_e5_ablations.json").read_text(encoding="utf-8"))
    e3 = json.loads((RES / "stage2c_e3_active.json").read_text(encoding="utf-8"))
    e4 = json.loads((RES / "stage2c_e4_closedloop.json").read_text(encoding="utf-8"))
    s7 = json.loads((RES / "stage2d_s7_external.json").read_text(encoding="utf-8"))

    e1_total = sum(v["total"] for v in e1["split_counts"].values())
    assert e1_total == 3020, f"Unexpected E1 total {e1_total}"
    assert "3{,}020" in tex_texts["4_experiments.tex"]

    must_exist_in_both = [
        ("0.9920", e1["metrics_by_split"]["S2_geom"]["B10_VisPhysNet_Ours_3SeedMean"]["macro_f1"]),
        ("0.9867", e1["metrics_by_split"]["S2_geom"]["B10_VisPhysNet_Ours_3SeedMean"]["matched_pair_acc"]),
        ("0.8505", e1["metrics_by_split"]["S5_sensor"]["B10_VisPhysNet_Ours_3SeedMean"]["macro_f1"]),
        ("0.8746", e1["metrics_by_split"]["S5_sensor"]["B7_RGBD2FrameCNN"]["macro_f1"]),
        ("0.9003", e5["ablations"]["No_Relational_Graph"]["E1_S5_sensor"]["macro_f1"]),
        ("0.9978", s7["e1_vpost_s7"]["B10_VisPhysNet_Ours_3SeedMean"]["macro_f1"]),
        ("0.3796", e2["metrics_by_split"]["S2_geom"]["VisPhysNet_Vpre_Ours_3SeedMean"]["top1_executed_success"]),
        ("0.2963", e2["metrics_by_split"]["S2_geom"]["STAP_ChainProduct"]["top1_executed_success"]),
        ("0.2870", e2["metrics_by_split"]["S2_geom"]["Observed_SweptVolume"]["top1_executed_success"]),
        ("0.3889", s7["e2_vpre_s7"]["STAP_ChainProduct"]["top1_executed_success"]),
        ("0.3241", s7["e2_vpre_s7"]["VisPhysNet_Vpre_Ours_3SeedMean"]["top1_executed_success"]),
        ("0.9667", e3["e3a_active_view"]["S2_geom"]["policies_at_op_budget"]["VisPhys_ActiveView_Ours"]["matched_pair_acc"]),
        ("0.8609", e3["e3a_active_view"]["S5_sensor"]["policies_at_op_budget"]["VisPhys_ActiveView_Ours"]["macro_f1"]),
        ("0.8504", e3["e3b_unidentifiable_detection"]["S5_sensor"]["VisPhys_Sufficiency_PreReobs"]["auroc"]),
        ("0.9776", e3["e3b_unidentifiable_detection"]["S2_geom"]["Entropy_Only"]["auroc"]),
        ("5.103", e3["runtime_profile"]["vpost_latency_ms_p50"]),
        ("4.542", e3["runtime_profile"]["vpre_latency_ms_p50"]),
        ("116.02", e3["runtime_profile"]["peak_vram_mb"]),
        ("0.4518", e4["overall_3seed"]["Full_VisPhys_Loop"]["e2e_success"]),
        ("0.4537", e4["overall_3seed"]["MaskOnly_NoCausalRev"]["e2e_success"]),
        ("0.3611", e4["overall_3seed"]["Vpre_Only"]["e2e_success"]),
        ("0.3556", e4["overall_3seed"]["RuleBased_Heuristic"]["e2e_success"]),
        ("0.2630", e4["overall_3seed"]["Vpost_Only"]["e2e_success"]),
        ("0.5778", e4["overall_3seed"]["Oracle_GT_Reference"]["e2e_success"]),
        ("0.9062", e4["calibrator_ood_3seed"]["auroc_mean"]),
        ("0.0407", e4["overall_3seed"]["Full_VisPhys_Loop"]["unnecessary_recovery_rate"]),
    ]

    for str_val, json_val in must_exist_in_both:
        assert abs(float(str_val) - float(json_val)) < 1e-3, f"Mismatch {str_val} vs {json_val}"
        assert str_val in all_tex or f".{str_val.split('.')[1][:3]}" in all_tex, f"Headline value {str_val} missing from TeX!"

    # 4. Verify PDF exists and compiled pages
    pdf_p = ROOT / "paper" / "main.pdf"
    assert pdf_p.exists() and pdf_p.stat().st_size > 100_000
    print(f"[Audit 3/4] Quantitative Claims OK: all {len(must_exist_in_both)} headline metrics verified.")
    print(f"[Audit 4/4] PDF Artifact OK: {pdf_p} ({pdf_p.stat().st_size:,} bytes).")
    print("FORENSICS_AUDIT_PASSED")


if __name__ == "__main__":
    main()
