"""Run Stage 2B E5 ablations (4 variants x 3 seeds) reusing saved E1/E2 full results."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_and_eval_stage2b import (  # noqa: E402
    RES_DIR,
    SEEDS,
    _aggregate_seed_metrics,
    _apply_e1_ablation,
    _apply_e2_ablation,
    _load_npz,
    _predict_vpost_gpu,
    _predict_vpost_suff_gpu,
    _predict_vpre_gpu,
    _to_gpu,
    evaluate_vpre_predictions,
    train_joint_visphys,
)
from visphys.eval.metrics import evaluate_vpost_predictions  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2B E5-Only] Device={device} | Seeds={SEEDS}", flush=True)

    e1_saved = json.loads((RES_DIR / "stage2b_e1_vpost.json").read_text(encoding="utf-8"))
    e2_saved = json.loads((RES_DIR / "stage2b_e2_vpre.json").read_text(encoding="utf-8"))

    e5_out: dict[str, Any] = {
        "VisPhysNet_Full": {
            "E1_S2_geom": e1_saved["metrics_by_split"]["S2_geom"]["B10_VisPhysNet_Ours_3SeedMean"],
            "E1_S5_sensor": e1_saved["metrics_by_split"]["S5_sensor"]["B10_VisPhysNet_Ours_3SeedMean"],
            "E2_S2_geom": e2_saved["metrics_by_split"]["S2_geom"]["VisPhysNet_Vpre_Ours_3SeedMean"],
        }
    }

    e1_tr = _load_npz("e1_vpost_S0_train.npz")
    e1_va_raw = _load_npz("e1_vpost_S0_val.npz")
    e1_s2_raw = _load_npz("e1_vpost_S2_geom.npz")
    e1_s5_raw = _load_npz("e1_vpost_S5_sensor.npz")

    va_m = e1_va_raw["identifiable"].astype(bool)
    s2_m = e1_s2_raw["identifiable"].astype(bool)
    s5_m = e1_s5_raw["identifiable"].astype(bool)

    e1_va = {k: e1_va_raw[k][va_m] for k in e1_va_raw}
    e1_s2 = {k: e1_s2_raw[k][s2_m] for k in e1_s2_raw}
    e1_s5 = {k: e1_s5_raw[k][s5_m] for k in e1_s5_raw}

    e2_tr = _load_npz("e2_vpre_S0_train.npz")
    e2_va = _load_npz("e2_vpre_S0_val.npz")
    e2_s2 = _load_npz("e2_vpre_S2_geom.npz")

    tr1_keys = ("patches", "meta", "edges", "node_disp", "proprio", "skill_id", "y_diag", "y_evt", "y_rel", "y_term", "y_suff")
    ev1_keys = ("patches", "meta", "edges", "node_disp", "proprio", "skill_id", "y_diag")
    e2_keys = ("patches_0", "meta_0", "edges_0", "chain_success", "chain_bottleneck")

    ablation_modes = (
        ("Independent_Encoders", "indep"),
        ("No_Relational_Graph", "nograph"),
        ("No_CrossSurface_Patch_Vectors", "nopatch"),
        ("TwoFrame_Only", "twoframe"),
    )

    for label, mode in ablation_modes:
        t_ab = time.perf_counter()
        e1_tr_m = _apply_e1_ablation(e1_tr, mode)
        e1_va_m = _apply_e1_ablation(e1_va, mode)
        e1_s2_m = _apply_e1_ablation(e1_s2, mode)
        e1_s5_m = _apply_e1_ablation(e1_s5, mode)
        e2_tr_m = _apply_e2_ablation(e2_tr, mode)
        e2_va_m = _apply_e2_ablation(e2_va, mode)
        e2_s2_m = _apply_e2_ablation(e2_s2, mode)

        tr1_m_gpu = _to_gpu(e1_tr_m, tr1_keys, device)
        va1_m_gpu = _to_gpu(e1_va_m, ev1_keys, device)
        s2_1_m_gpu = _to_gpu(e1_s2_m, ev1_keys, device)
        s5_1_m_gpu = _to_gpu(e1_s5_m, ev1_keys, device)
        tr2_m_gpu = _to_gpu(e2_tr_m, e2_keys, device)
        va2_m_gpu = _to_gpu(e2_va_m, e2_keys, device)
        s2_2_m_gpu = _to_gpu(e2_s2_m, e2_keys, device)

        e1_s2_seeds, e1_s5_seeds, e2_s2_seeds = [], [], []
        for s in SEEDS:
            bm = train_joint_visphys(
                tr1_m_gpu, va1_m_gpu, e1_va_m["y_diag"],
                tr2_m_gpu, va2_m_gpu, e2_va_m["chain_success"],
                device=device, seed=s, mode=mode, epochs=55,
            )
            p_s2, _ = _predict_vpost_gpu(bm["model_vpost"], s2_1_m_gpu, bm["temp_vpost"])
            sf_s2 = _predict_vpost_suff_gpu(bm["model_vpost"], s2_1_m_gpu)
            e1_s2_seeds.append(evaluate_vpost_predictions(
                p_s2, e1_s2_m["y_diag"], e1_s2_m["pair_id"].tolist(), sf_s2,
            ))

            p_s5, _ = _predict_vpost_gpu(bm["model_vpost"], s5_1_m_gpu, bm["temp_vpost"])
            sf_s5 = _predict_vpost_suff_gpu(bm["model_vpost"], s5_1_m_gpu)
            e1_s5_seeds.append(evaluate_vpost_predictions(
                p_s5, e1_s5_m["y_diag"], e1_s5_m["pair_id"].tolist(), sf_s5,
            ))

            p_e2, _, bn_e2 = _predict_vpre_gpu(bm["model_vpre"], s2_2_m_gpu, bm["temp_vpre"])
            e2_met, _ = evaluate_vpre_predictions(
                p_e2, e2_s2_m["chain_success"], e2_s2_m["chain_bottleneck"], bn_e2, bm["tau_vpre"],
            )
            e2_s2_seeds.append(e2_met)

        e5_out[label] = {
            "E1_S2_geom": _aggregate_seed_metrics(e1_s2_seeds),
            "E1_S5_sensor": _aggregate_seed_metrics(e1_s5_seeds),
            "E2_S2_geom": _aggregate_seed_metrics(e2_s2_seeds),
        }
        print(
            f"  [E5] {label:32s}: E1_S2 F1={e5_out[label]['E1_S2_geom']['macro_f1']} | "
            f"E1_S5 F1={e5_out[label]['E1_S5_sensor']['macro_f1']} | "
            f"E2_S2 exec={e5_out[label]['E2_S2_geom']['top1_executed_success']} ({time.perf_counter() - t_ab:.1f}s)",
            flush=True,
        )
        del tr1_m_gpu, va1_m_gpu, s2_1_m_gpu, s5_1_m_gpu, tr2_m_gpu, va2_m_gpu, s2_2_m_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_e5 = {
        "wall_sec_total": round(time.perf_counter() - t0, 2),
        "ablations": e5_out,
    }
    (RES_DIR / "stage2b_e5_ablations.json").write_text(json.dumps(final_e5, indent=2), encoding="utf-8")
    print(f"[Stage 2B E5-Only] Saved results/stage2b_e5_ablations.json in {final_e5['wall_sec_total']}s", flush=True)


if __name__ == "__main__":
    main()
