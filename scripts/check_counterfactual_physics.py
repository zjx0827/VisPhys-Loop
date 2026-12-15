"""Fast (~20s) counterfactual physics & metadata-leak sanity check across S0_train and S2_geom."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from visphys.env.counterfactuals import generate_counterfactual_pair
from visphys.eval.integrity_audit import metadata_vector, run_metadata_only_veto_test
from visphys.eval.metrics import evaluate_vpost_predictions
from visphys.types import DIAGNOSTIC_CLASSES

PAIR_TYPES = (
    "P1_endstop_vs_jam",
    "P2_grasp_vs_nudge",
    "P3_target_vs_wrong_part",
    "P4_stable_vs_slip",
    "P5_support_vs_rim_jam",
)


def main() -> None:
    rng_tr = np.random.default_rng(11)
    rng_te = np.random.default_rng(22)

    all_tr_obs, all_tr_y = [], []
    all_te_obs, all_te_y, all_te_pid = [], [], []
    per_type_te = {}

    for ptype in PAIR_TYPES:
        tr_eps = []
        te_eps = []
        for i in range(6):
            tr_eps.extend(generate_counterfactual_pair(ptype, i, "S0_train", rng_tr))
            te_eps.extend(generate_counterfactual_pair(ptype, i, "S2_geom", rng_te))

        a_labels_tr = Counter(ep.gt.diagnostic_label for ep in tr_eps[0::2])
        b_labels_tr = Counter(ep.gt.diagnostic_label for ep in tr_eps[1::2])
        a_labels_te = Counter(ep.gt.diagnostic_label for ep in te_eps[0::2])
        b_labels_te = Counter(ep.gt.diagnostic_label for ep in te_eps[1::2])

        diffs = []
        blk_agree = []
        for ea, eb in zip(te_eps[0::2], te_eps[1::2]):
            ma = metadata_vector(ea.obs_seq)
            mb = metadata_vector(eb.obs_seq)
            diffs.append(np.abs(ma - mb))
            blk_agree.append(ea.obs_seq[-1].controller_status == eb.obs_seq[-1].controller_status)
        mean_diff = np.mean(diffs, axis=0)
        nz = [(int(idx), round(float(val), 4)) for idx, val in enumerate(mean_diff) if val > 1e-3]

        print(f"=== {ptype} ===")
        print(f"  S0_train A: {dict(a_labels_tr)} | B: {dict(b_labels_tr)}")
        print(f"  S2_geom  A: {dict(a_labels_te)} | B: {dict(b_labels_te)}")
        if ptype == "P4_stable_vs_slip":
            held_t1_tr = np.mean([bool(ep.gt.metadata.get("held_t1", False)) for ep in tr_eps[1::2]])
            held_t1_te = np.mean([bool(ep.gt.metadata.get("held_t1", False)) for ep in te_eps[1::2]])
            print(f"  B_slip held_t1: S0={held_t1_tr:.2f}, S2={held_t1_te:.2f}")
        print(f"  is_blocked agreement (S2): {np.mean(blk_agree):.2f}")
        print(f"  mean |meta_A - meta_B| > 1e-3: {nz}")

        tr_obs = [ep.obs_seq for ep in tr_eps]
        tr_y = np.array([DIAGNOSTIC_CLASSES.index(ep.gt.diagnostic_label) for ep in tr_eps], dtype=np.int64)
        te_obs = [ep.obs_seq for ep in te_eps]
        te_y = np.array([DIAGNOSTIC_CLASSES.index(ep.gt.diagnostic_label) for ep in te_eps], dtype=np.int64)
        te_pid = [ep.gt.pair_id or "" for ep in te_eps]

        X_tr_pt = np.stack([metadata_vector(s) for s in tr_obs], axis=0)
        X_te_pt = np.stack([metadata_vector(s) for s in te_obs], axis=0)
        scaler = StandardScaler()
        clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=3, random_state=42)
        clf.fit(scaler.fit_transform(X_tr_pt), tr_y)
        raw_p = clf.predict_proba(scaler.transform(X_te_pt))
        full_p = np.zeros((len(te_obs), len(DIAGNOSTIC_CLASSES)), dtype=np.float32)
        for ci, cls_id in enumerate(clf.classes_):
            full_p[:, int(cls_id)] = raw_p[:, ci]
        pt_m = evaluate_vpost_predictions(full_p, te_y, pair_ids=te_pid)
        print(f"  per-type MetadataOnly S2 metrics: {pt_m}")

        all_tr_obs.extend(tr_obs)
        all_tr_y.extend(tr_y.tolist())
        all_te_obs.extend(te_obs)
        all_te_y.extend(te_y.tolist())
        all_te_pid.extend(te_pid)

    veto_all = run_metadata_only_veto_test(
        all_tr_obs, np.array(all_tr_y, dtype=np.int64),
        all_te_obs, np.array(all_te_y, dtype=np.int64),
        all_te_pid, seed=42,
    )
    print("\n=== OVERALL MetadataOnly Veto (S0_train -> S2_geom) ===")
    print(veto_all)


if __name__ == "__main__":
    main()
