"""Fast (~25s) diversity & physics sanity check for Stage 2B Track B (E2) hard scenes."""

from __future__ import annotations

import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visphys.env.hard_scenes import HARD_SUBFAMILIES, evaluate_scene_all_chains, sample_hard_scene
from visphys.types import SKILL_CHAINS


def _eval_one(args: tuple[str, int, str, int]) -> tuple[str, list[float], list[int]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    split, idx, sf, seed = args
    rng = np.random.default_rng(seed)
    cfg, open_q = sample_hard_scene(f"{split}_chk_{idx}", split, sf, rng)
    _, succ, bneck = evaluate_scene_all_chains(cfg, open_q)
    return sf, succ.tolist(), bneck.tolist()


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(777)
    tasks = []
    for split in ("S0_train", "S2_geom"):
        for r in range(2):
            for idx, sf in enumerate(HARD_SUBFAMILIES):
                tasks.append((split, r * len(HARD_SUBFAMILIES) + idx, sf, int(rng.integers(0, 2**31 - 1))))

    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_eval_one, tasks))

    succ_mat = np.array([r[1] for r in results])
    bneck_mat = np.array([r[2] for r in results])
    print(f"Evaluated {len(results)} scenes x 4 chains in {time.perf_counter() - t0:.1f}s")
    for ci, cname in enumerate(SKILL_CHAINS):
        b_cnt = Counter(int(b) for b in bneck_mat[:, ci])
        print(f"  {cname:22s}: succ={succ_mat[:, ci].mean():.3f} | bottlenecks(0g,1i,2c,3ok)={dict(sorted(b_cnt.items()))}")

    all_succ = float(np.mean(np.all(succ_mat > 0.5, axis=1)))
    all_fail = float(np.mean(np.all(succ_mat < 0.5, axis=1)))
    non_direct_win = float(np.mean((succ_mat[:, 0] < 0.5) & (np.max(succ_mat[:, 1:], axis=1) > 0.5)))
    print(f"  All-Succeed={all_succ:.3f}, All-Fail={all_fail:.3f}, Non-Direct-Only-Win={non_direct_win:.3f}")
    print("\n  Per sub-family chain success rates:")
    for sf in HARD_SUBFAMILIES:
        rows = [r[1] for r in results if r[0] == sf]
        m = np.mean(rows, axis=0)
        print(f"    {sf:28s}: {[round(float(x), 2) for x in m]}")


if __name__ == "__main__":
    main()
