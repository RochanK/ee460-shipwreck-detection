"""Build the small dataset in data/ from the full pipeline outputs (needs the ~20 GB of INFOMAR data).

You do NOT need to run this to reproduce the results, data/ is already in the repo.

What goes in: one row per detected seabed object = 64x64 chip (200 m across) + measurements + label.
What is left out on purpose: coordinates, file names and survey names, because wreck looting is a real
problem. Survey legs are replaced by shuffled integers so we can still split by region. Any unlabelled
object that looked like a possible new wreck is dropped completely.

Usage: python pipeline/export_dataset.py --source /path/to/full/pipeline
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_NEG = 7000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="folder holding the full pipeline (data/processed, outputs)")
    src = Path(ap.parse_args().source).expanduser()
    proc = src / "data/processed"
    sys.path.insert(0, str(ROOT / "src"))
    from features import GEOMETRY, CONTEXT

    m = pd.read_parquet(proc / "detections_merged.parquet")
    m["uid"] = m.file + "|" + m.row.round(1).astype(str) + "|" + m.col.round(1).astype(str)
    chips_index = pd.read_parquet(proc / "cnn/chips_index.parquet")
    chips = np.load(proc / "cnn/chips.npy", mmap_mode="r")
    d = chips_index.merge(m.drop_duplicates("uid"), on="uid", how="left")
    d = d.merge(pd.read_parquet(proc / "stage2_scores.parquet", columns=["uid", "family_n"]).drop_duplicates("uid"),
                on="uid", how="left")
    d["chip"] = np.arange(len(d))

    # possible new wrecks: the graded candidates, plus anything the image review called likely / possible
    final = pd.read_parquet(src / "outputs/final/candidates_final.parquet")
    sens = final[final.grade.isin(["A1", "A2", "B", "C", "K", "U"])][["lat", "lon"]]
    rev = pd.read_csv(proc / "review_verdicts.csv")
    sens = pd.concat([sens, rev[rev.review.isin(["likely wreck", "possible wreck"])][["lat", "lon"]]])
    from scipy.spatial import cKDTree
    scale = np.array([111_000, 68_000])  # degrees to metres at about 52 N
    dist, _ = cKDTree(sens.values * scale).query(d[["lat", "lon"]].values * scale)
    sensitive = (dist < 60) & (d.is_known_pos.values == 0)

    excluded = d.excl_known_infomar | d.excl_nms_precise | d.excl_ukho
    pos = d[d.is_known_pos == 1]
    pool = d[(d.is_known_pos == 0) & ~excluded]
    print(f"unlabelled pool {len(pool)}, dropped as possible wrecks {int(sensitive[pool.index].sum())}")
    pool = pool[~sensitive[pool.index]]
    hard = pool[pool.above_thr].sample(N_NEG // 2, random_state=0)
    easy = pool[~pool.above_thr]
    easy = easy.sample(min(N_NEG // 2, len(easy)), random_state=0)
    out = pd.concat([pos, hard, easy]).sample(frac=1, random_state=0).reset_index(drop=True)
    out["hard_negative"] = (out.is_known_pos == 0) & out.above_thr

    legs = np.array(out.survey_id.unique().tolist(), dtype=object)
    np.random.default_rng(460).shuffle(legs)
    out["leg"] = out.survey_id.map({s: i for i, s in enumerate(legs)})
    out["label"] = out.is_known_pos.astype(int)
    table = out[["leg", "label", "hard_negative"] + GEOMETRY + CONTEXT].copy()
    table.insert(0, "object_id", [f"OBJ{i:05d}" for i in range(len(table))])
    table.round(4).to_csv(ROOT / "data/objects.csv", index=False)

    # relief is in [-2, 2], slope in [0, 2], shade in [-0.7, 0.3], mask 0/1: 8 bits each is plenty and keeps files small
    X = np.asarray(chips[np.sort(out.chip.values)])[np.argsort(np.argsort(out.chip.values))].astype("float32")
    lo, hi = np.array([-2, 0, -0.7, 0]), np.array([2, 2, 0.3, 1])
    q = np.clip((X - lo[None, :, None, None]) / (hi - lo)[None, :, None, None], 0, 1)
    q = np.round(q * 255).astype("uint8")
    for k, part in enumerate(np.array_split(q, 3)):  # split so every file stays well under GitHub's 100 MB limit
        np.savez_compressed(ROOT / f"data/chips_{k}.npz", chips=part)
    print(table.groupby("label").size().to_dict(), "legs", table.leg.nunique(), "hard", int(table.hard_negative.sum()))


if __name__ == "__main__":
    main()
