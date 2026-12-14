"""Stage 2 classifier: is a shortlisted object a wreck or seabed?

Stage 1 (candidates.py) scores every object from coarse measurements. That is
enough to discard 97% of seabed, but among the survivors it confuses hulls
with smooth mounds, rock knobs and boulder groups. Stage 2 looks harder at
only the ~17,000 objects that have an image chip, adding three kinds of evidence:

A. Hull-shape descriptors measured on the chip (200 m, 3.1 m/pixel):
   outline regularity (solidity, rectangularity, compactness), edge steepness,
   mirror symmetry about the long and short axes, how rugged the top is,
   how flat/empty the surrounding seabed is, scour around the object, and
   whether the background has a directional texture (sand waves, bedding).
B. "Family size": how many other strong objects within 3 km have a similar
   length and height. Geology comes in families; a wreck is a one-off.
C. The stage 1 score and the CNN score (both out-of-fold).

Model: gradient-boosted trees, 5-fold cross-validation with whole survey legs
held out. Negatives are "unlabelled", and some are real wrecks, so a second
round drops the top-scoring 1.5% of negatives and anything Claude's visual
review called a likely/possible wreck (positive-unlabelled cleaning), and adds
reviewed "natural" objects as known negatives.

Outputs: data/processed/stage2_scores.parquet (uid, stage2, chip features),
         data/processed/stage2_thresholds.json, outputs/phase5/stage2_eval.txt
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops
from skimage.transform import rotate
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from candidates import FEATURES as S1_FEATURES

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
PX = 200.0 / 64  # metres per chip pixel


def chip_features(ch: np.ndarray) -> dict:
    L = ch[0].astype("float32") * 3.0   # local relief, m (clipped to +/-6)
    S = ch[1].astype("float32") * 30.0  # slope, degrees
    V = ch[3] > 0.5
    n = L.shape[0]
    yy, xx = np.mgrid[:n, :n]
    rc = np.hypot(yy - n / 2 + 0.5, xx - n / 2 + 0.5) * PX
    out = dict.fromkeys(CHIP_FEATURES, np.nan)
    core = L[(rc <= 30) & V]
    if core.size == 0:
        return out
    peak = float(core.max())
    thr = max(0.3, 0.35 * peak)
    lab = label((L > thr) & V, connectivity=2)
    if lab.max() == 0:
        return out
    # the object = component closest to the chip centre
    ids = np.unique(lab[(rc <= 30) & (lab > 0)])
    if len(ids) == 0:
        return out
    k = min(ids, key=lambda i: rc[lab == i].min())
    m = lab == k
    rp = regionprops(m.astype(int), intensity_image=L)[0]
    area = m.sum()
    edge = m & ~ndi.binary_erosion(m)
    grown = ndi.binary_dilation(m, iterations=6)       # ~19 m halo
    ring = grown & ~m & V
    bg = ~ndi.binary_dilation(m, iterations=3) & V
    inside = L[m]
    # mirror symmetry: rotate so the long axis is horizontal, compare with its flips
    ang = np.degrees(rp.orientation)
    cy, cx = rp.centroid
    sh = ndi.shift(np.where(m, L, 0.0), (n / 2 - cy, n / 2 - cx), order=1)
    rot = rotate(sh, -ang + 90, order=1, preserve_range=True)

    def sym(a, b):
        d = np.abs(a).sum() + np.abs(b).sum()
        return float(1 - np.abs(a - b).sum() / d) if d > 0 else np.nan
    lap = np.abs(ndi.laplace(L))
    gy, gx = np.gradient(np.where(V, L, 0.0))
    # structure tensor coherence of the background: 1 = one dominant direction (sand waves, bedding), 0 = isotropic
    Jxx, Jyy, Jxy = (gx * gx)[bg].mean() if bg.any() else 0, (gy * gy)[bg].mean() if bg.any() else 0, (gx * gy)[bg].mean() if bg.any() else 0
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-9)
    other = (lab > 0) & (lab != k)
    out.update(
        c_area_m2=area * PX * PX, c_major_m=rp.major_axis_length * PX, c_minor_m=max(rp.minor_axis_length, 1) * PX,
        c_aspect=rp.major_axis_length / max(rp.minor_axis_length, 1.0), c_solidity=rp.solidity, c_extent=rp.extent,
        c_compact=4 * np.pi * area / max(rp.perimeter, 1.0) ** 2,
        c_rect=area / max(rp.major_axis_length * max(rp.minor_axis_length, 1.0), 1.0),
        c_edge_slope=float(S[edge].mean()), c_edge_slope_p90=float(np.percentile(S[edge], 90)),
        c_top_rough=float(inside.std() / max(inside.mean(), 1e-3)), c_top_flat=float((inside > 0.7 * inside.max()).mean()),
        c_lap_in=float(lap[m].mean()), c_lap_ratio=float(lap[m].mean() / max(lap[bg].mean() if bg.any() else 1e-3, 1e-3)),
        c_sym_long=sym(rot, rot[::-1, :]), c_sym_short=sym(rot, rot[:, ::-1]),
        c_scour=float(-L[ring].min()) if ring.any() else np.nan, c_ring_mean=float(L[ring].mean()) if ring.any() else np.nan,
        c_bg_sigma=float(1.4826 * np.median(np.abs(L[bg] - np.median(L[bg])))) if bg.any() else np.nan,
        c_bg_p95=float(np.percentile(np.abs(L[bg]), 95)) if bg.any() else np.nan,
        c_bg_slope=float(np.median(S[bg])) if bg.any() else np.nan, c_bg_coh=float(coh),
        c_n_other=int(label(other, connectivity=2).max()), c_other_area=float(other.sum() / max(area, 1)),
        c_peak=peak, c_center_off_m=float(np.hypot(cy - n / 2, cx - n / 2) * PX), c_valid=float(V.mean()),
        c_edge_contrast=float(L[edge].mean() / max(peak, 1e-3)))
    return out


CHIP_FEATURES = ["c_area_m2", "c_major_m", "c_minor_m", "c_aspect", "c_solidity", "c_extent", "c_compact", "c_rect", "c_edge_slope",
                 "c_edge_slope_p90", "c_top_rough", "c_top_flat", "c_lap_in", "c_lap_ratio", "c_sym_long", "c_sym_short", "c_scour",
                 "c_ring_mean", "c_bg_sigma", "c_bg_p95", "c_bg_slope", "c_bg_coh", "c_n_other", "c_other_area", "c_peak",
                 "c_center_off_m", "c_valid", "c_edge_contrast"]


def family_size(rows: pd.DataFrame, allg: pd.DataFrame, r: float = 3000.0) -> np.ndarray:
    s = allg[(allg.snr >= 6) & (allg.length_m >= 12)]
    tree = cKDTree(s[["X", "Y"]].values)
    lL, lH = np.log(s.length_m.values), np.log(s.height_max.values)
    out = np.zeros(len(rows), "float32")
    nb = tree.query_ball_point(rows[["X", "Y"]].values, r, workers=-1)
    rl, rh = np.log(rows.length_m.values), np.log(rows.height_max.values)
    for i, j in enumerate(nb):
        j = np.asarray(j)
        if j.size:
            out[i] = ((np.abs(lL[j] - rl[i]) < 0.35) & (np.abs(lH[j] - rh[i]) < 0.5)).sum() - 1  # minus itself
    return np.maximum(out, 0)


def fit_oof(X, y, groups, train_mask, seed=0):
    """Out-of-fold scores for training rows; fold-model mean for all other rows."""
    tr = np.where(train_mask)[0]
    score = np.zeros(len(X), "float32"); cnt = np.zeros(len(X), "float32")
    models = []
    for a, b in GroupKFold(5).split(tr, y[tr], groups[tr]):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=16, min_samples_leaf=15,
                                           l2_regularization=2.0, class_weight="balanced", random_state=seed)
        m.fit(X[tr[a]], y[tr[a]])
        models.append(m)
        tgt = np.setdiff1d(np.r_[tr[b], np.where(~train_mask)[0]], tr[a])
        score[tgt] += m.predict_proba(X[tgt])[:, 1]; cnt[tgt] += 1
    return score / np.maximum(cnt, 1), models


def report(name, y, s):
    def rec(frac):
        return float((s[y == 1] > np.quantile(s[y == 0], 1 - frac)).mean())
    return f"{name:34s} {average_precision_score(y, s):8.3f} {rec(0.005):10.2f} {rec(0.01):10.2f} {rec(0.05):10.2f}"


def main() -> None:
    m = pd.read_parquet(PROC / "detections_merged.parquet")
    m["uid"] = m.file + "|" + m.row.round(1).astype(str) + "|" + m.col.round(1).astype(str)
    ci = pd.read_parquet(PROC / "cnn/chips_index.parquet")
    X4 = np.load(PROC / "cnn/chips.npy", mmap_mode="r")
    d = ci.merge(m.drop_duplicates("uid"), on="uid", how="left").merge(pd.read_parquet(PROC / "cnn/cnn_scores.parquet").drop_duplicates("uid"), on="uid", how="left")
    assert len(d) == len(ci)
    cf = pd.DataFrame([chip_features(np.asarray(X4[i])) for i in range(len(d))])
    d = pd.concat([d.reset_index(drop=True), cf], axis=1)
    d["family_n"] = family_size(d, pd.read_parquet(PROC / "detections_scored.parquet", columns=["X", "Y", "snr", "length_m", "height_max"]))
    feats = S1_FEATURES + CHIP_FEATURES + ["family_n", "score", "cnn"]
    X = d[feats].astype("float32").values
    y = d.is_known_pos.values.astype(int)
    groups = d.survey_id.values
    excl = (d.excl_known_infomar | d.excl_nms_precise | d.excl_ukho).values
    # same training population as the CNN: all positives + the 7,000 sampled negatives (those with an OOF cnn from training)
    rng = np.random.default_rng(0)
    neg_pool = np.where((y == 0) & ~excl)[0]
    train = np.zeros(len(d), bool); train[y == 1] = True
    train[rng.choice(neg_pool, min(9000, len(neg_pool)), replace=False)] = True

    # visual review labels (by position)
    d["review"] = ""
    vp = PROC / "review_verdicts.csv"
    if vp.exists():
        v = pd.read_csv(vp)
        t = cKDTree(np.c_[v.lat.values * 111_000, v.lon.values * 68_000])
        dist, j = t.query(np.c_[d.lat.values * 111_000, d.lon.values * 68_000])
        d.loc[dist < 30, "review"] = v.review.values[j[dist < 30]]
    rv = d.review.values
    wreckish = np.isin(rv, ["likely wreck", "possible wreck"]); natural = rv == "looks natural / unclear"

    lines = [f"stage 2 training set: {int(y[train].sum())} positives, {int((y[train] == 0).sum())} unlabelled negatives; spatial 5-fold CV",
             f"{'model':34s} {'avg prec':>8s} {'rec@0.5%':>10s} {'rec@1%':>10s} {'rec@5%':>10s}"]
    # round 1: review labels NOT used, and reviewed rows held out of training so the review set is a fair test
    tr1 = train & ~wreckish & ~natural
    s1, _ = fit_oof(X, y, groups, tr1)
    yt = y[tr1]
    lines += [report("stage 1 score", yt, d.score.values[tr1]), report("stage 1 x CNN (previous final)", yt, np.sqrt(d.score.values[tr1] * d.cnn.fillna(0).values[tr1])),
              report("stage 2, round 1", yt, s1[tr1])]
    rev = wreckish | natural
    if rev.sum() > 30:
        old = np.sqrt(d.score.values * d.cnn.fillna(0).values)
        lines.append(f"\nreviewed set ({int(wreckish.sum())} likely/possible vs {int(natural.sum())} natural), none used in training:")
        lines.append(f"  AUC previous final score: {roc_auc_score(wreckish[rev], old[rev]):.3f}    AUC stage 2 round 1: {roc_auc_score(wreckish[rev], s1[rev]):.3f}")
        lk = rv == "likely wreck"
        lines.append(f"  likely-only vs natural:   previous {roc_auc_score(lk[lk | natural], old[lk | natural]):.3f}    stage 2 {roc_auc_score(lk[lk | natural], s1[lk | natural]):.3f}")
    # round 2: positive-unlabelled cleaning + review labels as extra supervision
    cut = np.quantile(s1[tr1 & (y == 0)], 0.985)
    tr2 = train.copy()
    tr2[(y == 0) & (s1 > cut)] = False     # probable unlisted wrecks: do not teach the model they are seabed
    tr2[wreckish] = False
    tr2[natural] = True                    # confirmed-by-eye seabed: keep as hard negatives
    s2, models = fit_oof(X, y, groups, tr2)
    lines.append("")
    lines.append(report("stage 2, round 2 (PU-cleaned)", y[tr2], s2[tr2]))
    imp = permutation_importance(models[0], X[tr2], y[tr2], scoring="average_precision", n_repeats=3, random_state=0)
    top = pd.Series(imp.importances_mean, index=feats).sort_values(ascending=False).head(14)
    lines.append("\nmost useful inputs (permutation importance):\n" + top.round(4).to_string())
    # thresholds expressed as recall of known wrecks (out-of-fold), so they mean the same thing if the model changes
    ps = s2[tr2 & (y == 1)]
    thr = {f"recall_{int(q * 100)}": float(np.quantile(ps, 1 - q)) for q in (0.3, 0.5, 0.7, 0.8)}
    short = d[d.above_thr & ~excl]
    lines.append("\nthresholds (score above which X% of known wrecks fall): " + json.dumps({k: round(v, 3) for k, v in thr.items()}))
    lines.append("shortlist objects above each: " + json.dumps({k: int((s2[short.index] >= v).sum()) for k, v in thr.items()}))
    txt = "\n".join(lines)
    print(txt)
    (ROOT / "outputs/phase5").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/phase5/stage2_eval.txt").write_text(txt + "\n")
    (PROC / "stage2_thresholds.json").write_text(json.dumps(thr))
    d["stage2"] = s2; d["stage2_r1"] = s1
    d[["uid", "stage2", "stage2_r1", "family_n"] + CHIP_FEATURES].to_parquet(PROC / "stage2_scores.parquet", index=False)


if __name__ == "__main__":
    main()
