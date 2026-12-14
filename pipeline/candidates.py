"""Phases 2-3: turn raw detections into a scored, de-duplicated candidate list.

Steps
1. Load every per-raster detection file (liberal detector output).
2. Hard gates (physically motivated, same everywhere): object must be wreck-sized,
   not at a data edge, and not one of a dense crowd of similar objects (rock/boulders).
3. Label detections that coincide with INFOMAR known wrecks (positives).
4. Score: gradient-boosted trees on the tabular measurements, positives = known
   wrecks, negatives = everything else. Scores are OUT-OF-FOLD with whole survey
   legs held out (spatial cross-validation), so a wreck never scores itself.
   This is a ranking aid on interpretable features, not an image model.
5. Report recall vs detections per km2, per resolution tier.
6. Merge duplicates across overlapping rasters (keep the finest resolution).
7. Exclusions: drop detections at INFOMAR known wrecks and at NMS records that
   already have a precise position; flag UK-waters detections (outside Irish EEZ).

Outputs (all git-ignored; coordinates are sensitive):
  data/processed/detections_scored.parquet   every gated detection with score
  outputs/phase3/candidates.parquet / .csv   new candidates, ranked
  outputs/phase2/*.png, recall tables
"""
from __future__ import annotations

import glob
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
O2, O3 = ROOT / "outputs/phase2", ROOT / "outputs/phase3"
TIER_RANK = {"1m": 0, "2m": 1, "5m": 2, "10m": 3}
FEATURES = ["length_m", "width_m", "elong", "fill", "area_m2", "height_max", "height_p90", "height_mean", "noise", "snr",
            "depth_m", "nan_frac", "n_neigh", "scour_m", "ring_slope", "ring_rough", "obj_slope_max", "n_px", "res_m",
            "reg_n", "grain_R", "grain_align"]
TO_UTM = Transformer.from_crs(4326, 32629, always_xy=True)

# Hard gates. Wide on purpose; the score does the fine ranking.
MIN_PX = {"1m": 12, "2m": 6, "5m": 3, "10m": 3}
GATES = dict(min_len=8.0, max_len=320.0, max_wid=90.0, max_nan=0.30, max_neigh=25, min_snr=4.0, min_h=0.4)


def load_detections() -> pd.DataFrame:
    d = pd.concat((pd.read_parquet(f) for f in glob.glob(str(PROC / "detections/*.parquet"))), ignore_index=True)
    d = d[d.tier.isin(TIER_RANK)].copy()
    d["snr"] = d.height_max / d.noise
    d["res_m"] = (d.res_x + d.res_y) / 2
    d["X"], d["Y"] = TO_UTM.transform(d.lon.values, d.lat.values)  # one common metric CRS for distances
    return d


def gate(d: pd.DataFrame) -> pd.Series:
    g = GATES
    return ((d.length_m >= np.maximum(g["min_len"], 2 * d.res_m)) & (d.length_m <= g["max_len"]) & (d.width_m <= g["max_wid"])
            & (d.nan_frac <= g["max_nan"]) & (d.n_neigh <= g["max_neigh"]) & (d.snr >= g["min_snr"])
            & (d.height_max >= g["min_h"]) & (d.n_px >= d.tier.map(MIN_PX))
            & (d.depth_m >= 0.0))  # above chart datum = land / drying rock in lidar and inshore grids


def regional_grain(d: pd.DataFrame, cell: float = 1000.0, half: int = 3) -> pd.DataFrame:
    """Regional context within ~3.5 km of each object, from all strong elongated objects around it.

    Bedrock ridges, drumlins and sand ridges come in swarms that share one compass direction (the
    local "grain"); wrecks lie at random headings and are rare. For each object:
      reg_n       number of other strong elongated objects nearby
      grain_R     0..1, how strongly those neighbours share one direction (axial mean resultant length)
      grain_align -1..1, +1 if this object is parallel to that shared direction
    Computed on a 1 km grid with a 7x7 cell box sum, so it costs almost nothing.
    """
    from scipy import ndimage as ndi
    strong = ((d.snr >= 6) & (d.elong >= 1.5) & (d.length_m >= 15) & d.orient_deg.notna()).values
    th = np.radians(2 * d.orient_deg.fillna(0).values)  # doubled angle: a hull at 10 and 190 degrees is the same axis
    ix = ((d.X.values - d.X.min()) // cell).astype(int); iy = ((d.Y.values - d.Y.min()) // cell).astype(int)
    shape = (iy.max() + 1, ix.max() + 1)
    grids = []
    for wgt in (strong.astype(float), strong * np.cos(th), strong * np.sin(th)):
        g = np.zeros(shape, "float32"); np.add.at(g, (iy, ix), wgt)
        grids.append(ndi.uniform_filter(g, 2 * half + 1, mode="constant") * (2 * half + 1) ** 2)
    n = grids[0][iy, ix] - strong; c = grids[1][iy, ix] - strong * np.cos(th); sn = grids[2][iy, ix] - strong * np.sin(th)
    R = np.where(n >= 3, np.hypot(c, sn) / np.maximum(n, 1), 0.0)
    mean2 = np.arctan2(sn, c)
    return pd.DataFrame(dict(reg_n=np.round(n), grain_R=R, grain_align=np.where(n >= 3, R * np.cos(th - mean2), 0.0)), index=d.index)


def load_ukho() -> pd.DataFrame:
    """UKHO wrecks & obstructions (public copy). 'live' = a charted wreck not marked dead / lifted / doubtful."""
    u = pd.read_parquet(PROC / "ukho.parquet")
    st = u.status.fillna("")
    u["live_wreck"] = u.wreck_cate.notna() & ~st.str.contains("dead|lifted|doubtful", case=False)
    L = u[["length_n", "sonar_leng_n"]].max(axis=1)
    u["match_r"] = np.clip(0.6 * L.fillna(125), 50, 150)
    return u


def load_known() -> gpd.GeoDataFrame:
    w = gpd.read_file(ROOT / "data/raw/infomar_wrecks/shp/IE_GSI_MI_Shipwrecks_IE_Waters_WGS84_LAT.shp").drop_duplicates("gsi_ref")
    w["is_positive"] = w.comments.isin(["Wreck", "Wreck - part of"])
    w["X"], w["Y"] = TO_UTM.transform(w.geometry.x.values, w.geometry.y.values)
    w["match_r"] = np.clip(0.6 * w.wrecklen_m, 50, 150)  # catalogued positions are approximate; scale with wreck size
    return w.reset_index(drop=True)


def match_known(d: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """Flag detections lying within match_r of a known wreck; record which wreck."""
    tree = cKDTree(d[["X", "Y"]].values)
    d["known_ref"] = -1
    d["known_dist"] = np.nan
    ref = d.known_ref.values.copy(); dist = d.known_dist.values.copy()
    for r in w.itertuples():
        for i in tree.query_ball_point([r.X, r.Y], r.match_r):
            dd = np.hypot(d.X.values[i] - r.X, d.Y.values[i] - r.Y)
            if ref[i] == -1 or dd < dist[i]:
                ref[i], dist[i] = r.gsi_ref, dd
    d["known_ref"], d["known_dist"] = ref, dist
    return d


def oof_scores(d: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, pd.Series]:
    X = d[FEATURES].astype("float32").values
    groups = d.survey_id.values
    score = np.zeros(len(d), "float32")
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=20,
                                           l2_regularization=1.0, class_weight="balanced", random_state=0)
        m.fit(X[tr], y[tr])
        score[te] = m.predict_proba(X[te])[:, 1]
    # importance on a subsample with a model fitted on everything (for interpretation only)
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=20,
                                       l2_regularization=1.0, class_weight="balanced", random_state=0).fit(X, y)
    rng = np.random.default_rng(0)
    sub = np.r_[np.where(y == 1)[0], rng.choice(np.where(y == 0)[0], min(40_000, (y == 0).sum()), replace=False)]
    imp = permutation_importance(m, X[sub], y[sub], scoring="average_precision", n_repeats=3, random_state=0)
    return score, pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)


def dedupe(d: pd.DataFrame) -> pd.DataFrame:
    """Greedy merge of the same object seen in overlapping rasters: finest tier wins, then best score."""
    d = d.assign(tr=d.tier.map(TIER_RANK)).sort_values(["tr", "score"], ascending=[True, False]).reset_index(drop=True)
    tree = cKDTree(d[["X", "Y"]].values)
    keep = np.ones(len(d), bool)
    n_seen = np.ones(len(d), int)
    radius = np.clip(0.5 * d.length_m.values, 25, 120)
    for i in range(len(d)):
        if not keep[i]:
            continue
        for j in tree.query_ball_point(d[["X", "Y"]].values[i], radius[i]):
            if j > i and keep[j]:
                keep[j] = False; n_seen[i] += 1
    out = d[keep].drop(columns="tr").copy()
    out["n_rasters_seen"] = n_seen[keep]
    return out


def main() -> None:
    O2.mkdir(parents=True, exist_ok=True); O3.mkdir(parents=True, exist_ok=True)
    raw = load_detections()
    w = load_known()
    log = pd.read_csv(PROC / "detect_log.csv").drop_duplicates("file", keep="last")
    km2 = log.groupby("tier").valid_km2.sum()
    print(f"raw detections: {len(raw):,} over {km2.sum():,.0f} km2 of valid seabed ({(len(raw) / km2.sum()):.1f} per km2)")

    raw = match_known(raw, w)
    d = raw[gate(raw)].copy()
    d = pd.concat([d, regional_grain(d)], axis=1)
    pos_refs = set(w.gsi_ref[w.is_positive])
    uk = load_ukho()
    ut = cKDTree(uk[["X", "Y"]].values)
    ud, uj = ut.query(d[["X", "Y"]].values)
    d["dist_ukho_m"] = ud
    d["ukho_id"] = uk.wreck_id.values[uj]; d["ukho_name"] = uk.name.values[uj]; d["ukho_status"] = uk.status.values[uj]
    d["ukho_pos"] = uk.live_wreck.values[uj] & (ud <= uk.match_r.values[uj])
    print(f"detections on a live UKHO-charted wreck: {int(d.ukho_pos.sum())} "
          f"({int((d.ukho_pos & ~d.known_ref.isin(pos_refs)).sum())} not already INFOMAR positives)")
    y = (d.known_ref.isin(pos_refs) | d.ukho_pos).values.astype(int)
    print(f"after hard gates: {len(d):,} ({len(d) / km2.sum():.2f} per km2); {y.sum()} coincide with known wrecks")
    d["score"], imp = oof_scores(d, y)
    d["is_known_pos"] = y
    d.to_parquet(PROC / "detections_scored.parquet", index=False)
    print("\nfeature importance (permutation, average precision):\n", imp.round(4).head(10).to_string())

    # ---- recall vs density, per tier -------------------------------------------------
    chips = pd.read_csv(PROC / "chips/chips.csv")
    chips = chips[(chips.kind == "bathy") & chips.is_positive & chips.tier.isin(TIER_RANK)]
    finest = chips.assign(o=chips.tier.map(TIER_RANK)).sort_values("o").drop_duplicates("gsi_ref").set_index("gsi_ref").tier
    covered = w[w.gsi_ref.isin(finest.index)].assign(tier=lambda x: x.gsi_ref.map(finest))
    best_raw = raw[raw.known_ref >= 0].groupby("known_ref").height_max.max()
    best_gated = d[d.known_ref >= 0].groupby("known_ref").score.max()
    covered["found_raw"] = covered.gsi_ref.isin(best_raw.index)
    covered["best_score"] = covered.gsi_ref.map(best_gated)
    rows = []
    thresholds, strict = {}, {}
    for t in TIER_RANK:
        c = covered[covered.tier == t]
        dt = d[d.tier == t]
        if len(c) < 5:
            continue
        neg = np.sort(dt.score[dt.is_known_pos == 0].values)[::-1]
        for dens in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            k = int(dens * km2[t])
            thr = neg[k] if k < len(neg) else 0.0
            rows.append(dict(tier=t, known_wrecks=len(c), raw_recall=c.found_raw.mean(), gated_recall=c.best_score.notna().mean(),
                             det_per_km2=dens, score_thr=thr, recall=(c.best_score >= thr).mean()))
        thresholds[t] = next(r["score_thr"] for r in rows if r["tier"] == t and r["det_per_km2"] == 0.1)
        strict[t] = next(r["score_thr"] for r in rows if r["tier"] == t and r["det_per_km2"] == 0.02)
    rec = pd.DataFrame(rows)
    piv = rec.pivot(index="tier", columns="det_per_km2", values="recall").reindex([t for t in TIER_RANK if t in rec.tier.values]).round(2)
    head = rec.drop_duplicates("tier").set_index("tier")[["known_wrecks", "raw_recall", "gated_recall"]].round(2)
    print("\nrecall of known wrecks (finest tier covering each):\n", head.join(piv).to_string())
    head.join(piv).to_csv(O2 / "recall_vs_density.csv")
    covered["len_bin"] = pd.cut(covered.wrecklen_m, [0, 20, 40, 80, 400], labels=["<20", "20-40", "40-80", ">80"])
    covered["found_at_0.1"] = covered.best_score.fillna(-1) >= covered.tier.map(thresholds).astype(float)
    print("\nrecall at 0.1 non-wreck detections per km2, by wreck length:\n",
          covered.pivot_table(index="tier", columns="len_bin", values="found_at_0.1", aggfunc="mean", observed=False).round(2).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    colors = {"1m": "#7a4fb5", "2m": "#b3122f", "5m": "#f0703c", "10m": "#3aa76d"}
    for t in piv.index:
        ax[0].plot(piv.columns, piv.loc[t], marker="o", color=colors[t], label=f"{t} (n={int(head.known_wrecks[t])})")
    ax[0].set(xscale="log", ylim=(0, 1), xlabel="other detections per km² (the review workload)", ylabel="recall of known wrecks",
              title="Recall vs false-alarm density (spatial cross-validation)")
    ax[0].legend(frameon=False)
    top = imp.head(10)[::-1]
    ax[1].barh(top.index, top.values, color="#2a78d6"); ax[1].set(title="What the score relies on (permutation importance)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(O2 / "recall_vs_density.png", dpi=130); plt.close(fig)

    # ---- Phase 3: merge, exclude, flag ------------------------------------------------
    m = dedupe(d)
    print(f"\nafter merging duplicates across overlapping rasters: {len(m):,}")
    # INFOMAR known wrecks (all 603 rows, including 'possible'): generous radius
    kt = cKDTree(w[["X", "Y"]].values)
    dist, j = kt.query(m[["X", "Y"]].values)
    m["dist_known_infomar_m"] = dist
    m["excl_known_infomar"] = dist <= np.maximum(w.match_r.values[j], 100)
    # NMS records with a precise position
    nms = pd.read_parquet(PROC / "nms_clean.parquet")
    prec = nms[nms.has_pos & (nms.min_dec >= 3) & ~(nms.n_same_coord >= 3)].copy()
    prec["X"], prec["Y"] = TO_UTM.transform(prec.lon.values, prec.lat.values)
    nt = cKDTree(prec[["X", "Y"]].values)
    dist, j = nt.query(m[["X", "Y"]].values)
    m["dist_nms_precise_m"] = dist
    m["nearest_nms_precise"] = prec.wreck_no.values[j]
    m["excl_nms_precise"] = dist <= 150
    # jurisdiction
    eez = gpd.read_file(ROOT / "data/raw/eez/eez_ie.geojson").geometry.union_all()
    pts = gpd.GeoSeries(gpd.points_from_xy(m.lon, m.lat), crs=4326)
    m["in_irish_eez"] = pts.within(eez).values
    m["tier_thr"] = m.tier.map(thresholds).astype(float)
    m["above_thr"] = m.score >= m.tier_thr
    m["above_strict"] = m.score >= m.tier.map(strict).astype(float)  # 0.02 other detections per km2

    m["excl_ukho"] = m.dist_ukho_m <= 200  # any UKHO record, whatever its status: already charted
    # parallel to a strong regional grain among many similar neighbours = almost certainly geology
    m["geology_flag"] = (m.reg_n >= 8) & (m.grain_R >= 0.5) & (m.grain_align >= 0.4)
    print(f"excluded as UKHO-charted (within 200 m, not already excluded): "
          f"{int((m.excl_ukho & ~m.excl_known_infomar & ~m.excl_nms_precise).sum()):,}; geology-flagged: {int(m.geology_flag.sum()):,}")
    m.to_parquet(PROC / "detections_merged.parquet", index=False)
    cand = m[~m.excl_known_infomar & ~m.excl_nms_precise & ~m.excl_ukho].sort_values("score", ascending=False).reset_index(drop=True)
    cand.insert(0, "cand_id", [f"C{i + 1:05d}" for i in range(len(cand))])
    # confidence combines how strongly the object scores with how much the grid can resolve
    cand["confidence"] = np.where(cand.above_strict & cand.tier.isin(["1m", "2m"]), "A: strict, 2 m grid",
                         np.where(cand.above_strict & (cand.tier == "5m"), "B: strict, 5 m grid",
                         np.where(cand.above_strict, "C: strict, 10 m grid",
                         np.where(cand.above_thr, "D: working threshold", "below threshold"))))
    cand.to_parquet(O3 / "candidates_all.parquet", index=False)
    short = cand[cand.above_thr]
    short.to_parquet(O3 / "candidates.parquet", index=False)
    cols = ["cand_id", "confidence", "score", "lat", "lon", "in_irish_eez", "tier", "survey_id", "length_m", "width_m", "orient_deg",
            "height_max", "depth_m", "snr", "scour_m", "n_neigh", "dist_known_infomar_m", "dist_nms_precise_m", "dist_ukho_m", "reg_n", "grain_R", "grain_align", "geology_flag",
            "n_rasters_seen", "file"]
    short[cols].round(5).to_csv(O3 / "candidates.csv", index=False)
    print(f"excluded at INFOMAR known wrecks: {int(m.excl_known_infomar.sum()):,}; at precisely positioned NMS records: "
          f"{int((m.excl_nms_precise & ~m.excl_known_infomar).sum()):,}")
    print(f"remaining detections: {len(cand):,}; above the per-tier threshold (0.1 per km2): {len(short):,}")
    print("\nshortlist by tier and jurisdiction:\n", pd.crosstab(short.tier, short.in_irish_eez.map({True: "Irish EEZ", False: "outside (flag)"})).to_string())
    print("\nshortlist confidence:\n", short.confidence.value_counts().sort_index().to_string())
    print("strict thresholds:", {k: round(float(v), 3) for k, v in strict.items()}, "working:", {k: round(float(v), 3) for k, v in thresholds.items()})
    print("\nshortlist size/depth:\n", short[["length_m", "width_m", "height_max", "depth_m", "score"]].describe().round(1).to_string())
    nm = m[m.excl_nms_precise & ~m.excl_known_infomar & m.above_thr]
    nm.to_parquet(O3 / "detections_at_precise_nms_records.parquet", index=False)
    print(f"\ndetections confirming a precisely positioned NMS record not in the INFOMAR wreck list: {len(nm)} "
          f"({nm.nearest_nms_precise.nunique()} distinct NMS records)")


if __name__ == "__main__":
    main()
