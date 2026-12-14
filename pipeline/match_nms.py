"""Phase 4: rank plausible NMS loss records for each candidate.

For every (candidate, NMS record) pair within reach, four interpretable factors
in 0..1 are multiplied:

  spatial   exp(-d^2 / 2 sigma^2), d = distance from the record's (approximate)
            loss position, sigma = that record's position uncertainty; scaled by
            (2 km / sigma, capped at 1) so that a vague record which "fits
            everywhere" does not outrank a specific one that fits here.
  size      agreement between measured length and the length expected from the
            record: stated length > stated tonnage (L ~ 6.5 * tons^(1/3)) >
            typical range for the vessel class > unknown (neutral 0.5).
  material  how likely the vessel is to stand proud of the seabed today:
            steel/iron/steam/motor 1.0, unknown 0.5, wooden sail 0.25.
  depth     loss circumstances vs water depth: "stranded / ashore / on rocks"
            implies shallow water; "foundered / torpedoed / mined" does not.

Outputs (git-ignored):
  outputs/phase4/match_table.csv        top matches per candidate with reasoning
  outputs/phase4/candidates_ranked.csv  one row per candidate, best match attached
  outputs/phase4/summary_*.csv, summary.png
"""
from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
O3, O4 = ROOT / "outputs/phase3", ROOT / "outputs/phase4"
TO_UTM = Transformer.from_crs(4326, 32629, always_xy=True)
TOP_N = 5
MAX_REACH_KM = 60.0

# typical hull length (m): (low, typical, high) by NMS classification keyword, first match wins
CLASS_LEN = [
    (r"liner", (120, 160, 270)), (r"tanker", (80, 130, 200)), (r"battleship|cruiser", (110, 150, 200)),
    (r"destroyer|frigate|corvette|sloop of war", (60, 90, 120)), (r"submarine|u-?boat", (40, 67, 95)),
    (r"steam trawler|trawler|drifter", (22, 35, 50)), (r"collier|coaster", (35, 55, 90)),
    (r"cargo|merchant|freighter|steamship|steamer|screw|paddle|motor vessel|motor ship", (35, 80, 150)),
    (r"tug|dredger|lightship|pilot", (18, 30, 50)), (r"full-rigged|ship$|sailing ship|east indiaman|man-of-war|warship", (30, 50, 80)),
    (r"barque|bark|barquentine", (28, 45, 75)), (r"brig|brigantine|snow", (20, 28, 40)),
    (r"schooner|ketch|galliot|galley|dandy", (15, 25, 40)), (r"lighter|barge|hulk", (15, 25, 45)),
    (r"sloop|smack|cutter|yawl|lugger|hooker|wherry|yacht|fishing|boat|canoe|currach|punt|skiff", (5, 13, 25)),
]
SHALLOW_RE = re.compile(r"\b(strand(ed|ing)?|ashore|aground|on (the )?rocks?|wrecked on|went on|drove on|driven on|on the bar|"
                        r"beached|on the beach|on the strand|refloated|got off)\b", re.I)
DEEP_RE = re.compile(r"\b(founder(ed)?|torpedo(ed)?|mined|struck a mine|sunk by|scuttled|collision|capsized|went down|sank)\b", re.I)


def region_of(lat: float, lon: float) -> str:
    if lon > -6.6 and lat < 54.2:
        return "Irish Sea (east coast)"
    if lat >= 54.2 and lon > -8.3:
        return "North coast / North Channel"
    if lat < 52.25 and lon > -8.6:
        return "Celtic Sea (south-east / south)"
    if lat < 52.25:
        return "South-west (Cork / Kerry)"
    if lat < 54.0:
        return "West (Clare / Galway / Mayo)"
    return "North-west (Sligo / Donegal)"


def era_of(y: float) -> str:
    if not np.isfinite(y):
        return "unknown date"
    return ("pre-1850" if y < 1850 else "1850-1899" if y < 1900 else "1900-1913" if y < 1914 else "WWI (1914-18)" if y <= 1918
            else "1919-1938" if y < 1939 else "WWII (1939-45)" if y <= 1945 else "post-1945")


def expected_length(n: pd.DataFrame) -> pd.DataFrame:
    lo = np.full(len(n), np.nan); mid = lo.copy(); hi = lo.copy(); src = np.array(["unknown"] * len(n), dtype=object)
    cls = n.classification.fillna("").str.lower().values
    for i, c in enumerate(cls):
        for pat, (a, b, d) in CLASS_LEN:
            if re.search(pat, c):
                lo[i], mid[i], hi[i], src[i] = a, b, d, "class"
                break
    t = n.tons.values
    ok = np.isfinite(t) & (t >= 10) & (t <= 60000)
    Lt = 6.5 * np.cbrt(np.where(ok, t, 1))
    lo[ok], mid[ok], hi[ok] = Lt[ok] * 0.75, Lt[ok], Lt[ok] * 1.3
    src[ok] = "tonnage"
    lt = n.len_m_text.values
    ok = np.isfinite(lt)
    lo[ok], mid[ok], hi[ok] = lt[ok] * 0.85, lt[ok], lt[ok] * 1.15
    src[ok] = "stated length"
    return pd.DataFrame(dict(exp_lo=lo, exp_mid=mid, exp_hi=hi, exp_src=src), index=n.index)


def size_score(L: np.ndarray, lo: np.ndarray, mid: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """1.0 inside [lo, hi]; decays with the log-ratio outside. Measured length can be short
    (broken or part-buried hull) more easily than long, so the low side is more forgiving."""
    s = np.full(L.shape, 0.5)
    k = np.isfinite(mid)
    below = np.log(np.maximum(lo[k] / L[k], 1.0)); above = np.log(np.maximum(L[k] / hi[k], 1.0))
    s[k] = np.exp(-0.5 * (below / 0.5) ** 2) * np.exp(-0.5 * (above / 0.3) ** 2)
    return s


def ukho_unlocated_losses() -> pd.DataFrame:
    """UKHO wreck records whose wreck has NOT been pinned down on the seabed: marked dead (searched for
    and not found at the charted spot) or never detected by a sensor. They are losses with an approximate
    position, and unlike NMS they often carry tonnage and hull dimensions. Recast into the NMS schema."""
    u = pd.read_parquet(ROOT / "data/processed/ukho.parquet")
    st = u.status.fillna("")
    undetected = u.last_senso.isna() | u.last_senso.isin(["None reported", "Reported Sinking", "Reported aground"])
    u = u[u.wreck_cate.notna() & ~st.str.contains("lifted") & (st.str.contains("dead") | undetected)].copy()
    st = u.status.fillna("")
    year = pd.to_numeric(u.date_sunk.astype(str).str.extract(r"((?:1[5-9]|20)\d{2})")[0], errors="coerce")
    txt = (u.type.fillna("") + " " + u.general_co.fillna("") + " " + u.circumstan.fillna("") + " " + u.name.fillna(""))
    precise = u.position_m.fillna("").str.contains("Global Positioning|Differential", case=False)
    return pd.DataFrame(dict(
        name=u.name.fillna("unnamed"), wreck_no="UKHO-" + u.wreck_id.astype(str), classification=u.type.fillna("Unknown"),
        place_of_loss="UKHO charted position (" + st.replace("", "undetected") + ")", year=year,
        description=(u.circumstan.fillna("") + " " + u.general_co.fillna("")).str.slice(0, 600),
        tons=u.tonnage_n, len_m_text=u.length_n,
        steel_like=txt.str.contains(r"steel|iron|\bss\b|steam|motor|\bmv\b|trawler|tanker|submarine|u-?boat|cargo|hms|coaster|collier|tug|drifter", case=False),
        loc_lat=u.lat, loc_lon=u.lon,
        # a 'dead' record means a survey looked at the charted spot and found nothing: the real wreck is elsewhere nearby
        loc_sigma_km=np.where(precise & ~st.str.contains("dead"), 1.0, 4.0), loc_method="UKHO position, wreck not located",
        has_pos=True)).reset_index(drop=True)


def main() -> None:
    O4.mkdir(parents=True, exist_ok=True)
    c = pd.read_parquet(O3 / "candidates.parquet").reset_index(drop=True)
    # Visual review showed that objects in < 3 m of water are mostly shoreline and data-edge artefacts
    # (blocky pixels beside nodata). Dropped here; drying and very shallow wreck sites are therefore out of scope.
    c = c[c.depth_m >= 3.0].reset_index(drop=True)
    # Phase 5 image score, if it has been computed: final detection score = geometric mean of the two
    cnn_path = ROOT / "data/processed/cnn/cnn_scores.parquet"
    c["uid"] = c.file + "|" + c.row.round(1).astype(str) + "|" + c.col.round(1).astype(str)
    if cnn_path.exists():
        c = c.merge(pd.read_parquet(cnn_path).drop_duplicates("uid"), on="uid", how="left")
    else:
        c["cnn"] = np.nan
    c["final_score"] = np.where(c.cnn.notna(), np.sqrt(c.score * c.cnn.fillna(0)), c.score)
    c["shape_score_v1"] = c.final_score
    # Stage 2 classifier (stage2.py), if present, replaces the simple product as the detection score
    s2_path = ROOT / "data/processed/stage2_scores.parquet"
    if s2_path.exists():
        s2 = pd.read_parquet(s2_path, columns=["uid", "stage2", "family_n"]).drop_duplicates("uid")
        c = c.merge(s2, on="uid", how="left")
        c["final_score"] = c.stage2.fillna(c.final_score)
    n = pd.read_parquet(ROOT / "data/processed/nms_located.parquet")
    n = n[n.loc_method != "unlocated"]
    uk = ukho_unlocated_losses()
    print(f"loss records for matching: {len(n):,} NMS + {len(uk):,} UKHO unlocated wrecks")
    n = pd.concat([n, uk], ignore_index=True)
    n = pd.concat([n, expected_length(n)], axis=1)
    n["X"], n["Y"] = TO_UTM.transform(n.loc_lon.values, n.loc_lat.values)
    txt = (n.description.fillna("") + " " + n.place_of_loss.fillna(""))
    n["shallow_loss"] = txt.str.contains(SHALLOW_RE); n["deep_loss"] = txt.str.contains(DEEP_RE)
    wooden_sail = n.classification.fillna("").str.contains(
        r"schooner|brig|barque|bark|sloop|smack|cutter|yawl|lugger|ketch|hooker|sailing|full-rigged|^ship$|snow|galliot|dandy|yacht|boat", case=False)
    n["material"] = np.where(n.steel_like, 1.0, np.where(wooden_sail | (n.year < 1840), 0.25, 0.5))
    n["era"] = n.year.map(era_of)

    tree = cKDTree(n[["X", "Y"]].values)
    reach = np.minimum(3.0 * n.loc_sigma_km.values, MAX_REACH_KM) * 1000
    rows = []
    cX, cY = c.X.values, c.Y.values
    nX, nY, sig = n.X.values, n.Y.values, n.loc_sigma_km.values * 1000
    for i in range(len(c)):
        idx = np.array(tree.query_ball_point([cX[i], cY[i]], MAX_REACH_KM * 1000))
        if not len(idx):
            continue
        d = np.hypot(nX[idx] - cX[i], nY[idx] - cY[i])
        keep = d <= reach[idx]
        idx, d = idx[keep], d[keep]
        if not len(idx):
            continue
        s_sp = np.exp(-0.5 * (d / sig[idx]) ** 2) * np.minimum(1.0, 2000.0 / sig[idx])
        L = np.full(len(idx), c.length_m[i])
        s_sz = size_score(L, n.exp_lo.values[idx], n.exp_mid.values[idx], n.exp_hi.values[idx])
        s_mat = n.material.values[idx]
        depth = c.depth_m[i]
        sh, dp = n.shallow_loss.values[idx], n.deep_loss.values[idx]
        s_dep = np.where(sh & ~dp, np.where(depth <= 20, 1.0, np.where(depth <= 40, 0.5, 0.15)),
                         np.where(dp & ~sh & (depth < 5), 0.6, 1.0))
        tot = s_sp * s_sz * s_mat * s_dep
        order = np.argsort(tot)[::-1][:TOP_N]
        for rank, o in enumerate(order, 1):
            j = idx[o]
            r = n.iloc[j]
            exp = (f"expected {r.exp_lo:.0f}-{r.exp_hi:.0f} m from {r.exp_src}" if np.isfinite(r.exp_mid) else "no size information")
            circ = "stranding-type loss" if sh[o] and not dp[o] else "sinking-type loss" if dp[o] else "circumstances unclear"
            rows.append(dict(
                cand_id=c.cand_id[i], rank=rank, match_score=round(float(tot[o]), 4), wreck_no=r.wreck_no, name=r["name"],
                classification=r.classification, year=r.year, era=r.era, place_of_loss=r.place_of_loss,
                dist_km=round(d[o] / 1000, 2), sigma_km=round(r.loc_sigma_km, 1), loc_method=r.loc_method,
                s_spatial=round(float(s_sp[o]), 3), s_size=round(float(s_sz[o]), 3), s_material=float(s_mat[o]), s_depth=float(s_dep[o]),
                reasoning=(f"{d[o] / 1000:.1f} km from recorded position (±{r.loc_sigma_km:.0f} km, {r.loc_method}); "
                           f"measured {c.length_m[i]:.0f} m long, {exp}; "
                           f"{'steel/steam' if s_mat[o] == 1 else 'wooden sail' if s_mat[o] == 0.25 else 'material unknown'}; "
                           f"{circ}, candidate at {depth:.0f} m depth")))
    m = pd.DataFrame(rows)
    m.to_csv(O4 / "match_table.csv", index=False)
    best = m[m["rank"] == 1].set_index("cand_id")
    out = c.merge(best[["match_score", "wreck_no", "name", "classification", "year", "era", "place_of_loss", "dist_km", "reasoning"]]
                  .add_prefix("best_"), left_on="cand_id", right_index=True, how="left")
    out["n_plausible_records"] = out.cand_id.map(m[m.match_score >= 0.05].groupby("cand_id").size()).fillna(0).astype(int)
    out["region"] = [region_of(a, b) for a, b in zip(out.lat, out.lon)]
    out["jurisdiction"] = np.where(out.in_irish_eez, "Irish EEZ", "outside Irish EEZ (flag)")
    # final ordering: detector confidence first (is it a wreck at all?), then strength of the historical match
    # ---- evidence and artefact flags (added after visual review of the first rankings) ----
    # (a) independent confirmation: how many different survey legs detected an object within 60 m
    allc = pd.read_parquet(ROOT / "data/processed/detections_scored.parquet", columns=["X", "Y", "survey_id"])
    at = cKDTree(allc[["X", "Y"]].values)
    sid = allc.survey_id.values
    out["n_surveys"] = [len(set(sid[j])) for j in at.query_ball_point(out[["X", "Y"]].values, 60.0)]
    # (b) lidar grids: isolated noisy pixels look like small tall objects
    cov = gpd.read_file(ROOT / "data/raw/coverage/shp/IE_GSI_MI_Seabed_Survey_Coverage_IE_Waters_WGS84.shp")
    lidar_ids = set(cov.SURVEY_ID[cov.MBES_SYSTE.fillna("").str.contains("lidar", case=False)]) | {x for x in out.survey_id.unique() if str(x).startswith("Li_")}
    out["lidar_source"] = out.survey_id.isin(lidar_ids)
    # (c) edge of data: share of the 200 m chip that has data (from the CNN chip cache)
    out["chip_valid"] = np.nan
    cache = ROOT / "data/processed/cnn/chips.npy"
    if cache.exists():
        ci = pd.read_parquet(ROOT / "data/processed/cnn/chips_index.parquet")
        vf = np.load(cache, mmap_mode="r")[:, 3].astype("float32").mean(axis=(1, 2))
        out["chip_valid"] = out.uid.map(pd.Series(vf, index=ci.uid.values).groupby(level=0).first())
    out["edge_flag"] = out.chip_valid < 0.9
    out["shallow_flag"] = out.depth_m < 8.0
    penalty = (np.where(out.geology_flag, 0.25, 1.0) * np.where(out.lidar_source, 0.3, 1.0) * np.where(out.edge_flag, 0.4, 1.0)
               * np.where(out.shallow_flag, 0.5, 1.0) * np.where(out.n_surveys >= 2, 1.15, 1.0))
    # objects parallel to a strong regional rock/sand grain are demoted hard (see candidates.regional_grain)
    out["priority"] = out.final_score * (0.6 + 0.4 * np.clip(out.best_match_score.fillna(0) / 0.3, 0, 1)) * penalty
    out = out.sort_values("priority", ascending=False).reset_index(drop=True)
    # same object listed from two overlapping surveys with slightly different positions: keep the best-ranked one
    t2 = cKDTree(out[["X", "Y"]].values)
    keep = np.ones(len(out), bool)
    rad = np.clip(0.75 * out.length_m.values, 60, 150)
    for i in range(len(out)):
        if keep[i]:
            for j in t2.query_ball_point(out[["X", "Y"]].values[i], rad[i]):
                if j > i:
                    keep[j] = False
    print(f"second-stage duplicate merge removed {int((~keep).sum()):,}")
    out = out[keep].reset_index(drop=True)
    out.insert(1, "priority_rank", np.arange(1, len(out) + 1))
    cols = ["cand_id", "priority_rank", "priority", "confidence", "final_score", "score", "cnn", "jurisdiction", "region", "lat", "lon", "tier", "survey_id",
            "length_m", "width_m", "orient_deg", "height_max", "depth_m", "snr", "reg_n", "grain_R", "grain_align", "geology_flag",
            "lidar_source", "edge_flag", "shallow_flag", "n_surveys", "n_plausible_records", "best_match_score", "best_wreck_no",
            "best_name", "best_classification", "best_year", "best_place_of_loss", "best_dist_km", "best_reasoning"]
    out[cols].round(5).to_csv(O4 / "candidates_ranked.csv", index=False)
    out.to_parquet(O4 / "candidates_ranked.parquet", index=False)

    print("candidates by final score:", {t: int((out.final_score >= t).sum()) for t in (0.5, 0.7, 0.8, 0.9)})
    top = out[out.final_score >= 0.8]
    print("final score >= 0.8 by grid:", top.tier.value_counts().to_dict(), "| in Irish EEZ:", int(top.in_irish_eez.sum()),
          "| with NMS match >= 0.2:", int((top.best_match_score >= 0.2).sum()))
    print(f"candidates: {len(c):,}; with at least one NMS record in reach: {m.cand_id.nunique():,}; "
          f"with a match score >= 0.05: {(out.best_match_score >= 0.05).sum():,}; >= 0.2: {(out.best_match_score >= 0.2).sum():,}")
    reg = out.groupby(["jurisdiction", "region"]).agg(candidates=("cand_id", "size"), strict_A_B_C=("confidence", lambda s: s.str[0].isin(list("ABC")).sum()),
                                                      strict_2m=("confidence", lambda s: s.str.startswith("A").sum()),
                                                      strong_match=("best_match_score", lambda s: (s >= 0.2).sum()),
                                                      median_len_m=("length_m", "median"), median_depth_m=("depth_m", "median")).round(0)
    era = out[out.best_match_score >= 0.05].groupby("best_era").agg(candidates=("cand_id", "size"),
                                                                     median_len_m=("length_m", "median")).round(0)
    reg.to_csv(O4 / "summary_by_region.csv"); era.to_csv(O4 / "summary_by_era.csv")
    print("\nby region:\n", reg.to_string()); print("\nby era of best match (score >= 0.05):\n", era.to_string())

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    r2 = out.groupby("region").size().sort_values()
    ax[0].barh(r2.index, r2.values, color="#2a78d6"); ax[0].set(title="Candidates by region", xlabel="candidates")
    order = ["pre-1850", "1850-1899", "1900-1913", "WWI (1914-18)", "1919-1938", "WWII (1939-45)", "post-1945", "unknown date"]
    e2 = era.candidates.reindex(order).fillna(0)
    ax[1].bar(range(len(e2)), e2.values, color="#2a78d6"); ax[1].set_xticks(range(len(e2))); ax[1].set_xticklabels(order, rotation=30, ha="right")
    ax[1].set(title="Era of best-matching NMS record", ylabel="candidates")
    ax[2].hist(out.length_m, bins=np.arange(0, 330, 10), color="#2a78d6"); ax[2].set(title="Measured candidate length", xlabel="m", ylabel="candidates")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(O4 / "summary.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
