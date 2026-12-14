"""Phases 2-3: baseline wreck detector, run over every downloaded bathymetry raster.

Idea (no ML): a wreck is a compact object standing proud of the local seabed.
Per tile:
  1. LRM = bathymetry - Gaussian-smoothed bathymetry (sigma 40 m).
  2. Local noise = robust sigma (MAD) of the LRM in ~200 m blocks. Sand waves and
     rock raise the noise, which raises the threshold there automatically.
  3. Hysteresis threshold: seed where LRM >= max(H_MIN, K * noise); grow the
     object outwards to half that level so its full extent is measured.
  4. Connected components -> one row of measurements per object.
This stage is deliberately LIBERAL (low thresholds). It writes every plausible
object with its features; `tune.py` then chooses per-tier cut-offs against the
known wrecks, so thresholds can be changed without re-reading any raster.

Resumable and parallel: one output file per raster in data/processed/detections/;
finished rasters are skipped on restart.

Usage: python src/detect.py [--workers 8] [--only SURVEY_ID ...]
"""
from __future__ import annotations

import argparse
import math
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.filters import apply_hysteresis_threshold

import terrain

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/detections"

SIGMA_M = 40.0        # LRM smoothing scale
H_MIN = 0.4           # minimum seed height above local seabed (m)
K_NOISE = 4.0         # seed must also exceed K x local noise
NOISE_BLOCK_M = 200.0
NOISE_FLOOR = 0.03    # m; multibeam vertical noise is never truly zero
PAD_M = 260.0         # tile overlap: > largest wreck + filter support
CORE_PX = 2048
MAX_LEN_M, MAX_AREA_M2 = 450.0, 30_000.0
NEIGH_R_M = 250.0


def tier_of(res_m: float) -> str:
    return "1m" if res_m <= 1.5 else "2m" if res_m <= 3 else "5m" if res_m <= 7.5 else "10m" if res_m <= 15 else "coarse"


def block_noise(L: np.ndarray, block: int) -> np.ndarray:
    """Robust sigma of L per block, bilinearly expanded back to full size."""
    h, w = L.shape
    nby, nbx = max(1, h // block), max(1, w // block)
    ys = np.linspace(0, h, nby + 1).astype(int); xs = np.linspace(0, w, nbx + 1).astype(int)
    g = np.full((nby, nbx), np.nan, "float32")
    for i in range(nby):
        for j in range(nbx):
            v = L[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            v = v[np.isfinite(v)]
            if v.size >= 30:
                g[i, j] = 1.4826 * np.median(np.abs(v - np.median(v)))
    if not np.isfinite(g).any():
        return np.full(L.shape, np.nan, "float32")
    g = np.where(np.isfinite(g), g, np.nanmedian(g))
    out = ndi.zoom(g, (h / nby, w / nbx), order=1, mode="nearest", grid_mode=True)
    return np.maximum(out[:h, :w], NOISE_FLOOR).astype("float32")


def detect_tile(z: np.ndarray, rx: float, ry: float, core: tuple[int, int, int, int]) -> tuple[list[dict], int]:
    """Detect objects in one padded tile. `core` = (row0, row1, col0, col1) of the non-overlap part.
    Returns (objects whose centroid is in the core, number of valid core pixels)."""
    r0, r1, c0, c1 = core
    valid = np.isfinite(z)
    n_valid_core = int(valid[r0:r1, c0:c1].sum())
    if n_valid_core < 200:
        return [], n_valid_core
    L = terrain.lrm(z, rx, ry, SIGMA_M)
    noise = block_noise(L, max(8, int(round(NOISE_BLOCK_M / ((rx + ry) / 2)))))
    thr = np.maximum(H_MIN, K_NOISE * noise)
    ratio = np.where(valid, L / thr, 0.0)
    mask = apply_hysteresis_threshold(ratio, 0.5, 1.0)
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return [], n_valid_core
    slices = ndi.find_objects(lab)
    idx = np.arange(1, n + 1)
    cen = np.array(ndi.center_of_mass(mask, lab, idx))  # (row, col)
    area_px = ndi.sum(mask, lab, idx)
    tree = cKDTree(np.c_[cen[:, 0] * ry, cen[:, 1] * rx])
    n_neigh = np.array([len(v) - 1 for v in tree.query_ball_point(tree.data, NEIGH_R_M)])
    slope = None
    out = []
    px_area = rx * ry
    for k in range(n):
        cy, cx = cen[k]
        if not (r0 <= cy < r1 and c0 <= cx < c1):
            continue
        a_m2 = area_px[k] * px_area
        if area_px[k] < 3 or a_m2 > MAX_AREA_M2:
            continue
        sl = slices[k]
        m = lab[sl] == k + 1
        yy, xx = np.nonzero(m)
        Y, X = (yy - yy.mean()) * ry, (xx - xx.mean()) * rx
        # principal axes of the footprint; length/width = extent along/across the main axis
        if len(yy) >= 3 and (X.std() > 0 or Y.std() > 0):
            cov = np.cov(np.vstack([X, Y]))
            evals, evecs = np.linalg.eigh(cov)
            major = evecs[:, 1]
            a = X * major[0] + Y * major[1]; b = -X * major[1] + Y * major[0]
            pix = (rx + ry) / 2
            length, width = a.max() - a.min() + pix, b.max() - b.min() + pix
            # compass bearing of the long axis (0 = north-south, 90 = east-west); rows increase southward
            orient = (math.degrees(math.atan2(major[0], -major[1])) + 360) % 180
        else:
            length = width = (rx + ry) / 2; orient = np.nan
        if length > MAX_LEN_M:
            continue
        Lobj = L[sl][m]
        # context window: object bbox grown by 40 m
        gy, gx = int(round(40 / ry)), int(round(40 / rx))
        ys = slice(max(sl[0].start - gy, 0), min(sl[0].stop + gy, z.shape[0]))
        xs = slice(max(sl[1].start - gx, 0), min(sl[1].stop + gx, z.shape[1]))
        ctx_valid = valid[ys, xs]
        ctx_L = L[ys, xs]
        other = lab[ys, xs] != k + 1
        if slope is None:
            slope = terrain.slope_deg(z, rx, ry)
        ring = other & ctx_valid
        out.append(dict(
            row=cy, col=cx, area_m2=a_m2, n_px=int(area_px[k]), length_m=length, width_m=width, orient_deg=orient,
            elong=length / max(width, 1e-6), fill=a_m2 / max(length * width, 1e-6),
            height_max=float(Lobj.max()), height_p90=float(np.percentile(Lobj, 90)), height_mean=float(Lobj.mean()),
            noise=float(noise[int(cy), int(cx)]), depth_m=float(-np.nanmedian(z[ys, xs])) if ctx_valid.any() else np.nan,
            nan_frac=float(1 - ctx_valid.mean()), n_neigh=int(n_neigh[k]),
            scour_m=float(-np.nanmin(ctx_L[ring])) if ring.any() else np.nan,
            ring_slope=float(np.nanmedian(slope[ys, xs][ring])) if ring.any() else np.nan,
            ring_rough=float(np.nanstd(ctx_L[ring])) if ring.any() else np.nan,
            obj_slope_max=float(np.nanmax(slope[sl][m])),
        ))
    return out, n_valid_core


def process_raster(rec: dict) -> dict:
    t0 = time.time()
    out_path = OUT / f"{rec['survey_id']}__{Path(rec['file']).stem}.parquet"
    info = dict(file=rec["file"], survey_id=rec["survey_id"], n_det=0, valid_km2=0.0, seconds=0.0, error="")
    try:
        with rasterio.open(ROOT / rec["path"]) as src:
            if rec["geographic"]:
                ds = WarpedVRT(src, crs="EPSG:32629", resolution=float(rec["nominal_res_m"]),
                               src_nodata=src.nodata, resampling=Resampling.bilinear)
                epsg = 32629
            else:
                ds, epsg = src, int(rec["epsg"])
            rx, ry = abs(ds.res[0]), abs(ds.res[1])
            pad = int(math.ceil(PAD_M / min(rx, ry)))
            rows, valid_px = [], 0
            for R in range(0, ds.height, CORE_PX):
                for C in range(0, ds.width, CORE_PX):
                    rr0, cc0 = max(R - pad, 0), max(C - pad, 0)
                    rr1, cc1 = min(R + CORE_PX + pad, ds.height), min(C + CORE_PX + pad, ds.width)
                    z = terrain.clean(ds.read(1, window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0)), src.nodata)
                    core = (R - rr0, min(R + CORE_PX, ds.height) - rr0, C - cc0, min(C + CORE_PX, ds.width) - cc0)
                    if not np.isfinite(z[core[0]:core[1], core[2]:core[3]]).any():
                        continue
                    dets, nv = detect_tile(z, rx, ry, core)
                    valid_px += nv
                    for d in dets:
                        d["row"] += rr0; d["col"] += cc0
                    rows.extend(dets)
            df = pd.DataFrame(rows)
            if len(df):
                xs, ys = rasterio.transform.xy(ds.transform, df.row.values, df.col.values, offset="ul")
                df["x"], df["y"] = np.asarray(xs), np.asarray(ys)
                lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(df.x.values, df.y.values)
                df["lon"], df["lat"] = lon, lat
            for k, v in dict(survey_id=rec["survey_id"], file=rec["file"], epsg=epsg, res_x=rx, res_y=ry,
                             tier=tier_of((rx + ry) / 2)).items():
                df[k] = v
            info.update(n_det=len(df), valid_km2=valid_px * rx * ry / 1e6, tier=tier_of((rx + ry) / 2))
            if rec["geographic"]:
                ds.close()
        tmp = out_path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.rename(out_path)
    except Exception:  # noqa: BLE001
        info["error"] = traceback.format_exc()[-400:]
    info["seconds"] = round(time.time() - t0, 1)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(ROOT / "data/processed/raster_index.csv")
    idx = idx[(idx.kind == "bathy") & (idx[["res_m_x", "res_m_y"]].mean(axis=1) <= 15)]  # coarser grids cannot show wrecks
    if a.only:
        idx = idx[idx.survey_id.isin(a.only)]
    log_path = ROOT / "data/processed/detect_log.csv"
    done = {p.stem for p in OUT.glob("*.parquet")}
    todo = [r for r in idx.sort_values("mb", ascending=False).to_dict("records")
            if f"{r['survey_id']}__{Path(r['file']).stem}" not in done]
    print(f"{len(todo)} rasters to scan, {len(idx) - len(todo)} already done", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process_raster, r) for r in todo]
        for i, f in enumerate(as_completed(futs), 1):
            info = f.result()
            pd.DataFrame([info]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
            if info["error"] or i % 20 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {info['file']} det={info['n_det']} km2={info['valid_km2']:.0f} "
                      f"{info['seconds']}s {info['error'][-200:]} | elapsed {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
