"""Phase 1: cut a 200 m x 200 m chip around every INFOMAR known wreck, from
every downloaded bathymetry raster that covers it, plus merged 10 m backscatter.

For each chip we read a larger 600 m window so the local relief model (LRM)
is computed with real surroundings, then crop to the central 200 m.

Per chip we also record simple detectability numbers:
  peak_lrm_m : highest LRM value within 60 m of the catalogued position (wreck height proxy)
  noise_m    : robust sigma of the LRM in the surrounding ring (100-300 m out)
  snr        : peak / noise
Outputs: data/processed/chips/*.npz and data/processed/chips/chips.csv
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

import terrain

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/chips"
CHIP_M, PAD_M = 200.0, 200.0  # chip size; extra margin on each side for the LRM


def tier_of(res_m: float) -> str:
    return "1m" if res_m <= 1.5 else "2m" if res_m <= 3 else "5m" if res_m <= 7.5 else "10m" if res_m <= 15 else "coarse"


def read_window(ds, x: float, y: float, half_m: float, band: int = 1) -> np.ndarray:
    rx, ry = abs(ds.res[0]), abs(ds.res[1])
    col, row = ~ds.transform * (x, y)
    hw, hh = int(round(half_m / rx)), int(round(half_m / ry))
    c0, r0, w, h = int(round(col)) - hw, int(round(row)) - hh, 2 * hw, 2 * hh
    # manual "boundless" read (WarpedVRT does not support it): read the overlap, pad the rest with NaN
    out = np.full((h, w), np.nan, "float32")
    c1, r1, c2, r2 = max(c0, 0), max(r0, 0), min(c0 + w, ds.width), min(r0 + h, ds.height)
    if c2 > c1 and r2 > r1:
        out[r1 - r0:r2 - r0, c1 - c0:c2 - c0] = ds.read(band, window=Window(c1, r1, c2 - c1, r2 - r1))
    return out


def load_wrecks() -> gpd.GeoDataFrame:
    w = gpd.read_file(ROOT / "data/raw/infomar_wrecks/shp/IE_GSI_MI_Shipwrecks_IE_Waters_WGS84_LAT.shp")
    w = w.drop_duplicates("gsi_ref").reset_index(drop=True)
    w["is_positive"] = w.comments.isin(["Wreck", "Wreck - part of"])  # exclude "possible", "rock-like", "dead" rows
    return w


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(ROOT / "data/processed/raster_index.csv")
    w = load_wrecks()
    lon, lat = w.geometry.x.values, w.geometry.y.values
    rows = []
    for r in idx.itertuples():
        hit = np.where((lon >= r.lon_min) & (lon <= r.lon_max) & (lat >= r.lat_min) & (lat <= r.lat_max))[0]
        if not len(hit):
            continue
        with rasterio.open(ROOT / r.path) as src:
            if r.geographic:
                # degrees -> metres: warp on the fly to UTM 29N at the grid's nominal resolution
                res = float(r.nominal_res_m) if r.kind == "bathy" else 10.0
                ds = WarpedVRT(src, crs="EPSG:32629", resolution=res, src_nodata=src.nodata,
                               resampling=Resampling.bilinear if r.kind == "bathy" else Resampling.nearest)
                epsg = 32629
            else:
                ds, epsg = src, int(r.epsg)
            tf = Transformer.from_crs(4326, epsg, always_xy=True)
            rx, ry = abs(ds.res[0]), abs(ds.res[1])
            for i in hit:
                x, y = tf.transform(lon[i], lat[i])
                ref = int(w.gsi_ref[i])
                if r.kind == "backscatter":
                    bs = read_window(ds, x, y, CHIP_M / 2)
                    bs[bs == 0] = np.nan
                    if np.isfinite(bs).mean() < 0.3:
                        continue
                    np.savez_compressed(OUT / f"{ref:04d}__backscatter10m.npz", bs=bs)
                    rows.append(dict(gsi_ref=ref, kind="backscatter", survey_id=r.survey_id, file=r.file, tier="bs10m",
                                     res_x=rx, res_y=ry, valid_frac=float(np.isfinite(bs).mean())))
                    continue
                z = terrain.clean(read_window(ds, x, y, CHIP_M / 2 + PAD_M), src.nodata)
                ny, nx = z.shape
                cy, cx = int(round(CHIP_M / 2 / ry)), int(round(CHIP_M / 2 / rx))
                sl = (slice(ny // 2 - cy, ny // 2 + cy), slice(nx // 2 - cx, nx // 2 + cx))
                valid = float(np.isfinite(z[sl]).mean())
                if valid < 0.5:
                    continue
                L = terrain.lrm(z, rx, ry)
                yy, xx = np.mgrid[:ny, :nx]
                dist = np.hypot((yy - ny / 2) * ry, (xx - nx / 2) * rx)
                core = L[dist <= 60]
                peak = float(np.nanmax(core)) if np.isfinite(core).any() else np.nan
                noise = terrain.robust_sigma(L[(dist >= 100) & (dist <= 300)])
                name = f"{ref:04d}__{Path(r.file).stem}.npz"
                np.savez_compressed(OUT / name, z=z[sl], lrm=L[sl], slope=terrain.slope_deg(z, rx, ry)[sl],
                                    hillshade=terrain.hillshade(z, rx, ry)[sl], res=np.array([rx, ry]))
                rows.append(dict(gsi_ref=ref, kind="bathy", survey_id=r.survey_id, file=r.file, chip=name,
                                 tier=tier_of((rx + ry) / 2), res_x=rx, res_y=ry, valid_frac=valid,
                                 depth_m=float(-np.nanmedian(z[sl])), peak_lrm_m=peak, noise_m=noise,
                                 snr=peak / noise if noise and noise > 0 else np.nan))
            if r.geographic:
                ds.close()
    c = pd.DataFrame(rows)
    c = c.merge(w[["gsi_ref", "wrecklen_m", "wreckwid_m", "h2odepth_m", "vesselname", "vesseltype", "is_positive"]],
                on="gsi_ref", how="left")
    c.to_csv(OUT / "chips.csv", index=False)
    b = c[c.kind == "bathy"]
    print(f"{len(w)} known wrecks; {b.gsi_ref.nunique()} have at least one bathymetry chip; "
          f"{c[c.kind == 'backscatter'].gsi_ref.nunique()} have a backscatter chip; {len(b)} bathymetry chips in total")
    print("wrecks per tier:", b.groupby("tier").gsi_ref.nunique().to_dict())
    best = b.assign(o=b.tier.map({"1m": 0, "2m": 1, "5m": 2, "10m": 3, "coarse": 4})).sort_values("o").drop_duplicates("gsi_ref")
    print("wrecks by FINEST tier:", best.tier.value_counts().to_dict())
    print("no chip at all:", len(w) - b.gsi_ref.nunique())


if __name__ == "__main__":
    main()
