"""Index every downloaded raster: CRS, true pixel size, extent, nodata.

Unlike the Phase 0 inventory (sidecar metadata), this opens the actual files.
Writes data/processed/raster_index.csv (one row per local GeoTIFF).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parents[1]


def horizontal_epsg(crs) -> int | None:
    """EPSG of the horizontal CRS. Many files carry a compound (UTM + LAT depth)
    or Esri-flavoured CRS that rasterio cannot match to a code directly."""
    if crs is None:
        return None
    e = crs.to_epsg()
    if e and e != 5861:  # 5861 is the vertical datum (LAT depth), not a horizontal CRS
        return e
    wkt = crs.to_wkt()
    m = re.search(r"UTM[ _]zone[ _](\d+)N", wkt, re.I)
    if m:
        return 32600 + int(m.group(1))
    if crs.is_geographic and "WGS" in wkt.upper():
        return 4326
    return crs.to_epsg(confidence_threshold=20)


def main() -> None:
    rows = []
    for kind in ("bathy", "backscatter"):
        for p in sorted((ROOT / "data/raw" / kind).rglob("*.tif")):
            with rasterio.open(p) as ds:
                b = ds.bounds
                crs = ds.crs
                row = dict(kind=kind, survey_id=p.parent.name, file=p.name, path=str(p.relative_to(ROOT)),
                           epsg=horizontal_epsg(crs), geographic=bool(crs and crs.is_geographic),
                           res_x=ds.res[0], res_y=ds.res[1], width=ds.width, height=ds.height, bands=ds.count,
                           dtype=ds.dtypes[0], nodata=ds.nodata, xmin=b.left, ymin=b.bottom, xmax=b.right, ymax=b.top,
                           mb=round(p.stat().st_size / 1e6, 1))
                if crs:
                    w = transform_bounds(crs, "EPSG:4326", *b, densify_pts=21)
                    row.update(lon_min=w[0], lat_min=w[1], lon_max=w[2], lat_max=w[3])
                    if crs.is_geographic:  # degrees -> metres at the raster's mid latitude
                        import math
                        latc = (b.bottom + b.top) / 2
                        row["res_m_x"] = ds.res[0] * 111_320 * math.cos(math.radians(latc))
                        row["res_m_y"] = ds.res[1] * 110_574
                    else:
                        row["res_m_x"], row["res_m_y"] = ds.res
                m = re.search(r"_(\d+(?:p\d+)?)m(?:_|\.)", p.name)
                row["nominal_res_m"] = float(m.group(1).replace("p", ".")) if m else None
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data/processed/raster_index.csv", index=False)
    pd.set_option("display.width", 220)
    print(len(df), "rasters")
    print(df.groupby(["kind", "nominal_res_m"]).agg(n=("file", "size"), legs=("survey_id", "nunique"), GB=("mb", lambda s: round(s.sum() / 1e3, 1))).to_string())
    print("epsg:", df.epsg.value_counts(dropna=False).to_dict())
    print("nodata:", df.nodata.round(3).value_counts(dropna=False).head(8).to_dict())
    print("dtype:", df.dtype.value_counts().to_dict(), "bands:", df.bands.value_counts().to_dict())
    print("no CRS:", df[df.epsg.isna()][["survey_id", "file"]].to_string())
    print(df[["res_m_x", "res_m_y"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
