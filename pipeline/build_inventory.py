"""Phase 0: build a complete inventory of INFOMAR downloadable products.

Source of truth is INFOMAR's own download index (two ArcGIS feature layers,
saved by `fetch_index()` into data/raw/inventory/):
  * Survey-leg layer  : one polygon per survey leg, with URLs for bathymetry
                        GeoTIFF, XYZ, shaded relief and backscatter zips.
  * Merged layer      : national merged grids (10/25/100 m bathymetry,
                        10/40 m backscatter).

For every zip we record its download size (HTTP HEAD). For bathymetry and
backscatter zips we also open the archive *remotely* (GDAL /vsizip//vsicurl/,
which only fetches the zip directory and TIFF headers via HTTP range requests)
and record, per raster inside: CRS, pixel size, extent, dimensions and
uncompressed size, read from the small sidecar files (.tfw, .tif.xml). Nothing large is downloaded.

Outputs (data/processed/):
  inventory_zips.csv     one row per downloadable zip
  inventory_rasters.csv  one row per raster found inside bathy/backscatter zips
Resumable: results are cached per-URL in data/processed/inventory_cache/.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from osgeo import gdal, osr

gdal.UseExceptions()
for k, v in {
    "GDAL_HTTP_TIMEOUT": "120",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "5",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".zip",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_PAM_ENABLED": "NO",
}.items():
    gdal.SetConfigOption(k, v)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/inventory"
OUT = ROOT / "data/processed"
CACHE = OUT / "inventory_cache"
SVC = "https://gsi.geodata.gov.ie/server/rest/services/Marine"
LAYERS = {
    "Leg": f"{SVC}/IE_GSI_MI_Marine_Download_Seabed_Survey_Leg_Data_IE_Waters_WGS84/FeatureServer/0",
    "Merged": f"{SVC}/IE_GSI_MI_Marine_Download_Seabed_Survey_Merged_Data_IE_Waters_WGS84/FeatureServer/0",
}
RASTER_EXT = (".tif", ".tiff", ".asc", ".adf", ".img", ".bag", ".flt")
UA = {"User-Agent": "python-requests (seabed research inventory)"}


def fetch_index() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in LAYERS.items():
        dst = RAW / f"index_{name}.geojson"
        if dst.exists():
            continue
        r = requests.get(f"{url}/query", params=dict(where="1=1", outFields="*", outSR=4326, f="geojson"),
                         headers=UA, timeout=300)
        r.raise_for_status()
        dst.write_bytes(r.content)


def zip_jobs() -> list[dict]:
    jobs = []
    legs = json.loads((RAW / "index_Leg.geojson").read_text())["features"]
    for f in legs:
        p = f["properties"]
        for product, col in [("bathy_tif", "GRID_URL"), ("bathy_xyz", "XYZ_URL"),
                             ("shaded_relief", "SR_URL"), ("backscatter", "BS_URL")]:
            url = (p.get(col) or "").strip()
            if url.lower().startswith("http"):
                jobs.append(dict(source="survey_leg", survey_id=p["SURVEY_ID"], year=p["SURVEYYEAR"],
                                 vessel=p["VESSELNAME"], data_status=p["DATASTATUS"],
                                 product=product, url=url))
    merged = json.loads((RAW / "index_Merged.geojson").read_text())["features"]
    for f in merged:
        p = f["properties"]
        jobs.append(dict(source="merged", survey_id=p["DOWNMERGID"], year=None, vessel=None,
                         data_status=p["DATASTATUS"],
                         product="bathy_tif" if p["DATA_CAT"] == "Bathymetry" else "backscatter",
                         url=p["DATA_URL"].strip(), merged_resolution=p["RESOLUTION"],
                         merged_updated=p["UPDATEDATE"]))
    return jobs


def _read_small(vsipath: str, size: int) -> str:
    f = gdal.VSIFOpenL(vsipath, "rb")
    try:
        return bytes(gdal.VSIFReadL(1, size, f)).decode("utf8", "replace")
    finally:
        gdal.VSIFCloseL(f)


def describe_raster(base: str, member: str, sizes: dict[str, int]) -> dict:
    """Describe a raster WITHOUT opening it.

    The TIFFs are deflated inside the zip and keep their directory at the end of
    the file, so opening one remotely would download nearly all of it. Instead we
    read the tiny sidecars: the world file (.tfw: pixel size + origin) and the
    Esri metadata (.tif.xml: native extent, CRS). Fallback: filename tokens.
    """
    import html
    import math
    out: dict = {}
    stem = member.rsplit(".", 1)[0]
    tfw = next((m for m in sizes if m.lower() in (stem.lower() + ".tfw", member.lower() + ".tfw")), None)
    xml = next((m for m in sizes if m.lower() == member.lower() + ".xml"), None)
    if tfw:
        v = [float(x) for x in _read_small(f"{base}/{tfw}", sizes[tfw]).split()[:6]]
        out.update(res_x=abs(v[0]), res_y=abs(v[3]), xmin=v[4] - abs(v[0]) / 2, ymax=v[5] + abs(v[3]) / 2)
    if xml and sizes[xml] < 5_000_000:
        t = html.unescape(html.unescape(_read_small(f"{base}/{xml}", sizes[xml])))
        g = lambda tag: (re.search(rf"<{tag}[^>]*>([^<]+)</{tag}>", t) or [None, None])[1]  # noqa: E731
        try:
            out.update(xmin=float(g("westBL")), xmax=float(g("eastBL")), ymin=float(g("southBL")), ymax=float(g("northBL")))
        except (TypeError, ValueError):
            pass
        out["crs_name"] = g("projcsn") or g("geogcsn")
        m = re.search(r'AUTHORITY\["EPSG",\s*"?(\d+)', t)
        out["epsg"] = m.group(1) if m else None
        out["vertical_datum"] = (re.search(r'VDATUM\["([^"]+)', t) or [None, None])[1]
        for tag, key in [("ImageColumns", "width"), ("ImageRows", "height"), ("NumBands", "bands"),
                         ("PixelDepth", "bit_depth"), ("CompressionType", "compression")]:
            out[key] = g(tag)
    if not out.get("epsg"):
        tok = member.upper()
        out["epsg"] = next((e for k, e in [("U28N", "32628"), ("U29N", "32629"), ("U30N", "32630"), ("WGS84", "4326")]
                            if k in tok), None)
        out["crs_from_filename"] = True
    m = re.search(r"_(\d+(?:p\d+)?)m_", member)
    out["nominal_res_m"] = float(m.group(1).replace("p", ".")) if m else None
    if all(k in out for k in ("xmin", "xmax", "ymin", "ymax", "res_x", "res_y")):
        out.setdefault("width", None)
        if not out["width"]:
            out["width"] = round((out["xmax"] - out["xmin"]) / out["res_x"])
            out["height"] = round((out["ymax"] - out["ymin"]) / out["res_y"])
        geographic = str(out.get("epsg")) == "4326" or abs(out["xmin"]) <= 180 and abs(out["ymax"]) <= 90
        out["crs_units"] = "degree" if geographic else "metre"
        if geographic:
            latc = (out["ymin"] + out["ymax"]) / 2
            out["res_m_approx"] = round(out["res_y"] * 111_320, 2)
            out["res_m_x_approx"] = round(out["res_x"] * 111_320 * math.cos(math.radians(latc)), 2)
            out.update(lon_min=out["xmin"], lon_max=out["xmax"], lat_min=out["ymin"], lat_max=out["ymax"])
        else:
            out["res_m_approx"] = round(out["res_x"], 3)
            try:
                src = osr.SpatialReference(); src.ImportFromEPSG(int(out["epsg"]))
                wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326)
                for s_ in (src, wgs):
                    s_.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                ct = osr.CoordinateTransformation(src, wgs)
                pts = [ct.TransformPoint(x, y)[:2] for x in (out["xmin"], out["xmax"]) for y in (out["ymin"], out["ymax"])]
                out.update(lon_min=min(p[0] for p in pts), lon_max=max(p[0] for p in pts),
                           lat_min=min(p[1] for p in pts), lat_max=max(p[1] for p in pts))
            except Exception as e:  # noqa: BLE001
                out["reproj_error"] = str(e)[:200]
    return out


def process(job: dict) -> dict:
    key = hashlib.sha1(job["url"].encode()).hexdigest()[:16]
    cpath = CACHE / f"{key}.json"
    if cpath.exists():
        return json.loads(cpath.read_text())
    res = dict(job, zip_bytes=None, http_status=None, last_modified=None, error=None, members=[], rasters=[])
    try:
        r = requests.head(job["url"], headers=UA, timeout=60, allow_redirects=True)
        res["http_status"] = r.status_code
        if r.ok:
            res["zip_bytes"] = int(r.headers.get("Content-Length", 0)) or None
            res["last_modified"] = r.headers.get("Last-Modified")
    except Exception as e:  # noqa: BLE001
        res["error"] = f"HEAD: {e}"[:300]
    if res["http_status"] == 200 and job["product"] in ("bathy_tif", "backscatter") \
            and job["url"].lower().endswith(".zip"):
        base = f"/vsizip//vsicurl/{job['url']}"
        try:
            names = [n for n in (gdal.ReadDirRecursive(base) or []) if not n.endswith("/")]
            sizes = {}
            for n in names:
                st = gdal.VSIStatL(f"{base}/{n}")
                sizes[n] = st.size if st else 0
                res["members"].append(dict(name=n, bytes=sizes[n]))
            for n in names:
                if n.lower().endswith(RASTER_EXT) and not n.lower().endswith(".adf"):
                    try:
                        res["rasters"].append(dict(member=n, unzipped_bytes=sizes[n], **describe_raster(base, n, sizes)))
                    except Exception as e:  # noqa: BLE001
                        res["rasters"].append(dict(member=n, unzipped_bytes=sizes[n], open_error=str(e)[:300]))
        except Exception as e:  # noqa: BLE001
            res["error"] = f"ZIP: {e}"[:300]
    # don't cache transient failures
    if res["error"] is None and res["http_status"] in (200, 403, 404):
        cpath.write_text(json.dumps(res))
    return res


def main(workers: int = 6) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    fetch_index()
    jobs = zip_jobs()
    print(f"{len(jobs)} zips to inspect", flush=True)
    results = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(process, jobs), 1):
            results.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    zrows, rrows = [], []
    for r in results:
        base = {k: v for k, v in r.items() if k not in ("members", "rasters")}
        base["n_members"] = len(r["members"])
        base["unzipped_bytes"] = sum(m["bytes"] or 0 for m in r["members"]) or None
        base["n_rasters"] = len(r["rasters"])
        zrows.append(base)
        for ra in r["rasters"]:
            rrows.append(dict(source=r["source"], survey_id=r["survey_id"], year=r["year"], vessel=r["vessel"],
                              product=r["product"], url=r["url"], **ra))
    pd.DataFrame(zrows).to_csv(OUT / "inventory_zips.csv", index=False)
    pd.DataFrame(rrows).to_csv(OUT / "inventory_rasters.csv", index=False)
    print(f"wrote {len(zrows)} zip rows, {len(rrows)} raster rows")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
