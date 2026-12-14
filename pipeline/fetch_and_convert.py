"""Phase 1 prerequisite: download INFOMAR rasters with a small disk footprint.

The published GeoTIFFs are uncompressed and mostly nodata (940 GB unzipped in
total), so we never unzip in bulk. For each zip:
  1. download it to data/raw/_tmp/
  2. extract ONE TIFF at a time with the system `unzip` (many zips use Deflate64,
     which GDAL's /vsizip/ reads pathologically slowly), rewrite it as a tiled,
     ZSTD-compressed GeoTIFF (lossless; pyramids/.ovr are dropped), delete the
     extracted copy
  3. delete the zip
Measured on real legs: stored size is about half the zip size.
State is logged to data/processed/fetch_log.csv, so a restart skips finished
zips. Disk guard: every job reserves its worst-case transient space (zip +
largest extracted TIFF + output) before it starts; a job waits if running jobs
have the space reserved, and the whole run stops rather than let free space
fall below MIN_FREE_GB.

Scope (chosen by user 2026-11-12): all survey-leg bathymetry GeoTIFFs, plus the
merged 10 m bathymetry and merged 10 m backscatter.

Usage: python src/fetch_and_convert.py [--workers 3] [--only SURVEY_ID ...] [--legs-only]
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from osgeo import gdal

gdal.UseExceptions()
gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
TMP = ROOT / "data/raw/_tmp"
DEST = {"bathy_tif": ROOT / "data/raw/bathy", "backscatter": ROOT / "data/raw/backscatter"}
LOG = PROC / "fetch_log.csv"
LOG_FIELDS = ["url", "survey_id", "product", "status", "zip_bytes", "out_bytes", "n_rasters", "seconds", "message"]
MIN_FREE_GB = 6.0
UA = {"User-Agent": "python-requests (seabed research)"}
_lock = threading.Lock()
_stop = threading.Event()
_reserved = 0.0  # GB reserved by running jobs
_running = 0


def reserve(need_gb: float) -> bool:
    """Block until `need_gb` can be reserved; False if it can never fit."""
    global _reserved, _running
    while not _stop.is_set():
        with _lock:
            if free_gb() - _reserved - need_gb >= MIN_FREE_GB:
                _reserved += need_gb; _running += 1
                return True
            if _running == 0:  # nothing will free up: genuinely out of room
                _stop.set()
                return False
        time.sleep(5)
    return False


def release(need_gb: float) -> None:
    global _reserved, _running
    with _lock:
        _reserved -= need_gb; _running -= 1


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def jobs(legs_only: bool) -> pd.DataFrame:
    z = pd.read_csv(PROC / "inventory_zips.csv")
    z = z[z.http_status == 200].drop_duplicates("url")
    r = pd.read_csv(PROC / "inventory_rasters.csv")
    z["max_tif_bytes"] = z.url.map(r.groupby("url").unzipped_bytes.max()).fillna(z.unzipped_bytes).fillna(0)
    legs = z[(z.source == "survey_leg") & (z["product"] == "bathy_tif")].sort_values("zip_bytes")
    if legs_only:
        return legs
    merged = z[(z.source == "merged") & (z.merged_resolution == "10m")].sort_values("zip_bytes")
    return pd.concat([legs, merged])


def convert(src: str, dst: Path) -> None:
    ds = gdal.Open(src)
    dtype = ds.GetRasterBand(1).DataType
    is_float = dtype in (gdal.GDT_Float32, gdal.GDT_Float64)
    opts = ["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "COMPRESS=ZSTD", "ZSTD_LEVEL=9",
            f"PREDICTOR={3 if is_float else 2}", "BIGTIFF=IF_SAFER", "NUM_THREADS=4"]
    part = dst.with_suffix(".part.tif")
    gdal.Translate(str(part), ds, creationOptions=opts)
    ds = None
    part.rename(dst)


def run(job) -> dict:
    rec = dict(url=job.url, survey_id=job.survey_id, product=job["product"], status="error", zip_bytes=job.zip_bytes,
               out_bytes=0, n_rasters=0, seconds=0, message="")
    if _stop.is_set():
        rec.update(status="skipped", message="disk guard")
        return rec
    # worst case on disk at once: the zip + its largest TIFF extracted + all compressed outputs
    need = (job.zip_bytes + job.max_tif_bytes + 0.7 * job.zip_bytes) / 1e9
    if not reserve(need):
        rec.update(status="skipped", message=f"disk guard: {free_gb():.1f} GB free, job needs {need:.1f} + {MIN_FREE_GB} margin")
        return rec
    t0 = time.time()
    zpath = TMP / safe(job.url.rsplit("/", 1)[-1])
    xdir = TMP / (safe(str(job.survey_id)) + "_x")
    outdir = DEST[job["product"]] / safe(str(job.survey_id))
    try:
        TMP.mkdir(parents=True, exist_ok=True)
        outdir.mkdir(parents=True, exist_ok=True)
        with requests.get(job.url, headers=UA, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if zpath.stat().st_size != job.zip_bytes:
            raise IOError(f"size mismatch: got {zpath.stat().st_size}, expected {job.zip_bytes}")
        with zipfile.ZipFile(zpath) as zf:
            members = [m for m in zf.namelist() if m.lower().endswith((".tif", ".tiff"))]
        for m in members:
            dst = outdir / safe(Path(m).stem + ".tif")
            if not dst.exists():
                shutil.rmtree(xdir, ignore_errors=True); xdir.mkdir(parents=True)
                pat = "".join("\\" + c if c in "[]*?\\" else c for c in m)
                subprocess.run(["unzip", "-o", "-j", "-q", str(zpath), pat, "-d", str(xdir)], check=True, capture_output=True)
                convert(str(xdir / Path(m).name), dst)
                shutil.rmtree(xdir, ignore_errors=True)
            rec["out_bytes"] += dst.stat().st_size
        rec.update(status="done", n_rasters=len(members))
    except Exception as e:  # noqa: BLE001
        rec["message"] = (str(e) + " " + (getattr(e, "stderr", b"") or b"").decode("utf8", "replace"))[:300]
    finally:
        zpath.unlink(missing_ok=True)
        shutil.rmtree(xdir, ignore_errors=True)
        for part in outdir.glob("*.part.tif"):
            part.unlink(missing_ok=True)
        release(need)
        rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--legs-only", action="store_true")
    a = ap.parse_args()
    todo = jobs(a.legs_only)
    if a.only:
        todo = todo[todo.survey_id.isin(a.only)]
    done = set()
    if LOG.exists():
        lg = pd.read_csv(LOG)
        done = set(lg.url[lg.status == "done"])
    else:
        with open(LOG, "w", newline="") as f:
            csv.DictWriter(f, LOG_FIELDS).writeheader()
    todo = todo[~todo.url.isin(done)]
    print(f"{len(todo)} zips to fetch ({todo.zip_bytes.sum() / 1e9:.1f} GB), {len(done)} already done, "
          f"{free_gb():.1f} GB free", flush=True)
    tot_in = tot_out = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, rec in enumerate(ex.map(run, [r for _, r in todo.iterrows()]), 1):
            with _lock, open(LOG, "a", newline="") as f:
                csv.DictWriter(f, LOG_FIELDS).writerow(rec)
            if rec["status"] == "done":
                tot_in += rec["zip_bytes"]; tot_out += rec["out_bytes"]
            if rec["status"] != "done" or i % 10 == 0:
                print(f"[{i}/{len(todo)}] {rec['survey_id']} {rec['status']} {rec['message']} | "
                      f"in {tot_in / 1e9:.1f} GB -> stored {tot_out / 1e9:.1f} GB | free {free_gb():.1f} GB", flush=True)
    print(f"finished: downloaded {tot_in / 1e9:.1f} GB, stored {tot_out / 1e9:.1f} GB, free {free_gb():.1f} GB")


if __name__ == "__main__":
    main()
