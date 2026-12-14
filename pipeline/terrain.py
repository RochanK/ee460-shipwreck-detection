"""Terrain derivatives used throughout the pipeline. All NaN-aware.

Terms
-----
Local relief model (LRM): bathymetry minus a smoothed copy of itself. The
  smoothing removes the regional seabed shape (slopes, banks), leaving only
  small features: a wreck standing proud shows as a positive blob, its scour
  pit as a negative one. Units: metres above (+) / below (-) local seabed.
Slope: steepness in degrees. Hull sides give sharp, closed slope outlines.
Hillshade: synthetic illumination; what a human interpreter usually looks at.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

MAX_ABS_DEPTH = 12_000.0  # anything beyond this is a fill value, whatever the file's nodata tag says


def clean(a: np.ndarray, nodata: float | None) -> np.ndarray:
    """Float32 array with every flavour of nodata turned into NaN.

    INFOMAR files use many nodata conventions (0, -1, -9999, -99999, +/-3.4e38,
    NaN). Values of exactly 0 are only masked when the file declares 0 as nodata.
    """
    a = a.astype("float32", copy=True)
    bad = ~np.isfinite(a) | (np.abs(a) > MAX_ABS_DEPTH)
    if nodata is not None and np.isfinite(nodata):
        bad |= a == np.float32(nodata)
    a[bad] = np.nan
    return a


def nan_gaussian(a: np.ndarray, sigma_px: tuple[float, float] | float) -> np.ndarray:
    """Gaussian smoothing that ignores NaN (normalised convolution)."""
    valid = np.isfinite(a)
    num = ndi.gaussian_filter(np.where(valid, a, 0.0), sigma_px, mode="nearest")
    den = ndi.gaussian_filter(valid.astype("float32"), sigma_px, mode="nearest")
    out = num / np.maximum(den, 1e-6)
    out[den < 0.05] = np.nan
    return out


def lrm(z: np.ndarray, res_x: float, res_y: float, sigma_m: float = 40.0) -> np.ndarray:
    """Local relief model: z minus Gaussian-smoothed z (sigma in metres)."""
    out = z - nan_gaussian(z, (sigma_m / res_y, sigma_m / res_x))
    out[~np.isfinite(z)] = np.nan
    return out


def _gradients(z: np.ndarray, res_x: float, res_y: float):
    zf = np.where(np.isfinite(z), z, nan_gaussian(z, 1.0))  # fill small gaps so edges do not explode
    dzdy, dzdx = np.gradient(zf, res_y, res_x)
    return dzdx, -dzdy  # y axis points north (row index increases southward)


def slope_deg(z: np.ndarray, res_x: float, res_y: float) -> np.ndarray:
    dzdx, dzdy = _gradients(z, res_x, res_y)
    s = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    s[~np.isfinite(z)] = np.nan
    return s


def hillshade(z: np.ndarray, res_x: float, res_y: float, azimuth: float = 315.0, altitude: float = 45.0,
              z_factor: float = 3.0) -> np.ndarray:
    """Hillshade in 0..1. z_factor exaggerates relief (seabed is very flat)."""
    dzdx, dzdy = _gradients(z, res_x, res_y)
    az, alt = np.radians(azimuth), np.radians(altitude)
    # unit vector pointing at the light source (east, north, up) dotted with the surface normal
    lx, ly, lz = np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)
    nx, ny = -dzdx * z_factor, -dzdy * z_factor
    hs = (nx * lx + ny * ly + lz) / np.sqrt(nx ** 2 + ny ** 2 + 1)
    hs = np.clip(hs, 0, 1)
    hs[~np.isfinite(z)] = np.nan
    return hs


def robust_sigma(a: np.ndarray) -> float:
    """Noise level from the median absolute deviation (insensitive to the wreck itself)."""
    v = a[np.isfinite(a)]
    if v.size < 20:
        return np.nan
    return float(1.4826 * np.median(np.abs(v - np.median(v))))
