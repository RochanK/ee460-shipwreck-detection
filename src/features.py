"""Hand made features. GEOMETRY and CONTEXT come from the detector, SHAPE is measured on the 64x64 chip."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.transform import rotate

PX = 200.0 / 64  # metres per chip pixel

# measured on the object itself by the detector
GEOMETRY = ["length_m", "width_m", "elong", "fill", "area_m2", "height_max", "height_p90", "height_mean", "noise", "snr",
            "depth_m", "nan_frac", "scour_m", "ring_slope", "ring_rough", "obj_slope_max", "n_px", "res_m"]
# what is around the object: geology comes in families, a wreck is usually a one-off
CONTEXT = ["n_neigh", "reg_n", "grain_R", "grain_align", "family_n"]
# outline and surface of the object on the chip
SHAPE = ["area", "major", "minor", "aspect", "solidity", "extent", "compact", "rect", "edge_slope", "edge_slope_p90",
         "top_rough", "top_flat", "lap_in", "lap_ratio", "sym_long", "sym_short", "scour", "ring_mean", "bg_sigma",
         "bg_p95", "bg_slope", "bg_coherence", "n_other", "other_area", "peak", "edge_contrast"]


def _symmetry(a, b):
    d = np.abs(a).sum() + np.abs(b).sum()
    return float(1 - np.abs(a - b).sum() / d) if d > 0 else np.nan


def shape_features(chip):
    """26 numbers describing the raised object closest to the middle of one chip (channels: relief, slope, shade, mask)."""
    relief, slope, valid = chip[0] * 3.0, chip[1] * 30.0, chip[3] > 0.5  # back to metres and degrees
    n = relief.shape[0]
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(yy - n / 2 + 0.5, xx - n / 2 + 0.5) * PX
    nothing = np.full(len(SHAPE), np.nan)
    core = relief[(r <= 30) & valid]
    if core.size == 0:
        return nothing
    peak = float(core.max())
    lab = label((relief > max(0.3, 0.35 * peak)) & valid, connectivity=2)
    ids = np.unique(lab[(r <= 30) & (lab > 0)])
    if len(ids) == 0:
        return nothing
    k = min(ids, key=lambda i: r[lab == i].min())
    m = lab == k
    rp = regionprops(m.astype(int))[0]
    major, minor = rp.axis_major_length, max(rp.axis_minor_length, 1.0)
    area = m.sum()
    edge = m & ~ndi.binary_erosion(m)
    ring = ndi.binary_dilation(m, iterations=6) & ~m & valid   # about 19 m around the object
    bg = ~ndi.binary_dilation(m, iterations=3) & valid
    inside = relief[m]

    # line the long axis up with the x axis, then compare the object with its mirror images
    cy, cx = rp.centroid
    centred = ndi.shift(np.where(m, relief, 0.0), (n / 2 - cy, n / 2 - cx), order=1)
    rot = rotate(centred, -np.degrees(rp.orientation) + 90, order=1, preserve_range=True)

    lap = np.abs(ndi.laplace(relief))
    gy, gx = np.gradient(np.where(valid, relief, 0.0))
    has_bg, has_ring = bg.any(), ring.any()
    jxx, jyy, jxy = ((gx * gx)[bg].mean(), (gy * gy)[bg].mean(), (gx * gy)[bg].mean()) if has_bg else (0, 0, 0)
    other = (lab > 0) & ~m
    return np.array([
        area * PX * PX, major * PX, minor * PX, major / minor, rp.solidity, rp.extent,
        4 * np.pi * area / max(rp.perimeter, 1.0) ** 2, area / max(major * minor, 1.0),
        slope[edge].mean(), np.percentile(slope[edge], 90),
        inside.std() / max(inside.mean(), 1e-3), (inside > 0.7 * inside.max()).mean(),
        lap[m].mean(), lap[m].mean() / max(lap[bg].mean() if has_bg else 1e-3, 1e-3),
        _symmetry(rot, rot[::-1, :]), _symmetry(rot, rot[:, ::-1]),
        -relief[ring].min() if has_ring else np.nan, relief[ring].mean() if has_ring else np.nan,
        1.4826 * np.median(np.abs(relief[bg] - np.median(relief[bg]))) if has_bg else np.nan,
        np.percentile(np.abs(relief[bg]), 95) if has_bg else np.nan,
        np.median(slope[bg]) if has_bg else np.nan,
        np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9),  # 1 = background runs one way (sand waves)
        label(other, connectivity=2).max(), other.sum() / max(area, 1),
        peak, relief[edge].mean() / max(peak, 1e-3)], dtype="float64")
