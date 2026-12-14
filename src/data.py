"""Loading and splitting. Everything is split by survey leg, never by row: two patches from the same leg
share the same seabed, the same sonar and the same noise, so a random split would leak."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import CONTEXT, GEOMETRY, SHAPE, shape_features

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
FIGURES = RESULTS / "figures"
FEATURES = GEOMETRY + CONTEXT + SHAPE
LO = np.array([-2, 0, -0.7, 0], "float32")[:, None, None]
HI = np.array([2, 2, 0.3, 1], "float32")[:, None, None]


def load_chips():
    """(n, 4, 64, 64) float32: relief / 3 m, slope / 30 deg, hillshade - 0.7, valid mask. Stored as 8 bit."""
    q = np.concatenate([np.load(f)["chips"] for f in sorted(DATA.glob("chips_*.npz"))])
    return LO + q.astype("float32") / 255 * (HI - LO)


def load():
    """Table (with the shape features added) and chips, in the same order."""
    table, chips = pd.read_csv(DATA / "objects.csv"), load_chips()
    assert len(table) == len(chips)
    cache = RESULTS / "shape_features.csv"
    if cache.exists():
        shape = pd.read_csv(cache)
    else:
        shape = pd.DataFrame([shape_features(c) for c in chips], columns=SHAPE)
        cache.parent.mkdir(exist_ok=True)
        shape.round(5).to_csv(cache, index=False)
        shape = pd.read_csv(cache)
    return pd.concat([table, shape], axis=1), chips


def test_mask(table, frac=0.2, seed=460):
    """Hold out a random 20% of survey legs. Nothing is trained or tuned on these."""
    legs = np.sort(table.leg.unique())
    held = np.random.default_rng(seed).choice(legs, int(round(frac * len(legs))), replace=False)
    return table.leg.isin(held).values
