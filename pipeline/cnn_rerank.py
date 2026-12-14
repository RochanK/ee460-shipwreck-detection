"""Phase 5: small CNN that re-ranks shortlisted candidates by what they look like.

Why: the baseline score uses summary numbers (height, noise, neighbours). It
cannot tell a ship-shaped object from a smooth mound of the same size. A human
can, from the hillshade/LRM/slope chip. This model learns that judgement from
the INFOMAR known wrecks.

Data
  positives  detections that coincide with a known wreck
  negatives  other gated detections (half taken from the shortlist = hard
             negatives, half random). Some are undiscovered wrecks; that label
             noise only makes the model conservative.
  input      200 m x 200 m chip resampled to 64 x 64, channels: LRM, slope,
             hillshade, valid-data mask. Same physical scale at every resolution.
Validation  5-fold cross-validation with whole survey legs held out (spatial CV).
Scoring     every shortlisted candidate gets the mean of the fold models that did
            NOT train on its survey leg (or all five if it was never in training).

Outputs: data/processed/cnn/ (chips, scores), outputs/phase5/cnn_eval.txt
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

import terrain
from phase1_chips import read_window

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
CNN = PROC / "cnn"
O5 = ROOT / "outputs/phase5"
HALF, PAD, SIZE = 100.0, 200.0, 64
N_NEG = 7000


def chips_for_file(args) -> tuple[list[int], np.ndarray]:
    rec, ids, lons, lats = args
    out = np.zeros((len(ids), 4, SIZE, SIZE), "float16")
    with rasterio.open(ROOT / rec["path"]) as src:
        if rec["geographic"]:
            ds = WarpedVRT(src, crs="EPSG:32629", resolution=float(rec["nominal_res_m"]), src_nodata=src.nodata,
                           resampling=Resampling.bilinear)
            epsg = 32629
        else:
            ds, epsg = src, int(rec["epsg"])
        rx, ry = abs(ds.res[0]), abs(ds.res[1])
        xs, ys = Transformer.from_crs(4326, epsg, always_xy=True).transform(lons, lats)
        for k, (x, y) in enumerate(zip(xs, ys)):
            z = terrain.clean(read_window(ds, x, y, HALF + PAD), src.nodata)
            ny, nx = z.shape
            cy, cx = int(round(HALF / ry)), int(round(HALF / rx))
            sl = (slice(ny // 2 - cy, ny // 2 + cy), slice(nx // 2 - cx, nx // 2 + cx))
            valid = np.isfinite(z[sl]).astype("float32")
            chans = [np.clip(np.nan_to_num(terrain.lrm(z, rx, ry)[sl]) / 3.0, -2, 2),
                     np.clip(np.nan_to_num(terrain.slope_deg(z, rx, ry)[sl]) / 30.0, 0, 2),
                     np.nan_to_num(terrain.hillshade(z, rx, ry)[sl], nan=0.7) - 0.7, valid]
            for c, a in enumerate(chans):
                zy, zx = SIZE / a.shape[0], SIZE / a.shape[1]
                out[k, c] = ndi.zoom(a, (zy, zx), order=1, mode="nearest", grid_mode=True)[:SIZE, :SIZE]
        if rec["geographic"]:
            ds.close()
    return list(ids), out


def extract(df: pd.DataFrame) -> np.ndarray:
    idx = pd.read_csv(PROC / "raster_index.csv").drop_duplicates("file").set_index("file")
    jobs = []
    for f, g in df.groupby("file"):
        rec = idx.loc[f].to_dict()
        jobs.append((rec, g.index.values, g.lon.values, g.lat.values))
    X = np.zeros((len(df), 4, SIZE, SIZE), "float16")
    pos = {i: k for k, i in enumerate(df.index)}
    with ProcessPoolExecutor(8) as ex:
        for ids, arr in ex.map(chips_for_file, jobs, chunksize=2):
            X[[pos[i] for i in ids]] = arr
    return X


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(4, 16), block(16, 32), block(32, 64), block(64, 96))
        self.h = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(96, 1))

    def forward(self, x):
        return self.h(self.f(x)).squeeze(1)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random flips / 90-degree turns: a wreck can lie at any heading. (Hillshade lighting
    direction is not physically rotated; acceptable for a ranking aid.)"""
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    if torch.rand(1) < 0.5:
        x = torch.flip(x, (3,))
    return x


def train(X: np.ndarray, y: np.ndarray, dev, epochs: int = 14, seed: int = 0) -> Net:
    torch.manual_seed(seed)
    m = Net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(X) // 128 + 1))
    w = torch.tensor(float((y == 0).sum() / max((y == 1).sum(), 1)) ** 0.5, device=dev)  # soften class imbalance
    Xt, yt = torch.from_numpy(X.astype("float32")), torch.from_numpy(y.astype("float32"))
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            xb, yb = augment(Xt[b].to(dev)), yt[b].to(dev)
            loss = nn.functional.binary_cross_entropy_with_logits(m(xb), yb, pos_weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


@torch.no_grad()
def predict(m: Net, X: np.ndarray, dev) -> np.ndarray:
    m.eval()
    out = []
    for i in range(0, len(X), 512):
        xb = torch.from_numpy(X[i:i + 512].astype("float32")).to(dev)
        # test-time augmentation over the 4 rotations
        p = torch.stack([torch.sigmoid(m(torch.rot90(xb, k, (2, 3)))) for k in range(4)]).mean(0)
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    CNN.mkdir(parents=True, exist_ok=True); O5.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = pd.read_parquet(PROC / "detections_merged.parquet")
    m["uid"] = m.file + "|" + m.row.round(1).astype(str) + "|" + m.col.round(1).astype(str)
    rng = np.random.default_rng(0)
    pos = m[m.is_known_pos == 1]
    pool = m[(m.is_known_pos == 0) & ~m.excl_known_infomar & ~m.excl_nms_precise & ~m.excl_ukho]
    hard = pool[pool.above_thr]
    neg = pd.concat([hard.sample(min(N_NEG // 2, len(hard)), random_state=0),
                     pool[~pool.above_thr].sample(N_NEG // 2, random_state=0)])
    short = m[m.above_thr & ~m.excl_known_infomar & ~m.excl_nms_precise & ~m.excl_ukho]
    allrows = pd.concat([pos, neg, short]).drop_duplicates("uid").reset_index(drop=True)
    cache = CNN / "chips.npy"
    if cache.exists() and (CNN / "chips_index.parquet").exists() and len(pd.read_parquet(CNN / "chips_index.parquet")) == len(allrows):
        X = np.load(cache)
    else:
        X = extract(allrows)
        np.save(cache, X); allrows[["uid"]].to_parquet(CNN / "chips_index.parquet")
    print(f"chips: {X.shape}; positives {len(pos)}, negatives {len(neg)}, shortlist {len(short)}; device {dev}", flush=True)

    is_train = allrows.uid.isin(set(pos.uid) | set(neg.uid)).values
    y = allrows.is_known_pos.values.astype(int)
    groups = allrows.survey_id.values
    tr_idx = np.where(is_train)[0]
    cnn = np.zeros(len(allrows), "float32"); cnt = np.zeros(len(allrows), "float32")
    oof = np.full(len(allrows), np.nan, "float32")
    for fold, (a, b) in enumerate(GroupKFold(5).split(tr_idx, y[tr_idx], groups[tr_idx])):
        model = train(X[tr_idx[a]], y[tr_idx[a]], dev, seed=fold)
        oof[tr_idx[b]] = predict(model, X[tr_idx[b]], dev)
        held_legs = set(groups[tr_idx[b]])
        # score rows never used to train THIS model: held-out legs' rows, and rows not in the training set at all
        target = np.where(~is_train | np.isin(groups, list(held_legs)))[0]
        target = target[~np.isin(target, tr_idx[a])]
        cnn[target] += predict(model, X[target], dev); cnt[target] += 1
        print(f"fold {fold}: held-out AP {average_precision_score(y[tr_idx[b]], oof[tr_idx[b]]):.3f}", flush=True)
    allrows["cnn"] = cnn / np.maximum(cnt, 1)
    yt, gb, cn = y[tr_idx], allrows.score.values[tr_idx], oof[tr_idx]
    both = np.sqrt(gb * cn)

    def recall_at(s, frac):  # recall of known wrecks when keeping the top `frac` of negatives
        thr = np.quantile(s[yt == 0], 1 - frac)
        return float((s[yt == 1] > thr).mean())
    lines = [f"training set: {int(yt.sum())} positives, {int((yt == 0).sum())} negatives; spatial 5-fold CV",
             f"{'model':28s} {'avg precision':>13s} {'recall@1% neg':>14s} {'recall@5% neg':>14s}"]
    for nm, s in [("baseline score (GBM)", gb), ("CNN on chips", cn), ("combined (geometric mean)", both)]:
        lines.append(f"{nm:28s} {average_precision_score(yt, s):13.3f} {recall_at(s, 0.01):14.2f} {recall_at(s, 0.05):14.2f}")
    txt = "\n".join(lines)
    print(txt); (O5 / "cnn_eval.txt").write_text(txt + "\n")
    allrows[["uid", "cnn"]].to_parquet(CNN / "cnn_scores.parquet", index=False)


if __name__ == "__main__":
    main()
