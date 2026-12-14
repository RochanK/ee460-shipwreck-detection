"""Train and compare every model, then score the chosen ones once on the held out survey legs.

  python src/train.py            full run
  python src/train.py --quick    skips the extra experiments, only retrains what the demo needs

Order: (1) 5-fold cross validation by survey leg on the development legs picks settings and thresholds,
(2) each model is refit on all development legs, (3) the test legs are scored once.
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as pr_auc
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold

from data import FEATURES, MODELS, RESULTS, load, test_mask
from features import CONTEXT, GEOMETRY, SHAPE
from models import CNN, GRID, PCAAnomaly, boosted, linear_svm, logistic, predict_cnn, scores, train_cnn


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    return float(t[np.argmax(f[:-1])])


def at_threshold(y, s, t):
    hit = s >= t
    tp = int((hit & (y == 1)).sum())
    p, r = tp / max(hit.sum(), 1), tp / y.sum()
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9))


def leg_bootstrap(y, s, legs, n=1000):
    """95% interval for PR-AUC, resampling whole survey legs because objects in a leg are not independent."""
    rng = np.random.default_rng(0)
    rows = [np.where(legs == g)[0] for g in np.unique(legs)]
    vals = []
    for _ in range(n):
        i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
        if y[i].any():
            vals.append(pr_auc(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def cross_validate(make, X, y, folds):
    out = np.zeros(len(y))
    for a, b in folds:
        out[b] = scores(make().fit(X[a], y[a]), X[b])
    return out


def cnn_oof(chips, y, folds):
    """Out of fold CNN scores. Fixed number of epochs: early stopping was tried first, but a validation slice only has
    a few dozen wrecks, so it stopped at random points (epoch 3 to 18) and made the folds incomparable."""
    out = np.zeros(len(y))
    for k, (a, b) in enumerate(folds):
        out[b] = predict_cnn(train_cnn(chips[a], y[a], seed=k)[0], chips[b])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    table, chips = load()
    test = test_mask(table)
    X, y, legs = table[FEATURES].values.astype("float32"), table.label.values, table.leg.values
    Xd, yd, gd, cd = X[~test], y[~test], legs[~test], chips[~test]
    Xt, yt, gt, ct = X[test], y[test], legs[test], chips[test]
    folds = list(GroupKFold(5).split(Xd, yd, gd))
    print(f"development: {len(yd)} objects, {yd.sum()} wrecks, {len(set(gd))} legs")
    print(f"test:        {len(yt)} objects, {yt.sum()} wrecks, {len(set(gt))} legs\n", flush=True)

    rows, oof, test_s, chosen = [], {}, {}, {}

    def record(name, setting, dev_s, test_scores):
        t = best_f1_threshold(yd, dev_s)
        lo, hi = leg_bootstrap(yt, test_scores, gt)
        oof[name], test_s[name] = dev_s, test_scores
        rows.append(dict(model=name, setting=setting, cv_pr_auc=pr_auc(yd, dev_s), test_pr_auc=pr_auc(yt, test_scores),
                         test_lo=lo, test_hi=hi, **at_threshold(yt, test_scores, t), threshold=t))
        r = rows[-1]
        print(f"{name:24s} {setting:26s} CV {r['cv_pr_auc']:.3f} | test {r['test_pr_auc']:.3f} [{lo:.2f}, {hi:.2f}] "
              f"P {r['precision']:.2f} R {r['recall']:.2f}", flush=True)

    # 1. unsupervised check
    dev_s = np.zeros(len(yd))
    for a, b in folds:
        dev_s[b] = PCAAnomaly().fit(cd[a], yd[a]).score(cd[b])
    record("PCA anomaly (no labels)", "30 components", dev_s, PCAAnomaly().fit(cd, yd).score(ct))

    # 2. classical models on the 49 features
    for name, (make, grid) in GRID.items():
        if quick and name != "Boosted trees":
            continue
        tried = [(cross_validate(lambda: make(**g), Xd, yd, folds), g) for g in grid]
        dev_s, g = max(tried, key=lambda t: pr_auc(yd, t[0]))
        chosen[name] = g
        model = make(**g).fit(Xd, yd)
        record(name, ", ".join(f"{k}={v}" for k, v in g.items()), dev_s, scores(model, Xt))
        if name == "Boosted trees":
            joblib.dump(model, MODELS / "boosted.joblib")

    # 3. CNN on the raw chips
    cnn_dev = cnn_oof(cd, yd, folds)
    net, _ = train_cnn(cd, yd, seed=0)
    record("CNN", "width 16, 20 epochs", cnn_dev, predict_cnn(net, ct))
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, MODELS / "cnn.pt")

    # 4. combined: logistic regression on the two scores, fitted on out of fold scores only
    S = np.c_[logit(oof["Boosted trees"]), logit(cnn_dev)]
    comb = np.zeros(len(yd))
    for a, b in folds:
        comb[b] = LogisticRegression().fit(S[a], yd[a]).predict_proba(S[b])[:, 1]
    final = LogisticRegression().fit(S, yd)
    record("Boosted trees + CNN", "logistic on both scores", comb,
           final.predict_proba(np.c_[logit(test_s["Boosted trees"]), logit(test_s["CNN"])])[:, 1])
    joblib.dump(final, MODELS / "combiner.joblib")

    res = pd.DataFrame(rows)
    res.round(4).to_csv(RESULTS / ("model_comparison_quick.csv" if quick else "model_comparison.csv"), index=False)
    json.dump({r["model"]: r["threshold"] for r in rows}, open(MODELS / "thresholds.json", "w"), indent=1)
    pd.DataFrame({"object_id": table.object_id[~test].values, "leg": gd, "label": yd, **oof}).to_csv(RESULTS / "scores_dev.csv", index=False)
    pd.DataFrame({"object_id": table.object_id[test].values, "leg": gt, "label": yt, **test_s}).to_csv(RESULTS / "scores_test.csv", index=False)
    if quick:
        return

    # ---- extra experiments, all on development legs only ----
    leaves = chosen["Boosted trees"]
    print("\nwhich features matter (boosted trees, CV PR-AUC)")
    sets = {"geometry only": GEOMETRY, "geometry + shape": GEOMETRY + SHAPE, "geometry + context": GEOMETRY + CONTEXT, "all 49": FEATURES}
    abl = []
    for name, cols in sets.items():
        j = [FEATURES.index(c) for c in cols]
        abl.append(dict(features=name, n=len(cols), cv_pr_auc=pr_auc(yd, cross_validate(lambda: boosted(**leaves), Xd[:, j], yd, folds))))
        print(f"  {name:20s} {abl[-1]['cv_pr_auc']:.3f}", flush=True)
    pd.DataFrame(abl).round(4).to_csv(RESULTS / "feature_ablation.csv", index=False)

    print("\nclass imbalance (CV PR-AUC)")
    rng, imb = np.random.default_rng(0), []

    def resampled(make, how):
        out = np.zeros(len(yd))
        for a, b in folds:
            p, n = a[yd[a] == 1], a[yd[a] == 0]
            a2 = np.r_[rng.choice(p, len(n)), n] if how == "over" else np.r_[p, rng.choice(n, 3 * len(p), replace=False)]
            out[b] = scores(make(weight=None).fit(Xd[a2], yd[a2]), Xd[b])
        return out
    for name, make in {"Logistic regression": lambda weight: logistic(C=chosen["Logistic regression"]["C"], weight=weight),
                       "Boosted trees": lambda weight: boosted(weight=weight, **leaves)}.items():
        opts = {"nothing": cross_validate(lambda: make(weight=None), Xd, yd, folds),
                "class weights": cross_validate(lambda: make(weight="balanced"), Xd, yd, folds),
                "oversample wrecks": resampled(make, "over"), "undersample seabed 3:1": resampled(make, "under")}
        for how, s in opts.items():
            imb.append(dict(model=name, method=how, cv_pr_auc=pr_auc(yd, s)))
            print(f"  {name:22s}{how:24s}{imb[-1]['cv_pr_auc']:.3f}", flush=True)
    pd.DataFrame(imb).round(4).to_csv(RESULTS / "imbalance.csv", index=False)

    print("\nCNN size and augmentation: training vs validation PR-AUC (3 folds)")
    sweep, curves = [], []
    for width, aug in [(2, True), (4, True), (8, True), (16, True), (32, True), (16, False)]:
        tr, va = [], []
        for k, (a, b) in enumerate(folds[:3]):
            _, h = train_cnn(cd[a], yd[a], cd[b], yd[b], width=width, augment=aug, seed=k)
            tr.append(h[-1][1]); va.append(h[-1][2])   # last epoch, so overfitting is visible
            curves += [dict(width=width, augment=aug, fold=k, epoch=e, train=t, val=v) for e, t, v in h]
        n_par = sum(p.numel() for p in CNN(width).parameters())
        sweep.append(dict(width=width, augment=aug, weights=n_par, train_pr_auc=np.mean(tr), val_pr_auc=np.mean(va)))
        print(f"  width {width:2d} aug {aug!s:5s} {n_par:7d} weights  train {np.mean(tr):.3f}  val {np.mean(va):.3f}", flush=True)
    pd.DataFrame(sweep).round(4).to_csv(RESULTS / "cnn_size.csv", index=False)
    pd.DataFrame(curves).round(4).to_csv(RESULTS / "cnn_curves.csv", index=False)

    print("\nrandom split vs split by survey leg (boosted trees)")
    from sklearn.model_selection import StratifiedKFold
    rnd = cross_validate(lambda: boosted(**leaves), Xd, yd, list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xd, yd)))
    split = {"random": pr_auc(yd, rnd), "by survey leg": pr_auc(yd, oof["Boosted trees"])}
    print(" ", {k: round(v, 3) for k, v in split.items()})
    json.dump(split, open(RESULTS / "split_check.json", "w"), indent=1)

    from features import shape_features
    t0 = time.perf_counter(); [shape_features(c) for c in ct[:300]]; t_shape = (time.perf_counter() - t0) / 300
    gbt = joblib.load(MODELS / "boosted.joblib")
    t0 = time.perf_counter(); gbt.predict_proba(Xt); t_gbt = (time.perf_counter() - t0) / len(Xt)
    cpu = net.to("cpu")
    t0 = time.perf_counter(); predict_cnn(cpu, ct[:512]); t_cnn = (time.perf_counter() - t0) / 512
    timing = {"shape features": 1e3 * t_shape, "boosted trees": 1e3 * t_gbt, "CNN, 4 rotations, CPU": 1e3 * t_cnn}
    print("\nms per object:", {k: round(v, 3) for k, v in timing.items()})
    json.dump(timing, open(RESULTS / "timing_ms.json", "w"), indent=1)


if __name__ == "__main__":
    main()
