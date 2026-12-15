"""Further checks of the first revision on stored scores (read-only; post hoc, settings fixed before any result was seen).

1. The verifier against the blend of Table 2 (geometric mean of XGBoost and CatBoost, m = 1), not only against the
   XGBoost score it re-ranks: paired orchard AP and precision at fixed recall.
2. Distance to the training regions: orchard AP, and the accuracy-first labels, on the test parcels whose centroid is
   at least 5, 10 and 20 km from the nearest training parcel.
3. Orchards among the 151 test parcels without an L1C series, found at each operating point.
4. How many labeled blocks the calibrated operating points need: thresholds / decodes chosen on n random 10 km blocks
   of frh04 (n = 5, 10, 20, 40, 80; 500 draws) and scored on the remaining blocks.

  PYTHONPATH=src .venv/Scripts/python.exe scripts/revision/further_checks.py <centroids.npz from parcel_centroids.py>
"""
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from agricultureai.evaluation.bootstrap import paired_ap_ci
from agricultureai.evaluation.selection_protocol import (
    classification_metrics, cross_fit, select_accuracy_first, select_orchard_first)
from agricultureai.meta_features import make_blend
from agricultureai.verifier import ORCHARD, ap, candidate_threshold, decode, precision_at_recall, threshold_grid, verifier_scores

T0, A = time.time(), "artifacts"
SEEDS = (42, 1, 2)
ev = torch.load(f"{A}/cached_logits_eval.pt", map_location="cpu", weights_only=True)
tr = torch.load(f"{A}/cached_logits_train.pt", map_location="cpu", weights_only=True)
y, y_tr, ids = ev["labels"].numpy(), tr["labels"].numpy(), ev["parcel_ids"].numpy()
miss = ~ev["msresnet_l1c_matched"].numpy().astype(bool)
fz = np.load(f"{A}/frh04_spatial_folds.npz")
assert np.array_equal(fz["parcel_ids"], ids)
folds, blocks = fz["folds"], fz["blocks"]
y_bin = (y == ORCHARD).astype(np.int8)
ph_tr, ph_ev = np.load(f"{A}/phenology_train.npz")["features"], np.load(f"{A}/phenology_eval.npz")["features"]
B_O, B_M = (0, 0.5, 1, 1.5, 2, 2.5, 3), (0, 0.25, 0.5, 0.75, 1, 1.5, 2)


def dial(seed):
    """The 294 decodes of the meta-classifier (2 blends x 3 multipliers x 49 biases)."""
    out = []
    for m in (1, 2, 3):
        z = np.load(f"{A}/pruned_proba_cache_noexpens{'' if seed == 42 else f'_seed{seed}'}/proba_pair_compact_m{m}.npz")
        for p in (make_blend("geo_mean", z["p_xgb"], z["p_cat"]), 0.7 * z["p_xgb"] + 0.3 * z["p_cat"]):
            lp = np.log(p.astype(np.float64) + 1e-9)
            for b_o in B_O:
                for b_m in B_M:
                    q = lp.copy()
                    q[:, ORCHARD] += b_o
                    q[:, [7, 8]] -= b_m
                    out.append(q.argmax(1).astype(np.int8))
    return np.stack(out)


S = {}
for seed in SEEDS:
    z = np.load(f"{A}/pruned_proba_cache_noexpens{'' if seed == 42 else f'_seed{seed}'}/proba_pair_compact_m1.npz")
    f = np.load(f"{A}/orchard_verifier_final/features_seed{seed}.npz")
    p_tr, p_ev = f["train_meta"], f["eval_meta"]
    tau = candidate_threshold(p_tr, y_tr)
    x_tr = np.hstack([p_tr, ph_tr, f["train_monthly"], f["train_geometry"], f["train_neighbours"]])
    x_ev = np.hstack([p_ev, ph_ev, f["eval_monthly"], f["eval_geometry"], f["eval_neighbours"]])
    ver, _ = verifier_scores(x_tr, y_tr, p_tr[:, ORCHARD] >= tau, x_ev, p_ev, p_ev[:, ORCHARD] >= tau, seed)
    S[seed] = dict(p=p_ev, blend=make_blend("geo_mean", z["p_xgb"], z["p_cat"])[:, ORCHARD].astype(np.float64),
                   xgb=p_ev[:, ORCHARD].astype(np.float64), ver=ver, argmax=(0.7 * z["p_xgb"] + 0.3 * z["p_cat"]).argmax(1))
print(f"scores ready ({time.time() - T0:.0f}s)", flush=True)

print("\n=== 1. Verifier against the blend")
for seed in SEEDS:
    s = S[seed]
    a, b, lo, hi = paired_ap_ci(y_bin, s["ver"], s["blend"], blocks)
    c, d, lo2, hi2 = paired_ap_ci(y_bin, s["blend"], s["xgb"], blocks)
    print(f"seed {seed}: AP verifier {a:.2f}, blend {b:.2f}: {a - b:+.2f} [{lo:+.2f},{hi:+.2f}] | blend - XGB {c - d:+.2f} [{lo2:+.2f},{hi2:+.2f}]")
    for k in ("xgb", "blend", "ver"):
        print(f"    {k:6s} P at 30/36/50/60/75% R: " + " ".join(f"{precision_at_recall(y_bin, s[k], r):6.2f}" for r in (.30, .36, .50, .60, .75)))

print("\n=== 2. Distance to the nearest training parcel (centroids)")
c = np.load(sys.argv[1])
assert np.array_equal(c["frh04_ids"], ids)
dist = cKDTree(np.vstack([c[f"{r}_xy"] for r in ("frh01", "frh02", "frh03")])).query(c["frh04_xy"])[0] / 1000
print("test parcels within 1 / 5 / 10 / 20 km: " + " / ".join(f"{100 * (dist < k).mean():.1f}%" for k in (1, 5, 10, 20)) + f"; median {np.median(dist):.1f} km")
for km in (0, 5, 10, 20):
    k = dist >= km
    for seed in SEEDS:
        s = S[seed]
        m = classification_metrics(y[k], s["argmax"][k])
        a, b, lo, hi = paired_ap_ci(y_bin[k], s["ver"][k], s["xgb"][k], blocks[k])
        print(f">= {km:2d} km seed {seed:2d}: {k.sum():7,} parcels, {y_bin[k].sum():3d} orchards ({100 * y_bin[k].mean():.2f}%) | accuracy-first acc {m['accuracy']:.2f} "
              f"P {m['orchard_precision']:.1f} R {m['orchard_recall']:.1f} | AP blend {ap(y_bin[k], s['blend'][k]):.2f} XGB {b:.2f} verifier {a:.2f} ({a - b:+.2f} [{lo:+.2f},{hi:+.2f}])")

print("\n=== 3. Orchards without an L1C series (3), found per operating point")
RULES = {"accuracy-first": select_accuracy_first, "orchard-first": select_orchard_first, "acc>=81": lambda r: select_orchard_first(r, min_accuracy=81.0)}
DIAL = {}
for seed in SEEDS:
    DIAL[seed] = dial(seed)
    s, k = S[seed], miss & (y == ORCHARD)
    res = [f"meta {n} {int((cross_fit(DIAL[seed], y, folds, r)[0][k] == ORCHARD).sum())}" for n, r in RULES.items()]
    v = decode(s["p"], s["ver"], threshold_grid(s["ver"]))
    res += [f"verifier {n} {int((cross_fit(v, y, folds, RULES[n])[0][k] == ORCHARD).sum())}" for n in ("accuracy-first", "acc>=81")]
    print(f"seed {seed}: " + ", ".join(res), flush=True)

print("\n=== 4. Labeled blocks needed for calibration (500 draws, scored on the remaining blocks)")
ub, bi = np.unique(blocks, return_inverse=True)
n_b = np.bincount(bi)
o_b = np.bincount(bi, weights=y_bin)
print(f"{len(ub)} blocks, parcels per block median {np.median(n_b):.0f}, orchards per block median {np.median(o_b):.0f}")


def per_block(preds):
    ok = np.stack([np.bincount(bi, weights=p == y) for p in preds])
    tp = np.stack([np.bincount(bi, weights=(p == ORCHARD) & (y == ORCHARD)) for p in preds])
    pr = np.stack([np.bincount(bi, weights=p == ORCHARD) for p in preds])
    return ok, tp, pr


def rates(t, w):
    ok, tp, pr = (x @ w for x in t)
    return 100 * ok / (n_b @ w), 100 * tp / max(o_b @ w, 1), 100 * tp / np.maximum(pr, 1)


def pick(acc, rec, kind):
    key, ok = (acc, rec >= 35) if kind == "accuracy-first" else (rec, acc >= 80.69)
    if not ok.any():
        key, ok = (rec if kind == "accuracy-first" else acc), np.ones_like(ok)
    return int(np.argmax(np.where(ok, key, -1)))


for label, kind, tables in (
        ("meta-classifier, orchard-first (294 decodes)", "orchard-first", {s: per_block(DIAL[s]) for s in SEEDS}),
        ("verifier threshold, accuracy-first", "accuracy-first", {s: per_block(decode(S[s]["p"], S[s]["ver"], threshold_grid(S[s]["ver"]))) for s in SEEDS})):
    print(label)
    for n in (5, 10, 20, 40, 80):
        rng, rows, size = np.random.default_rng(0), [], []
        for _ in range(500):
            w = np.zeros(len(ub))
            w[rng.choice(len(ub), n, replace=False)] = 1
            size.append((n_b @ w, o_b @ w))
            for s in SEEDS:
                k = pick(*rates(tables[s], w)[:2], kind)
                rows.append([r[k] for r in rates(tables[s], 1 - w)])
        r, z = np.array(rows), np.median(size, 0)
        q = np.percentile(r, [5, 50, 95], axis=0)
        print(f"  {n:2d} blocks (median {z[0]:6,.0f} parcels, {z[1]:3.0f} orchards): accuracy {q[1, 0]:.2f} [{q[0, 0]:.2f},{q[2, 0]:.2f}]  recall {q[1, 1]:.1f} [{q[0, 1]:.1f},{q[2, 1]:.1f}]  "
              f"precision {q[1, 2]:.1f} [{q[0, 2]:.1f},{q[2, 2]:.1f}]  | accuracy >= 80.69: {100 * (r[:, 0] >= 80.69).mean():.0f}%  recall >= 35: {100 * (r[:, 1] >= 35).mean():.0f}%", flush=True)
print(f"({time.time() - T0:.0f}s)")
