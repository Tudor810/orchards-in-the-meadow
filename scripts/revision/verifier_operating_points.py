"""The verifier's operating points with block-bootstrap CIs and counts, and its
sensitivity to the candidate threshold (tau) and to the decision threshold (read-only).

Final design: verifier features cached in artifacts/orchard_verifier_final/features_seed<s>.npz (out-of-fold
meta scores on frh01-frh03, the noexpens XGBoost m=1 score on frh04). The verifier ("all" arm) is re-fitted
here exactly as scripts/meta/orchard_verifier.py stage_verify does, for candidate recall 0.80/0.85/0.90/0.95
(0.90 = the frozen design). Decision thresholds: threshold_grid + cross_fit over the 5 spatial folds, as in
the paper. CIs: 2000 block resamples (seed 0) of the cross-fitted predictions; AP: paired_ap_ci (1000).

Usage: python verifier_operating_points.py SEED
"""
import sys
import time
from functools import partial

import numpy as np
import torch

ROOT = "."
sys.path.insert(0, ROOT + "/src")
from agricultureai.evaluation.bootstrap import paired_ap_ci  # noqa: E402
from agricultureai.evaluation.selection_protocol import (  # noqa: E402
    bootstrap_metric_samples, classification_metrics, confusion, cross_fit, percentile_ci,
    select_accuracy_first, select_orchard_first)
from agricultureai.verifier import (  # noqa: E402
    ORCHARD, ap, candidate_threshold, decode, precision_at_recall, threshold_grid, verifier_scores)

seed = int(sys.argv[1])
A = ROOT + "/artifacts"
t0 = time.time()
ev = torch.load(A + "/cached_logits_eval.pt", map_location="cpu", weights_only=True)
tr = torch.load(A + "/cached_logits_train.pt", map_location="cpu", weights_only=True)
y_ev, y_tr = ev["labels"].numpy(), tr["labels"].numpy()
fz = np.load(A + "/frh04_spatial_folds.npz")
assert np.array_equal(fz["parcel_ids"], ev["parcel_ids"].numpy())
folds, blocks = fz["folds"], fz["blocks"]
y_bin = (y_ev == ORCHARD).astype(np.int8)
f = np.load(f"{A}/orchard_verifier_final/features_seed{seed}.npz")
ph_tr = np.load(A + "/phenology_train.npz")["features"]
ph_ev = np.load(A + "/phenology_eval.npz")["features"]
p_tr, p_ev = f["train_meta"], f["eval_meta"]
x_tr = np.hstack([p_tr, ph_tr, f["train_monthly"], f["train_geometry"], f["train_neighbours"]])
x_ev = np.hstack([p_ev, ph_ev, f["eval_monthly"], f["eval_geometry"], f["eval_neighbours"]])
meta = p_ev[:, ORCHARD].astype(np.float64)
RULES = {"accuracy-first": select_accuracy_first,
         "acc>=81 max orchard": lambda r: select_orchard_first(r, min_accuracy=81.0)}
KEYS = ("accuracy", "orchard_precision", "orchard_recall", "orchard_f1")
RECALLS = (0.30, 0.36, 0.50, 0.60, 0.75)


def counts(pred):
    cm = confusion(y_ev, pred)
    tp = int(cm[ORCHARD, ORCHARD]); fp = int(cm[:, ORCHARD].sum()) - tp; fn = int(cm[ORCHARD].sum()) - tp
    return tp, fp, fn


print(f"=== seed {seed} (loaded in {time.time() - t0:.0f}s); meta score AP {ap(y_bin, meta):.2f}")
scores = {}
print("Candidate-threshold sensitivity (tau = quantile of out-of-fold training orchard scores):")
print(f"{'cand. recall':12s} {'tau':>7s} {'frh04 cand.':>11s} {'share':>6s} {'orch. in cand.':>14s} "
      f"{'AP':>6s} {'AP diff [95% CI]':>22s} {'acc-first acc/P/R':>20s} {'acc>=81 P/R':>12s}")
for rec in (0.80, 0.85, 0.90, 0.95):
    tau = candidate_threshold(p_tr, y_tr, rec)
    c_tr, c_ev = p_tr[:, ORCHARD] >= tau, p_ev[:, ORCHARD] >= tau
    s, _ = verifier_scores(x_tr, y_tr, c_tr, x_ev, p_ev, c_ev, seed)
    scores[rec] = s
    a_new, a_old, lo, hi = paired_ap_ci(y_bin, s, meta, blocks, n_boot=1000, seed=0)
    preds = decode(p_ev, s, threshold_grid(s))
    m1 = classification_metrics(y_ev, cross_fit(preds, y_ev, folds, RULES["accuracy-first"])[0])
    m2 = classification_metrics(y_ev, cross_fit(preds, y_ev, folds, RULES["acc>=81 max orchard"])[0])
    print(f"{rec:12.2f} {tau:7.4f} {int(c_ev.sum()):11,} {100 * c_ev.mean():5.1f}% "
          f"{int(y_bin[c_ev].sum()):5d} ({100 * y_bin[c_ev].sum() / y_bin.sum():4.1f}%) {a_new:6.2f} "
          f"{a_new - a_old:+7.2f} [{lo:+.2f},{hi:+.2f}]   {m1['accuracy']:.2f}/{m1['orchard_precision']:.1f}/{m1['orchard_recall']:.1f}"
          f"   {m2['orchard_precision']:.1f}/{m2['orchard_recall']:.1f}  ({time.time() - t0:.0f}s)", flush=True)

ver = scores[0.90]
print("\nDecision-threshold sensitivity: precision at fixed orchard recall (threshold-free)")
print(f"{'score':16s} " + " ".join(f"P@{int(100 * r)}%R" for r in RECALLS))
for name, s in (("meta score", meta), ("meta + verifier", ver)):
    print(f"{name:16s} " + " ".join(f"{precision_at_recall(y_bin, s, r):7.2f}" for r in RECALLS))

print("\nCross-fitted operating points (frozen design, candidate recall 0.90), 95% CIs over 2000 block resamples:")
cf = {}
for name, s in (("meta score", meta), ("meta + verifier", ver)):
    preds = decode(p_ev, s, threshold_grid(s))
    for rname, rule in RULES.items():
        cf[f"{name} | {rname}"] = cross_fit(preds, y_ev, folds, rule)[0]
boot = bootstrap_metric_samples(y_ev, cf, n_boot=2000, seed=0, groups=blocks, keys=KEYS)
for k, p in cf.items():
    m = classification_metrics(y_ev, p)
    tp, fp, fn = counts(p)
    print(f"  {k:38s} " + "  ".join(
        f"{kk.replace('orchard_', 'orch ')} {m[kk]:.2f} [{percentile_ci(boot[k][kk])[0]:.2f},{percentile_ci(boot[k][kk])[1]:.2f}]"
        for kk in KEYS) + f" | TP {tp} FP {fp} FN {fn}")
print("Paired differences, verifier - meta score:")
for rname in RULES:
    a, b = f"meta + verifier | {rname}", f"meta score | {rname}"
    print(f"  {rname:20s} " + "  ".join(
        f"{kk.replace('orchard_', 'orch ')} {np.mean(boot[a][kk] - boot[b][kk]):+.2f} "
        f"[{percentile_ci(boot[a][kk] - boot[b][kk])[0]:+.2f},{percentile_ci(boot[a][kk] - boot[b][kk])[1]:+.2f}]"
        for kk in KEYS))
print("Point differences: " + "; ".join(
    f"{rname}: " + ", ".join(f"{kk.replace('orchard_', 'orch ')} {classification_metrics(y_ev, cf[f'meta + verifier | {rname}'])[kk] - classification_metrics(y_ev, cf[f'meta score | {rname}'])[kk]:+.2f}" for kk in KEYS)
    for rname in RULES))

print("\nAccuracy-first rule, orchard-recall floor (fixed in advance at 35%):")
for floor in (30.0, 35.0, 40.0, 45.0, 50.0):
    row = []
    for name, s in (("meta", meta), ("verifier", ver)):
        preds = decode(p_ev, s, threshold_grid(s))
        m = classification_metrics(y_ev, cross_fit(preds, y_ev, folds, partial(select_accuracy_first, min_orchard_recall=floor))[0])
        row.append(f"{name} acc {m['accuracy']:.2f} P {m['orchard_precision']:.1f} R {m['orchard_recall']:.1f}")
    print(f"  floor {floor:4.1f}%: " + " | ".join(row))
print(f"({time.time() - t0:.0f}s)")
