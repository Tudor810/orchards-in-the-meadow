"""Intervals that combine spatial-block and seed variability (accuracy-first headline numbers).

For each system and metric:
  per seed      the paper's 95% block-bootstrap interval for that seed (same block draws as the logs: rng 0)
  seed sd       standard deviation of the three per-seed point estimates
  mean-of-seeds block bootstrap of the three-seed mean (same blocks for all seeds in a replicate): spatial
                uncertainty of the reported mean, seeds held fixed
  pooled        each replicate draws one seed at random (rng 1) and one block resample: spatial + seed
                uncertainty of a single training run
Systems: meta-classifier at the accuracy-first point (every fold picks the default decode: arith_xgb0.7 blend,
m = 1, no biases, so the cross-fitted labels are that decode's argmax), meta score alone and meta + verifier
at their cross-fitted accuracy-first thresholds (saved by verifier_variants.py), and orchard AP
(meta: geo_mean blend at m = 1, as in paired_ap_ci.py; verifier: 1 + verifier probability on candidates).
Run from the repo root:  .venv/Scripts/python.exe <this file> artifacts/revision
"""

import sys
from pathlib import Path

import numpy as np
import torch

from agricultureai.evaluation.bootstrap import block_resample_weights, ranking, weighted_ap
from agricultureai.meta_features import geometric_mean_probs, weighted_arithmetic_probs

ORCH = 5
SEEDS = (42, 1, 2)
out_dir = Path(sys.argv[1])
y = torch.load("artifacts/cached_logits_eval.pt", map_location="cpu", weights_only=True)["labels"].numpy()
blocks = np.load("artifacts/frh04_spatial_folds.npz")["blocks"]
yo = (y == ORCH).astype(float)


def sfx(s):
    return "" if s == 42 else f"_seed{s}"


preds, scores = {"meta-classifier (Table 2)": [], "meta score alone (Table 4)": [], "meta + verifier (Tables 2, 4)": []}, {
    "AP meta-classifier (geo_mean, m=1)": [], "AP meta score XGB m=1 (Table 4 base)": [], "AP meta + verifier": []}
for s in SEEDS:
    z = np.load(f"artifacts/pruned_proba_cache_noexpens{sfx(s)}/proba_pair_compact_m1.npz")
    preds["meta-classifier (Table 2)"].append(weighted_arithmetic_probs(z["p_xgb"], z["p_cat"], weight_a=0.7).argmax(1))
    scores["AP meta-classifier (geo_mean, m=1)"].append(geometric_mean_probs(z["p_xgb"], z["p_cat"])[:, ORCH].astype(np.float64))
    v = np.load(out_dir / f"verifier_variants_scores_seed{s}.npz")
    preds["meta score alone (Table 4)"].append(v["cf_meta_accfirst"])
    preds["meta + verifier (Tables 2, 4)"].append(v["cf_verifier_accfirst"])
    scores["AP meta score XGB m=1 (Table 4 base)"].append(v["meta"])
    scores["AP meta + verifier"].append(v["score_paper"])


def label_metrics(p, w):
    hit = (p == y)
    tp = w @ (yo * (p == ORCH))
    return np.array([100 * (w @ hit) / w.sum(), 100 * tp / (w @ yo), 100 * tp / max(w @ (p == ORCH), 1e-12)])


rng_seed = np.random.default_rng(1)
for n_boot, items, fn, names in ((2000, preds, label_metrics, ("accuracy", "orchard recall", "orchard precision")),
                                 (1000, scores, None, ("AP",))):
    W = block_resample_weights(blocks, n_boot, 0)
    pick = rng_seed.integers(0, 3, n_boot)
    for name, per_seed in items.items():
        if fn is None:
            ranks = [ranking(sc) for sc in per_seed]
            f = lambda i, w: np.array([weighted_ap(ranks[i], yo, w)])
        else:
            f = lambda i, w: fn(per_seed[i], w)
        one = np.ones_like(yo)
        point = np.array([f(i, one) for i in range(3)])                       # (3, k)
        boot = np.array([[f(i, w) for i in range(3)] for w in W])               # (B, 3, k)
        pooled = boot[np.arange(n_boot), pick]                                  # (B, k)
        print(f"\n{name}  ({n_boot} block resamples)")
        for k, mname in enumerate(names):
            per = "; ".join(f"seed {s} {point[i, k]:.2f} [{np.percentile(boot[:, i, k], 2.5):.2f}, "
                            f"{np.percentile(boot[:, i, k], 97.5):.2f}]" for i, s in enumerate(SEEDS))
            mean_ci = np.percentile(boot[:, :, k].mean(1), [2.5, 97.5])
            pool_ci = np.percentile(pooled[:, k], [2.5, 97.5])
            print(f"  {mname:18s} {per}")
            print(f"  {'':18s} mean {point[:, k].mean():.2f}, seed sd {point[:, k].std(ddof=1):.2f} | "
                  f"mean-of-seeds CI [{mean_ci[0]:.2f}, {mean_ci[1]:.2f}] | pooled seed+block CI "
                  f"[{pool_ci[0]:.2f}, {pool_ci[1]:.2f}] (width {pool_ci[1] - pool_ci[0]:.2f} vs seed-42 "
                  f"{np.percentile(boot[:, 0, k], 97.5) - np.percentile(boot[:, 0, k], 2.5):.2f})")
