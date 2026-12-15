"""Same features in one stage vs two stages, on the SAME base (read-only).

Base = arm `noexperts` (metadata + phenology + pretrained L1C networks + ONE L2A network per seed;
caches artifacts/pruned_proba_cache_phenomsclearnoexp{,_seed1,_seed2}).
Single stage = arm `noexpflat` (same base + the verifier's monthly / geometry / neighbour features fed
straight into the meta-classifier; artifacts/pruned_proba_cache_noexpflat{,_seed1,_seed2}).
Two stages = the verifier ("all" arm) on that base, re-fitted here from the cached verifier features in
artifacts/orchard_verifier_noexp/features_seed<s>.npz exactly as scripts/meta/orchard_verifier.py does
(stage_verify, candidate recall 0.90), so that per-parcel scores are available for paired intervals.

Prints orchard AP, precision at fixed recall, and paired 10 km block-bootstrap AP differences
(1000 resamples, seed 0, agricultureai.evaluation.bootstrap.paired_ap_ci).
"""
import sys
import time

import numpy as np
import torch

ROOT = "."
sys.path.insert(0, ROOT + "/src")
from agricultureai.evaluation.bootstrap import paired_ap_ci  # noqa: E402
from agricultureai.meta_features import make_blend  # noqa: E402
from agricultureai.verifier import ORCHARD, ap, candidate_threshold, precision_at_recall, verifier_scores  # noqa: E402

A = ROOT + "/artifacts"
ev = torch.load(A + "/cached_logits_eval.pt", map_location="cpu", weights_only=True)
tr = torch.load(A + "/cached_logits_train.pt", map_location="cpu", weights_only=True)
y_ev, y_tr = ev["labels"].numpy(), tr["labels"].numpy()
folds = np.load(A + "/frh04_spatial_folds.npz")
assert np.array_equal(folds["parcel_ids"], ev["parcel_ids"].numpy())
blocks = folds["blocks"]
y_bin = (y_ev == ORCHARD).astype(np.int8)
ph_tr = np.load(A + "/phenology_train.npz")["features"]
ph_ev = np.load(A + "/phenology_eval.npz")["features"]
RECALLS = (0.30, 0.36, 0.50, 0.60, 0.75)

for seed in (42, 1, 2):
    t0 = time.time()
    sfx = "" if seed == 42 else f"_seed{seed}"
    base = np.load(f"{A}/pruned_proba_cache_phenomsclearnoexp{sfx}/proba_pair_compact_m1.npz")
    flat = np.load(f"{A}/pruned_proba_cache_noexpflat{sfx}/proba_pair_compact_m1.npz")
    s = {
        "base XGB (verifier input)": base["p_xgb"][:, ORCHARD].astype(np.float64),
        "base geo_mean blend": make_blend("geo_mean", base["p_xgb"], base["p_cat"])[:, ORCHARD].astype(np.float64),
        "one stage XGB": flat["p_xgb"][:, ORCHARD].astype(np.float64),
        "one stage geo_mean blend": make_blend("geo_mean", flat["p_xgb"], flat["p_cat"])[:, ORCHARD].astype(np.float64),
    }
    f = np.load(f"{A}/orchard_verifier_noexp/features_seed{seed}.npz")
    p_tr, p_ev = f["train_meta"], f["eval_meta"]
    assert np.allclose(p_ev, base["p_xgb"]), "verifier test-side meta score should be the base XGB m=1 score"
    tau = candidate_threshold(p_tr, y_tr, 0.90)
    cand_tr, cand_ev = p_tr[:, ORCHARD] >= tau, p_ev[:, ORCHARD] >= tau
    x_tr = np.hstack([f["train_meta"], ph_tr, f["train_monthly"], f["train_geometry"], f["train_neighbours"]])
    x_ev = np.hstack([f["eval_meta"], ph_ev, f["eval_monthly"], f["eval_geometry"], f["eval_neighbours"]])
    s["two stages (verifier)"], _ = verifier_scores(x_tr, y_tr, cand_tr, x_ev, p_ev, cand_ev, seed)
    print(f"\n=== seed {seed}: tau {tau:.4f}, frh04 candidates {cand_ev.sum():,} "
          f"({y_bin[cand_ev].sum()} of {y_bin.sum()} orchards); x {x_tr.shape[1]} features ({time.time() - t0:.0f}s)")
    print(f"{'score':28s} {'AP':>6s} " + " ".join(f"P@{int(100 * r)}%R" for r in RECALLS))
    for k, v in s.items():
        print(f"{k:28s} {ap(y_bin, v):6.2f} " + " ".join(f"{precision_at_recall(y_bin, v, r):7.2f}" for r in RECALLS))
    print("paired AP differences (new - old) [95% block-bootstrap CI, 1000 resamples]:")
    for new, old in (("one stage XGB", "base XGB (verifier input)"),
                     ("one stage geo_mean blend", "base geo_mean blend"),
                     ("two stages (verifier)", "base XGB (verifier input)"),
                     ("two stages (verifier)", "one stage XGB"),
                     ("two stages (verifier)", "one stage geo_mean blend")):
        a_new, a_old, lo, hi = paired_ap_ci(y_bin, s[new], s[old], blocks, n_boot=1000, seed=0)
        print(f"  {new} - {old}: {a_new - a_old:+.2f} [{lo:+.2f},{hi:+.2f}]")
    print(f"({time.time() - t0:.0f}s)", flush=True)
