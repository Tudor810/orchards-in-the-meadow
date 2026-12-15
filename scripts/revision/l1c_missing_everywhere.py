"""Effect of a missing L1C series measured on every test orchard (post hoc).

Only 151 test parcels (3 orchards) lack an L1C series. Here the final meta-classifier (51 features, m = 1) is refitted
per seed and applied to frh04 twice: as it is (must reproduce the stored probabilities) and with the L1C-network
features of every parcel set to missing, which is what the model sees for a parcel without an L1C series. The last
lines give the fallback: the stored meta-classifier trained without the L1C-network features (one L2A network per seed).

  PYTHONPATH=src .venv/Scripts/python.exe scripts/revision/l1c_missing_everywhere.py
"""
import time
from pathlib import Path

import numpy as np

from agricultureai.evaluation.bootstrap import paired_ap_ci
from agricultureai.evaluation.selection_protocol import bootstrap_metric_samples, classification_metrics, percentile_ci
from agricultureai.meta_features import make_blend
from agricultureai.meta_training import fit_predict, load_features
from agricultureai.verifier import ap

ART, ORCHARD = Path("artifacts"), 5
ens = ART / "checkpoints/msresnet_l2a_clear_ens3"
KEYS = ("accuracy", "orchard_recall", "orchard_precision")


def load(split):
    return load_features(ART / f"cached_logits_{split}.pt", [("pheno", ART / f"phenology_{split}.npz"),
                                                             ("msens", ens / f"logits_{split}.npz")], ("l3_raw", "cereal"))


x_tr, y_tr, names = load("train")
x_ev, y, _ = load("eval")
assert x_tr.shape[1] == x_ev.shape[1] == 51
before = np.isnan(x_ev).sum(0)
l1c = [i for i, n in enumerate(names) if before[i] == 151 and not n.startswith(("pheno", "msens"))]
print(f"{len(l1c)} L1C-network features: " + ", ".join(names[i] for i in l1c))
assert len(l1c) == 19
masked = x_ev.copy()
masked[:, l1c] = np.nan
blocks = np.load(ART / "frh04_spatial_folds.npz")["blocks"]
y_bin = (y == ORCHARD).astype(np.int8)
for seed in (42, 1, 2):
    t0 = time.time()
    p_xgb, p_cat, _ = fit_predict(x_tr, y_tr, np.vstack([x_ev, masked]), m=1.0, seed=seed)
    n, ref = len(x_ev), np.load(ART / f"pruned_proba_cache_noexpens{'' if seed == 42 else f'_seed{seed}'}/proba_pair_compact_m1.npz")
    same = max(np.abs(p_xgb[:n] - ref["p_xgb"]).max(), np.abs(p_cat[:n] - ref["p_cat"]).max())
    pred = {k: (0.7 * p_xgb[s] + 0.3 * p_cat[s]).argmax(1) for k, s in (("as is", slice(0, n)), ("missing", slice(n, None)))}
    boot = bootstrap_metric_samples(y, pred, n_boot=2000, seed=0, groups=blocks, keys=KEYS)
    s = {k: make_blend("geo_mean", p_xgb[v], p_cat[v])[:, ORCHARD].astype(np.float64) for k, v in (("as is", slice(0, n)), ("missing", slice(n, None)))}
    a, b, lo, hi = paired_ap_ci(y_bin, s["missing"], s["as is"], blocks)
    print(f"seed {seed} ({time.time() - t0:.0f}s), largest difference to the stored probabilities {same:.1e}")
    for k in pred:
        m = classification_metrics(y, pred[k])
        print(f"  {k:8s} " + "  ".join(f"{q} {m[q]:.2f}" for q in KEYS) + f"  orchards found {int(((pred[k] == ORCHARD) & (y == ORCHARD)).sum())}")
    d = {q: boot["missing"][q] - boot["as is"][q] for q in KEYS}
    print("  missing - as is: " + "  ".join(f"{q} {v.mean():+.2f} [{percentile_ci(v)[0]:+.2f},{percentile_ci(v)[1]:+.2f}]" for q, v in d.items())
          + f"  AP {b:.2f} -> {a:.2f} ({a - b:+.2f} [{lo:+.2f},{hi:+.2f}])", flush=True)
for seed in (42, 1, 2):
    z = np.load(ART / f"pruned_proba_cache_l2anet{'' if seed == 42 else f'_seed{seed}'}/proba_pair_compact_m1.npz")
    m = classification_metrics(y, (0.7 * z["p_xgb"] + 0.3 * z["p_cat"]).argmax(1))
    print(f"fallback seed {seed} " + "  ".join(f"{q} {m[q]:.2f}" for q in KEYS)
          + f"  AP {ap(y_bin, make_blend('geo_mean', z['p_xgb'], z['p_cat'])[:, ORCHARD].astype(np.float64)):.2f}", flush=True)
