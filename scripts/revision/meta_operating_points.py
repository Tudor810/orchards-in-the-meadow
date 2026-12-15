"""Block-bootstrap CIs for orchard precision / recall at the meta-classifier's
three operating points, with absolute counts, and sensitivity of the cross-fitted operating point to the
selection-rule floors (read-only; final arm = artifacts/pruned_proba_cache_noexpens{,_seed1,_seed2}).

Reproduces scripts/meta/evaluate_meta_protocol.py: the 294-config decode grid (config_grid), cross-fitting
over the 5 spatial folds of artifacts/frh04_spatial_folds.npz, 2000 block resamples (seed 0) of the
cross-fitted predictions (bootstrap_metric_samples, groups = 10 km blocks), percentile CIs.
"""
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = "."
sys.path.insert(0, ROOT + "/src")
from agricultureai.evaluation.meta_protocol import config_grid, describe  # noqa: E402
from agricultureai.evaluation.selection_protocol import (  # noqa: E402
    SELECTION_RULES, bootstrap_metric_samples, classification_metrics, confusion, cross_fit, percentile_ci,
    select_accuracy_first, select_orchard_first)

A = ROOT + "/artifacts"
ORCH = 5
ev = torch.load(A + "/cached_logits_eval.pt", map_location="cpu", weights_only=True)
y = ev["labels"].numpy().astype(np.int64)
fz = np.load(A + "/frh04_spatial_folds.npz")
assert np.array_equal(fz["parcel_ids"], ev["parcel_ids"].numpy())
folds, blocks = fz["folds"], fz["blocks"]
args = SimpleNamespace(multipliers="1,2,3", layout="compact", blends="geo_mean,arith_xgb0.7",
                       orchard_biases="0,0.5,1,1.5,2,2.5,3", meadow_biases="0,0.25,0.5,0.75,1,1.5,2")
KEYS = ("accuracy", "orchard_precision", "orchard_recall", "orchard_f1")


def counts(pred):
    cm = confusion(y, pred)
    tp = int(cm[ORCH, ORCH]); fp = int(cm[:, ORCH].sum()) - tp; fn = int(cm[ORCH].sum()) - tp
    return tp, fp, fn


for seed in (42, 1, 2):
    t0 = time.time()
    sfx = "" if seed == 42 else f"_seed{seed}"
    configs, preds, _ = config_grid(Path(f"{A}/pruned_proba_cache_noexpens{sfx}"), args)
    print(f"\n=== final (noexpens) seed {seed}: {len(configs)} decode configs")
    cf = {}
    for name, rule in SELECTION_RULES.items():
        cf[name], chosen = cross_fit(preds, y, folds, rule)
    boot = bootstrap_metric_samples(y, cf, n_boot=2000, seed=0, groups=blocks, keys=KEYS)
    for name in SELECTION_RULES:
        m = classification_metrics(y, cf[name])
        tp, fp, fn = counts(cf[name])
        print(f"  {name:16s} " + "  ".join(
            f"{k.replace('orchard_', 'orch ')} {m[k]:.2f} [{percentile_ci(boot[name][k])[0]:.2f},{percentile_ci(boot[name][k])[1]:.2f}]"
            for k in KEYS) + f" | TP {tp} FP {fp} FN {fn}")
    # sensitivity of the cross-fitted operating point to the rule floors (fixed in advance at 35% / 80.69%)
    print("  accuracy-first, orchard-recall floor:")
    for floor in (30.0, 35.0, 40.0, 45.0, 50.0):
        p, ch = cross_fit(preds, y, folds, partial(select_accuracy_first, min_orchard_recall=floor))
        m = classification_metrics(y, p)
        print(f"    floor {floor:4.1f}%: acc {m['accuracy']:.2f} orch P {m['orchard_precision']:.1f} "
              f"R {m['orchard_recall']:.1f} F1 {m['orchard_f1']:.1f} | distinct fold picks {len(set(ch))}")
    print("  orchard-first, accuracy floor:")
    for floor in (80.5, 80.69, 81.0, 81.5, 82.0):
        p, ch = cross_fit(preds, y, folds, partial(select_orchard_first, min_accuracy=floor))
        m = classification_metrics(y, p)
        print(f"    floor {floor:5.2f}%: acc {m['accuracy']:.2f} orch P {m['orchard_precision']:.1f} "
              f"R {m['orchard_recall']:.1f} F1 {m['orchard_f1']:.1f} | distinct fold picks {len(set(ch))}")
    print(f"  ({time.time() - t0:.0f}s)", flush=True)
