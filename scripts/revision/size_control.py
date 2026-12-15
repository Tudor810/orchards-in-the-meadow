"""Size-matched leakage control, full run (three seeds, m = 1, 2, 3).

The final meta-classifier (arm ``noexpens``: 51 features, XGBoost + CatBoost) trained on one of the five 10 km
block folds of each training region, about the size of one frh04 out-of-fold training set (arm ``noexpensoof``).
Network outputs are in-sample, as for the full model. Fold 0 is the control; folds 1-4 (seed 42, m = 1) check that
the result does not hinge on that subsample. Writes new proba dirs only; existing files are skipped, so it resumes.

Run from the repository root: python scripts/revision/size_control.py
Then: evaluate_meta_protocol.py / paired_ap_ci.py on artifacts/pruned_proba_cache_noexpenssub*.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from agricultureai.meta_training import fit_predict, load_features

ART = Path("artifacts")
ENS = ART / "checkpoints/msresnet_l2a_clear_ens3"
REGIONS = ("frh01", "frh02", "frh03")
DROP = ("l3_raw", "cereal")
ORCHARD = 5

x_tr, y_tr, _ = load_features(ART / "cached_logits_train.pt", [("pheno", ART / "phenology_train.npz"), ("msens", ENS / "logits_train.npz")], DROP)
x_ev, y_ev, _ = load_features(ART / "cached_logits_eval.pt", [("pheno", ART / "phenology_eval.npz"), ("msens", ENS / "logits_eval.npz")], DROP)
assert x_tr.shape[1] == x_ev.shape[1] == 51, (x_tr.shape, x_ev.shape)
fold_files = [np.load(ART / f"rotation/folds_{r}.npz") for r in REGIONS]
folds = np.concatenate([z["folds"] for z in fold_files])
ids = torch.load(ART / "cached_logits_train.pt", map_location="cpu", weights_only=True)["parcel_ids"].numpy()
assert np.array_equal(np.concatenate([z["parcel_ids"] for z in fold_files]), ids), "fold files do not match the train cache"

jobs = [(seed, m, 0) for seed in (42, 1, 2) for m in (1, 2, 3)] + [(42, 1, k) for k in (1, 2, 3, 4)]
for seed, m, fold in jobs:
    name = "noexpenssub" + (f"_fold{fold}" if fold else "") + ("" if seed == 42 else f"_seed{seed}")
    out = ART / f"pruned_proba_cache_{name}/proba_pair_compact_m{m}.npz"
    if out.exists():
        print(f"skip {out}", flush=True)
        continue
    out.parent.mkdir(exist_ok=True)
    keep = folds == fold
    t0 = time.time()
    p_xgb, p_cat, _ = fit_predict(x_tr[keep], y_tr[keep], x_ev, m=float(m), seed=seed)
    meta = {"train_on": f"cache fold {fold}", "seed": seed, "extras": ["pheno", "msens"], "m": m,
            "n_train": int(keep.sum()), "n_train_orchards": int((y_tr[keep] == ORCHARD).sum())}
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, p_xgb=p_xgb.astype(np.float32), p_cat=p_cat.astype(np.float32), variant=json.dumps(meta))
    tmp.replace(out)
    print(f"DONE {name} m={m}: {meta['n_train']:,} parcels, {meta['n_train_orchards']} orchards ({time.time() - t0:.0f}s)", flush=True)
print("ALL FINISHED", flush=True)
