"""Intervals and counts for the verifier in the region rotation (Reviewer 1, comment 1.2; post hoc).

Repeats the verify stage of scripts/rotation/region_rotation.py (variant B plus the verifier) for the four regions and
three seeds, asserts that it reproduces the stored logs/rotation/<region>/verify*.json, and adds 95% block-bootstrap
intervals (2,000 resamples) and counts for orchard precision and recall, with and without the verifier, and their paired
differences.

  PYTHONPATH=src .venv/Scripts/python.exe scripts/revision/rotation_verifier_intervals.py
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, "scripts/rotation")
import region_rotation  # noqa: E402
from region_rotation import REGIONS, region_blocks, sfx  # noqa: E402

from agricultureai.evaluation.selection_protocol import (  # noqa: E402
    bootstrap_metric_samples, classification_metrics, cross_fit, percentile_ci, select_accuracy_first, select_orchard_first)
from agricultureai.verifier import ORCHARD, decode, geometry, monthly_means, neighbour_context, threshold_grid, verifier_scores  # noqa: E402

T0, WORK = time.time(), Path("artifacts/rotation")
region_rotation.args_global = SimpleNamespace(work_dir=WORK)  # the helper reads its folder from the parsed arguments
KEYS = ("accuracy", "orchard_precision", "orchard_recall")
RULES = {"accuracy-first": select_accuracy_first, "acc>=81": lambda r: select_orchard_first(r, min_accuracy=81.0)}
fixed, base = {}, region_blocks("frh04")  # labels and phenology are the same in every fold
for r in REGIONS:
    store = np.load(f"artifacts/series_store/{r}.npz")
    b, geo = base[r], geometry(r, store["parcel_ids"])
    fixed[r] = dict(y=b["y"], pheno=b["pheno"], monthly=monthly_means(store), geo=geo)
print(f"features ready ({time.time() - T0:.0f}s)", flush=True)

ci = lambda v: "[{:+.2f},{:+.2f}]".format(*percentile_ci(v))  # noqa: E731
ci0 = lambda v: "[{:.2f},{:.2f}]".format(*percentile_ci(v))  # noqa: E731
for test in REGIONS:
    train, y = [r for r in REGIONS if r != test], fixed[test]["y"]
    fz = np.load(WORK / f"folds_{test}.npz")
    for seed in (42, 1, 2):
        oof = np.load(WORK / test / f"oof_B{sfx(seed)}.npz")
        p_ev = np.load(WORK / test / f"proba_B{sfx(seed)}" / "proba_pair_compact_m1.npz")["p_xgb"]
        x = {}
        for r in REGIONS:
            f, p = fixed[r], p_ev if r == test else oof[r]
            x[r] = np.hstack([p, f["pheno"], f["monthly"], f["geo"][:, 2:].astype(np.float32), neighbour_context(f["geo"][:, :2], p)])
        y_tr, p_tr = np.concatenate([fixed[r]["y"] for r in train]), np.vstack([oof[r] for r in train])
        tau = float(np.quantile(p_tr[y_tr == ORCHARD, ORCHARD], 0.10))
        ver, _ = verifier_scores(np.vstack([x[r] for r in train]), y_tr, p_tr[:, ORCHARD] >= tau, x[test], p_ev, p_ev[:, ORCHARD] >= tau, seed)
        ref = json.loads((Path("logs/rotation") / test / f"verify{sfx(seed)}.json").read_text())
        pred = {}
        for name, s in (("meta", p_ev[:, ORCHARD].astype(np.float64)), ("verifier", ver)):
            rows = decode(p_ev, s, threshold_grid(s))
            for rn, rule in RULES.items():
                pred[name, rn] = cross_fit(rows, y, fz["folds"], rule)[0]
                m = classification_metrics(y, pred[name, rn])
                assert all(abs(m[k] - ref[name][rn][k]) < 1e-6 for k in KEYS), (test, seed, name, rn, m, ref[name][rn])
        boot = bootstrap_metric_samples(y, pred, n_boot=2000, seed=0, groups=fz["blocks"], keys=KEYS)
        print(f"{test} seed {seed}: {int((y == ORCHARD).sum())} orchards; stored results reproduced ({time.time() - T0:.0f}s)")
        for rn in RULES:
            for name in ("meta", "verifier"):
                p, m = pred[name, rn], classification_metrics(y, pred[name, rn])
                tp = int(((p == ORCHARD) & (y == ORCHARD)).sum())
                print(f"  {rn:14s} {name:8s} " + "  ".join(f"{k} {m[k]:.2f} {ci0(boot[name, rn][k])}" for k in KEYS) + f" | TP {tp} FP {int((p == ORCHARD).sum()) - tp}")
            d = {k: boot["verifier", rn][k] - boot["meta", rn][k] for k in KEYS}
            print(f"  {rn:14s} verifier - meta " + "  ".join(f"{k} {v.mean():+.2f} {ci(v)}" for k, v in d.items()), flush=True)
