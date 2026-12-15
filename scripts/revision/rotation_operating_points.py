"""Block-bootstrap CIs for orchard precision and recall in every rotation region
(rotation-safe arm B, seed 42; read-only).

Same protocol as artifacts/rotation/run_rotation.sh -> scripts/meta/evaluate_meta_protocol.py: decode grid
m in {1,2,3} x 2 blends x 7 orchard biases x 7 meadow biases, cross-fitting over the held-out region's own
5 spatial folds (artifacts/rotation/folds_<R>.npz), 2000 block resamples (seed 0).
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = "."
sys.path.insert(0, ROOT + "/src")
from agricultureai.evaluation.meta_protocol import config_grid  # noqa: E402
from agricultureai.evaluation.selection_protocol import (  # noqa: E402
    SELECTION_RULES, bootstrap_metric_samples, classification_metrics, confusion, cross_fit, percentile_ci)

R = ROOT + "/artifacts/rotation"
ORCH = 5
args = SimpleNamespace(multipliers="1,2,3", layout="compact", blends="geo_mean,arith_xgb0.7",
                       orchard_biases="0,0.5,1,1.5,2,2.5,3", meadow_biases="0,0.25,0.5,0.75,1,1.5,2")
KEYS = ("accuracy", "orchard_precision", "orchard_recall")
for region in ("frh01", "frh02", "frh03", "frh04"):
    t0 = time.time()
    ids = torch.load(f"{R}/ids_{region}.pt", map_location="cpu", weights_only=True)
    y = ids["labels"].numpy().astype(np.int64)
    fz = np.load(f"{R}/folds_{region}.npz")
    assert np.array_equal(fz["parcel_ids"], ids["parcel_ids"].numpy())
    _, preds, _ = config_grid(Path(f"{R}/{region}/proba_B"), args)
    cf = {name: cross_fit(preds, y, fz["folds"], rule)[0] for name, rule in SELECTION_RULES.items()
          if name != "closest_stretch"}
    boot = bootstrap_metric_samples(y, cf, n_boot=2000, seed=0, groups=fz["blocks"], keys=KEYS)
    for name, p in cf.items():
        m = classification_metrics(y, p)
        cm = confusion(y, p)
        tp = int(cm[ORCH, ORCH]); fp = int(cm[:, ORCH].sum()) - tp
        print(f"{region} B seed 42 {name:15s} " + "  ".join(
            f"{k.replace('orchard_', 'orch ')} {m[k]:.2f} [{percentile_ci(boot[name][k])[0]:.2f},{percentile_ci(boot[name][k])[1]:.2f}]"
            for k in KEYS) + f" | orchards {int((y == ORCH).sum())} TP {tp} FP {fp} ({time.time() - t0:.0f}s)", flush=True)
