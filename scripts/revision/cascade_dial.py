"""The four-tier cascade given the same decision dial and out-of-sample selection as the other systems.

Read-only. The cascade's 9-class probabilities are recomposed from its cached branch outputs in
artifacts/cached_logits_eval.pt exactly as agricultureai.pipeline.decode_predictions does (soft routing,
identity temperatures, routing gate tau = 0.05: `compute_model_metrics.py --models cascade`, 79.66% / 21.2%;
the live 8-view run in logs/run_cascade_eval.log gives 79.65% / 21.74%). Then:
  * orchard AP of the cascade's orchard probability, paired against the final meta-classifier
    (geo-mean blend, m = 1, as Table 2) with 1000 block resamples (rng 0);
  * dial A: the meta-classifier's orchard / meadow log-biases (b_o in 0..3 step 0.5, b_m in
    {0,.25,.5,.75,1,1.5,2}; 49 decodes) on the cascade's probabilities;
  * dial B: dial A x L3 temperature t3 in {1,3,10} x routing gate tau in {0.01,0.05,0.1} (441 decodes);
  each cross-fitted over the 5 spatial folds with the paper's three selection rules.
Run from the repository root:  PYTHONPATH=src .venv/Scripts/python.exe cascade_dial.py
"""
import time

import numpy as np
import torch

from agricultureai.evaluation.bootstrap import paired_ap_ci
from agricultureai.evaluation.selection_protocol import (SELECTION_RULES, classification_metrics, confusion, cross_fit)
from agricultureai.meta_features import geometric_mean_probs
from agricultureai.pipeline import (CEREAL_LOCAL_TO_GLOBAL, GLOBAL_CORN, GLOBAL_RAPESEED, L2B_ANOMALY_LOCAL,
                                    L2B_GRASS_LOCAL, L3_LOCAL_TO_GLOBAL, MEADOW_GLOBAL_IDS, NUM_GLOBAL_CLASSES,
                                    SUPER_CEREAL_GROUP, SUPER_CORN, SUPER_GRASSLAND_GROUP, SUPER_RAPESEED)

T0 = time.time()
ORCH = 5
ev = torch.load("artifacts/cached_logits_eval.pt", map_location="cpu", weights_only=True)
y = ev["labels"].numpy()
folds = np.load("artifacts/frh04_spatial_folds.npz")
assert np.array_equal(folds["parcel_ids"], ev["parcel_ids"].numpy())
CEREAL_COLS = [CEREAL_LOCAL_TO_GLOBAL[i] for i in range(len(CEREAL_LOCAL_TO_GLOBAL))]
L3_COLS = [L3_LOCAL_TO_GLOBAL[i] for i in range(len(L3_LOCAL_TO_GLOBAL))]


def cascade_probs(t3=1.0, tau=0.05):
    """Probability part of agricultureai.pipeline.decode_predictions (t1 = t2b = t2c = 1)."""
    e = ev
    n = e["l1_logits"].size(0)
    probs = e["l1_logits"].new_zeros((n, NUM_GLOBAL_CLASSES))
    l1 = torch.softmax(e["l1_logits"], dim=1)
    p_cereal, p_grass = l1[:, SUPER_CEREAL_GROUP], l1[:, SUPER_GRASSLAND_GROUP]
    probs[:, GLOBAL_RAPESEED] = l1[:, SUPER_RAPESEED]
    probs[:, GLOBAL_CORN] = l1[:, SUPER_CORN]
    probs[:, CEREAL_COLS] = torch.softmax(e["l2a_logits"], 1) * (p_cereal * (p_cereal > tau)).unsqueeze(1)
    l2b = torch.softmax(e["l2b_logits"], 1)
    grass = p_grass * (p_grass > tau)
    g_path, a_mass = grass * l2b[:, L2B_GRASS_LOCAL], grass * l2b[:, L2B_ANOMALY_LOCAL]
    probs[:, list(MEADOW_GLOBAL_IDS)] = torch.softmax(e["l2c_logits"], 1) * (g_path * (g_path > tau)).unsqueeze(1)
    probs[:, L3_COLS] += torch.softmax(-e["l3_distances"] / t3, 1) * (a_mass * (a_mass > tau)).unsqueeze(1)
    return probs.numpy().astype(np.float64)


def biased_argmax(p, b_o, b_m):
    lp = np.log(p + 1e-9)
    lp[:, ORCH] += b_o
    lp[:, list(MEADOW_GLOBAL_IDS)] -= b_m
    return lp.argmax(1).astype(np.int8)


p0 = cascade_probs()
m0 = classification_metrics(y, p0.argmax(1))
print(f"cascade, cached outputs, identity decode: acc {m0['accuracy']:.2f} orchard R {m0['orchard_recall']:.1f} "
      f"P {m0['orchard_precision']:.1f}")
y_bin = (y == ORCH).astype(np.int8)
for seed, sfx in ((42, ""), (1, "_seed1"), (2, "_seed2")):
    z = np.load(f"artifacts/pruned_proba_cache_noexpens{sfx}/proba_pair_compact_m1.npz")
    final = geometric_mean_probs(z["p_xgb"], z["p_cat"])[:, ORCH].astype(np.float64)
    a_new, a_old, lo, hi = paired_ap_ci(y_bin, final, p0[:, ORCH], folds["blocks"], n_boot=1000, seed=0)
    print(f"orchard AP: final meta (seed {seed}) {a_new:.2f} vs cascade {a_old:.2f}: diff {a_new - a_old:+.2f} [{lo:+.2f},{hi:+.2f}]")

B_O = (0, 0.5, 1, 1.5, 2, 2.5, 3)
B_M = (0, 0.25, 0.5, 0.75, 1, 1.5, 2)
dials = {"A (49 bias decodes)": [(1.0, 0.05)], "B (441: biases x t3 x tau)": [(t3, tau) for t3 in (1.0, 3.0, 10.0) for tau in (0.01, 0.05, 0.1)]}
for dname, routing in dials.items():
    preds, cfgs = [], []
    for t3, tau in routing:
        p = p0 if (t3, tau) == (1.0, 0.05) else cascade_probs(t3, tau)
        for b_o in B_O:
            for b_m in B_M:
                preds.append(biased_argmax(p, b_o, b_m))
                cfgs.append(f"t3={t3:g} tau={tau:g} b_o={b_o:g} b_m={b_m:g}")
    preds = np.stack(preds)
    # best achievable on frh04 itself (in-sample), for reference
    best = max(range(len(preds)), key=lambda i: classification_metrics(y, preds[i])["accuracy"])
    print(f"\ndial {dname}: highest in-sample accuracy {classification_metrics(y, preds[best])['accuracy']:.2f} ({cfgs[best]})")
    f1 = [classification_metrics(y, p)["orchard_f1"] for p in preds]
    print(f"  highest in-sample orchard F1 {max(f1):.2f} ({cfgs[int(np.argmax(f1))]})")
    for rule in ("accuracy_first", "closest_stretch", "orchard_first"):
        cf, chosen = cross_fit(preds, y, folds["folds"], SELECTION_RULES[rule])
        m = classification_metrics(y, cf)
        cm = confusion(y, cf)
        tp = int(cm[ORCH, ORCH]); fp = int(cm[:, ORCH].sum()) - tp
        print(f"  {rule:15s} acc {m['accuracy']:.2f}  orchard R {m['orchard_recall']:.1f} P {m['orchard_precision']:.1f} "
              f"F1 {m['orchard_f1']:.1f} (TP {tp}, FP {fp}) | fold picks {sorted(set(cfgs[k] for k in chosen))}", flush=True)
print(f"({time.time() - T0:.0f}s)")
