"""Means over seeds 42 / 1 / 2 of the training_region_thresholds_seed*.json and verifier_variants_seed*.json outputs (argument: their folder)."""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
S = (42, 1, 2)
m3 = [json.loads((d / f"verifier_variants_seed{s}.json").read_text()) for s in S]
m1 = [json.loads((d / f"training_region_thresholds_seed{s}.json").read_text()) for s in S]
f = lambda xs: f"{np.mean(xs):.2f} ({' / '.join(f'{x:.2f}' for x in xs)})"
KEYS = ("accuracy", "orchard_recall", "orchard_precision", "orchard_f1")

print("== M3 tau sensitivity (mean (seed 42 / 1 / 2))")
for keep in ("0.95", "0.90", "0.80"):
    rows = [r[f"tau_keep{keep}"] for r in m3]
    print(f"keep {keep}: tau {f([r['tau'] for r in rows])}")
    for k in ("frh04_candidates", "frh04_candidate_share_pct", "frh04_candidate_orchards", "frh04_candidate_recall_pct",
              "frh04_candidate_precision_pct", "train_candidates", "ap", "ap_diff", "p60", "p75"):
        print(f"   {k:30s} {f([r[k] for r in rows])}")
    print(f"   AP-diff CIs: {[r['ci'] for r in rows]}")
    for op in ("accuracy-first", "acc>=81 max orchard"):
        print(f"   {op:20s} " + " | ".join(f"{k} {f([r['op'][op][k] for r in rows])}" for k in KEYS))
print("\n== M3 score combinations")
for name in m3[0]["combinations"]:
    rows = [r["combinations"][name] for r in m3]
    print(f"{name}\n   AP {f([r['ap'] for r in rows])}; diff {f([r['ap_diff'] for r in rows])}; CIs {[r['ci'] for r in rows]}; "
          f"P@60R {f([r['p60'] for r in rows])}; P@75R {f([r['p75'] for r in rows])}")
    for op in ("accuracy-first", "acc>=81 max orchard"):
        print(f"   {op:20s} " + " | ".join(f"{k} {f([r['op'][op][k] for r in rows])}" for k in KEYS))
print("\n== M3 candidate set")
for k in m3[0]["candidate_set"]:
    print(f"   {k:40s} {f([r['candidate_set'][k] for r in m3])}")
print(f"   candidates are top-k of meta ranking: {[r['candidates_are_top_k_of_meta'] for r in m3]}")

print("\n== M1 training-only operating points")
for k in ("train_oof_argmax", "frh04_argmax"):
    print(f"{k:18s} " + " | ".join(f"{q} {f([r[k][q] for r in m1])}" for q in KEYS))
for dec in ("dial", "meta-thr", "verifier"):
    for rule in m1[0][dec]:
        print(f"{dec} / {rule}")
        for col in ("on_training_regions", "frh04_training_only", "frh04_crossfitted_other_folds"):
            print(f"   {col:30s} " + " | ".join(f"{q} {f([r[dec][rule][col][q] for r in m1])}" for q in KEYS))
