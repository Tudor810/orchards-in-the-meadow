"""Stacking with out-of-fold base networks (no network is trained here).

Rotation-safe design on frh04 (metadata + phenology + our L1C net + our L2A net, network seed 42). Two meta-classifiers
see the same 485,781 training parcels and the same frh04 features (networks trained on frh01-frh03):
  insample  training features from those same networks      artifacts/rotation/frh04/proba_B*  (already in Table 6)
  nested    features of region R from the rotation networks that held R out  (this script)
so only the in-sample / out-of-sample status of the training features differs. The verifier is rebuilt the same way.
Caveat: a network that holds out frh01, frh02 or frh03 was trained on the other three regions, frh04 included. No
frh04 parcel is scored by a network that saw its label, but the nested arm is if anything favoured.

Waits for size_control.py, then writes artifacts/nested_stacking/ only; existing files are skipped.
Run from the repository root: python scripts/revision/nested_stacking.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/rotation")
import region_rotation as rr
from agricultureai.evaluation.bootstrap import block_resample_indices
from agricultureai.evaluation.selection_protocol import classification_metrics, cross_fit, percentile_ci, select_accuracy_first, select_orchard_first
from agricultureai.meta_training import fit_predict, fit_xgb_scores
from agricultureai.verifier import ORCHARD, ap, decode, geometry, monthly_means, neighbour_context, threshold_grid, verifier_scores

ROT, OUT = Path("artifacts/rotation"), Path("artifacts/nested_stacking")
FIRST = Path("logs/revision/size_control_run.log")
TRAIN, TEST = ["frh01", "frh02", "frh03"], "frh04"
G = rr.ARMS["B"]

while "--no-wait" not in sys.argv and "ALL FINISHED" not in FIRST.read_text():
    time.sleep(20)


class _Args:
    work_dir = ROT


rr.args_global = _Args
blocks = rr.region_blocks(TEST)  # every region scored by the networks trained on frh01-frh03
insample_acc = {r: 100 * (blocks[r]["l2a"].argmax(1) == blocks[r]["y"]).mean() for r in rr.REGIONS}
for r in TRAIN:
    held_out = rr.region_blocks(r)[r]
    blocks[r] = dict(blocks[r], l1c=held_out["l1c"], l2a=held_out["l2a"])
print("L2A net argmax accuracy, in-sample -> held out: " + ", ".join(
    f"{r} {insample_acc[r]:.1f} -> {100 * (blocks[r]['l2a'].argmax(1) == blocks[r]['y']).mean():.1f}" for r in rr.REGIONS), flush=True)

x_tr, y_tr = rr.stack(blocks, TRAIN, G)
x_ev, y_ev = rr.stack(blocks, [TEST], G)
folds = np.load(ROT / f"folds_{TEST}.npz")
y_bin = (y_ev == ORCHARD).astype(np.int8)
boots = block_resample_indices(folds["blocks"], 1000)
static = {}
for r in rr.REGIONS:
    store = np.load(f"artifacts/series_store/{r}.npz")
    static[r] = (geometry(r, store["parcel_ids"]), monthly_means(store))
print("static verifier features ready", flush=True)

for seed in (42, 1, 2):
    sfx, t0 = rr.sfx(seed), time.time()
    d = OUT / f"proba_nested{sfx}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "proba_pair_compact_m1.npz"
    if not f.exists():
        p_xgb, p_cat, _ = fit_predict(x_tr, y_tr, x_ev, m=1.0, seed=seed)
        np.savez(f, p_xgb=p_xgb.astype(np.float32), p_cat=p_cat.astype(np.float32),
                 variant=json.dumps({"test": TEST, "arm": "B, held-out network features", "seed": seed, "m": 1}))
        print(f"DONE meta nested seed {seed} ({time.time() - t0:.0f}s)", flush=True)
    f = OUT / f"oof_nested{sfx}.npz"
    if not f.exists():
        probs = {}
        for q in TRAIN:
            a, b = rr.stack(blocks, [r for r in TRAIN if r != q], G)
            probs[q] = fit_xgb_scores(a, b, rr.stack(blocks, [q], G)[0], seed=seed)
        np.savez(f, **probs)
        print(f"DONE oof nested seed {seed} ({time.time() - t0:.0f}s)", flush=True)

    rep, scores = {"seed": seed}, {}
    for arm, proba, oof in (("insample", ROT / f"{TEST}/proba_B{sfx}", ROT / f"{TEST}/oof_B{sfx}.npz"),
                            ("nested", OUT / f"proba_nested{sfx}", OUT / f"oof_nested{sfx}.npz")):
        p_ev, o = np.load(proba / "proba_pair_compact_m1.npz")["p_xgb"], np.load(oof)
        feats = {r: np.hstack([p, blocks[r]["pheno"], static[r][1], static[r][0][:, 2:].astype(np.float32),
                               neighbour_context(static[r][0][:, :2], p)])
                 for r in rr.REGIONS for p in [p_ev if r == TEST else o[r]]}
        p_tr = np.vstack([o[r] for r in TRAIN])
        tau = float(np.quantile(p_tr[y_tr == ORCHARD, ORCHARD], 0.10))
        c_tr, c_ev = p_tr[:, ORCHARD] >= tau, p_ev[:, ORCHARD] >= tau
        s, _ = verifier_scores(np.vstack([feats[r] for r in TRAIN]), y_tr, c_tr, feats[TEST], p_ev, c_ev, seed)
        scores[arm, "meta"], scores[arm, "verifier"] = p_ev[:, ORCHARD].astype(np.float64), s
        rep[arm] = {"tau": tau, "candidates": int(c_ev.sum()), "candidate_orchards": int(y_bin[c_ev].sum()),
                    "oof_train_argmax_orchard_recall": 100 * float((p_tr.argmax(1) == ORCHARD)[y_tr == ORCHARD].mean()),
                    "test_argmax_orchard_recall": 100 * float((p_ev.argmax(1) == ORCHARD)[y_ev == ORCHARD].mean())}
        for k in ("meta", "verifier"):
            row = {"ap": ap(y_bin, scores[arm, k])}
            preds = decode(p_ev, scores[arm, k], threshold_grid(scores[arm, k]))
            for name, rule in (("accuracy-first", select_accuracy_first), ("acc>=81", lambda r: select_orchard_first(r, min_accuracy=81.0))):
                m = classification_metrics(y_ev, cross_fit(preds, y_ev, folds["folds"], rule)[0])
                row[name] = {q: m[q] for q in ("accuracy", "orchard_recall", "orchard_precision")}
            rep[arm][k] = row
    samples = {k: np.array([ap(y_bin[i], v[i]) for i in boots]) for k, v in scores.items()}
    for name, new, old in (("nested - insample, meta", ("nested", "meta"), ("insample", "meta")),
                           ("nested - insample, verifier", ("nested", "verifier"), ("insample", "verifier")),
                           ("verifier - meta, insample", ("insample", "verifier"), ("insample", "meta")),
                           ("verifier - meta, nested", ("nested", "verifier"), ("nested", "meta"))):
        lo, hi = percentile_ci(samples[new] - samples[old])
        rep[name] = [ap(y_bin, scores[new]) - ap(y_bin, scores[old]), lo, hi]
        print(f"seed {seed} AP {name}: {rep[name][0]:+.2f} [{lo:+.2f},{hi:+.2f}]", flush=True)
    (OUT / f"nested{sfx}.json").write_text(json.dumps(rep, indent=1))
    print(f"DONE verifier seed {seed}: " + json.dumps({a: rep[a] for a in ("insample", "nested")}), flush=True)
print("NESTED FINISHED", flush=True)
