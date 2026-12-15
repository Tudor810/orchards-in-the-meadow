"""Extra verifier analyses on frh04 (one seed per run), reusing the saved verifier features.

Read-only on the repository. Reuses exactly the inputs of `scripts/meta/orchard_verifier.py verify`
(artifacts/orchard_verifier_final/features_seed<S>.npz, artifacts/phenology_{train,eval}.npz,
artifacts/cached_logits_{train,eval}.pt, artifacts/frh04_spatial_folds.npz) and the package functions
(agricultureai.verifier, agricultureai.evaluation.*). Neighbour features for k = 5 / 20 are recomputed from the
parcel centroids cached by parcel_centroids.py (k = 10 is checked against the stored features first).

Outputs, per seed:
  1. candidates (count, orchards inside, candidate-recall upper bound);
  2. arms: all groups (paper), all minus one group (neighbours / geometry / monthly / phenology), all with
     k = 5 and k = 20 neighbours: AP, P@R, paired AP difference vs the meta score and vs `all` (1000 block
     resamples, rng 0, as in the paper's logs);
  3. cross-fitted operating points (accuracy-first; orchard-first at accuracy >= 81%) for every arm;
  4. for the meta score and the paper's verifier: orchard confusion counts (TP / FP / FN with the classes
     involved), 95% block-bootstrap intervals (2000 resamples, rng 0) for accuracy, orchard precision and recall,
     paired differences, AP and P@R intervals.

Run from the repository root:
  PYTHONPATH=src .venv/Scripts/python.exe verifier_checks.py <seed> <xy_cache.npz> <out.json>
"""
import json
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from agricultureai.evaluation.bootstrap import block_resample_weights, paired_ap_ci, ranking, weighted_ap
from agricultureai.evaluation.selection_protocol import (
    bootstrap_metric_samples,
    classification_metrics,
    confusion,
    cross_fit,
    percentile_ci,
    select_accuracy_first,
    select_orchard_first,
)
from agricultureai.verifier import (
    MEADOWS,
    ORCHARD,
    ap,
    candidate_threshold,
    decode,
    precision_at_recall,
    threshold_grid,
    verifier_scores,
)

seed, xy_path, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
# mode: "all-ops" (seed 42: everything, 330 s), "arms" (arm table + operating points, no counts section),
# "counts" (only the paper's verifier: counts, bootstrap intervals, threshold-free intervals)
MODE = sys.argv[4] if len(sys.argv) > 4 else "arms"
T0 = time.time()
W = "artifacts/orchard_verifier_final"
TRAIN_REGIONS = ("frh01", "frh02", "frh03")
NAMES = ["barley", "wheat", "rapeseed", "corn", "sunflower", "orchards", "nuts", "perm_meadow", "temp_meadow"]

f = np.load(f"{W}/features_seed{seed}.npz")
tr = torch.load("artifacts/cached_logits_train.pt", map_location="cpu", weights_only=True)
ev = torch.load("artifacts/cached_logits_eval.pt", map_location="cpu", weights_only=True)
y_tr, y_ev = tr["labels"].numpy(), ev["labels"].numpy()
ph_tr = np.load("artifacts/phenology_train.npz")["features"]
ph_ev = np.load("artifacts/phenology_eval.npz")["features"]
data = {s: {"meta": f[f"{s}_meta"], "pheno": ph, "monthly": f[f"{s}_monthly"],
            "geometry": f[f"{s}_geometry"], "neighbours": f[f"{s}_neighbours"]}
        for s, ph in (("train", ph_tr), ("eval", ph_ev))}
p_tr, p_ev = data["train"]["meta"], data["eval"]["meta"]
folds = np.load("artifacts/frh04_spatial_folds.npz")
assert np.array_equal(folds["parcel_ids"], ev["parcel_ids"].numpy())
blocks = folds["blocks"]
y_bin = (y_ev == ORCHARD).astype(np.int8)
no_l1c = ~ev["msresnet_l1c_matched"].numpy().astype(bool)
report = {"seed": seed}

# ---------------------------------------------------------------- candidates
tau = candidate_threshold(p_tr, y_tr, 0.90)
cand_tr, cand_ev = p_tr[:, ORCHARD] >= tau, p_ev[:, ORCHARD] >= tau
n_orch = int(y_bin.sum())
c_orch = int(((y_ev == ORCHARD) & cand_ev).sum())
report["candidates"] = dict(tau=tau, train=int(cand_tr.sum()), train_orchards=int((y_tr[cand_tr] == ORCHARD).sum()),
                            test=int(cand_ev.sum()), test_share=100 * cand_ev.mean(), test_orchards=c_orch,
                            test_orchards_total=n_orch, recall_upper_bound=100 * c_orch / n_orch,
                            test_meadows=int(np.isin(y_ev[cand_ev], MEADOWS).sum()))
print(f"seed {seed}: tau {tau:.4f}; frh04 candidates {cand_ev.sum():,} ({100 * cand_ev.mean():.2f}% of parcels) "
      f"holding {c_orch} of {n_orch} orchards (upper bound on verifier recall {100 * c_orch / n_orch:.1f}%); "
      f"meadows among candidates {report['candidates']['test_meadows']:,}", flush=True)

# ---------------------------------------------------------------- neighbour features for other k
xy = np.load(xy_path)
assert np.array_equal(np.concatenate([xy[f"{r}_ids"] for r in TRAIN_REGIONS]), tr["parcel_ids"].numpy())
assert np.array_equal(xy["frh04_ids"], ev["parcel_ids"].numpy())
sizes = [len(xy[f"{r}_ids"]) for r in TRAIN_REGIONS]
edges = np.concatenate([[0], np.cumsum(sizes)])


def neighbour_context(xy_, proba, k):
    """Copy of agricultureai.verifier.neighbour_context with k as a parameter (the package fixes k = 10)."""
    out = np.full((len(xy_), 4), np.nan, np.float32)
    ok = np.isfinite(xy_).all(1)
    tree = cKDTree(xy_[ok])
    dist, idx = tree.query(xy_[ok], k=k + 1)
    dist, idx = dist[:, 1:], idx[:, 1:]  # drop self
    p_ok = proba[ok]
    orch = p_ok[idx, ORCHARD]
    mead = p_ok[idx][:, :, list(MEADOWS)].sum(-1)
    out[ok] = np.column_stack([orch.mean(1), orch.max(1), mead.mean(1), dist.mean(1)])
    return out


def neighbours(k):
    xy_tr = np.vstack([xy[f"{r}_xy"] for r in TRAIN_REGIONS])
    trn = np.vstack([neighbour_context(xy_tr[edges[i]:edges[i + 1]], p_tr[edges[i]:edges[i + 1]], k) for i in range(3)])
    return trn, neighbour_context(xy["frh04_xy"], p_ev, k)


n10_tr, n10_ev = neighbours(10)
same = np.allclose(n10_tr, data["train"]["neighbours"], rtol=1e-5, atol=1e-6) and \
    np.allclose(n10_ev, data["eval"]["neighbours"], rtol=1e-5, atol=1e-6)
print(f"k = 10 neighbour features recomputed from cached centroids equal the stored ones: {same}", flush=True)
assert same
alt = {k: neighbours(k) for k in (5, 20)} if MODE != "counts" else {}

# ---------------------------------------------------------------- arms
GROUPS = ("meta", "pheno", "monthly", "geometry", "neighbours")
ARMS = {
    "all (paper, k=10)": GROUPS,
    "all - neighbours": ("meta", "pheno", "monthly", "geometry"),
    "all - geometry": ("meta", "pheno", "monthly", "neighbours"),
    "all - monthly": ("meta", "pheno", "geometry", "neighbours"),
    "all - pheno": ("meta", "monthly", "geometry", "neighbours"),
    "all, k=5": GROUPS,
    "all, k=20": GROUPS,
}
if MODE == "counts":
    ARMS = {"all (paper, k=10)": GROUPS}
scores = {"meta score (no verifier)": p_ev[:, ORCHARD].astype(np.float64)}
for arm, groups in ARMS.items():
    t0 = time.time()
    d_tr, d_ev = dict(data["train"]), dict(data["eval"])
    if arm.startswith("all, k="):
        k = int(arm.split("=")[1])
        d_tr["neighbours"], d_ev["neighbours"] = alt[k]
    x_tr = np.hstack([d_tr[g] for g in groups])
    x_ev = np.hstack([d_ev[g] for g in groups])
    scores[arm], _ = verifier_scores(x_tr, y_tr, cand_tr, x_ev, p_ev, cand_ev, seed)
    print(f"  fitted {arm:20s} {x_tr.shape[1]:3d} features ({time.time() - t0:.0f}s)", flush=True)

base = scores["meta score (no verifier)"]
ref = scores["all (paper, k=10)"]
print(f"\nfrh04 orchard ranking (seed {seed}; paired AP differences, 1000 block resamples, rng 0):")
print(f"{'arm':26s} {'AP':>6s} {'P@36%R':>7s} {'P@60%R':>7s} {'P@75%R':>7s}  {'vs meta score':>22s}  {'vs all (paper)':>22s}")
report["arms"] = {}
for name, s in scores.items():
    row = {"ap": ap(y_bin, s), **{f"p{int(r * 100)}": precision_at_recall(y_bin, s, r) for r in (0.36, 0.60, 0.75)}}
    cols = []
    for key, other in (("vs_meta", base), ("vs_all", ref)):
        if s is other or (key == "vs_all" and s is base):
            cols.append(f"{'-':>22s}")
            continue
        a_new, a_old, lo, hi = paired_ap_ci(y_bin, s, other, blocks, n_boot=1000, seed=0)
        row[key] = [a_new - a_old, lo, hi]
        cols.append(f"{a_new - a_old:+6.2f} [{lo:+.2f},{hi:+.2f}]")
    report["arms"][name] = row
    print(f"{name:26s} {row['ap']:6.2f} {row['p36']:7.2f} {row['p60']:7.2f} {row['p75']:7.2f}  {cols[0]}  {cols[1]}",
          flush=True)

# ---------------------------------------------------------------- operating points
rules = {"accuracy-first": select_accuracy_first,
         "acc>=81 max orchard": lambda r: select_orchard_first(r, min_accuracy=81.0)}
cf = {}
print("\nCross-fitted operating points (orchard where score >= t, else the meta argmax without orchards):")
FULL_OP = MODE == "all-ops"  # seed 42 was run with every arm (330 s)
for name, s in scores.items():
    if not FULL_OP and name in ("all - geometry", "all - monthly", "all - pheno"):
        continue  # keep each run under ~5 min: operating points only for the main arms
    preds = decode(p_ev, s, threshold_grid(s))
    for rname, rule in rules.items():
        cf[name, rname], chosen = cross_fit(preds, y_ev, folds["folds"], rule)
        m = classification_metrics(y_ev, cf[name, rname])
        report["arms"][name][rname] = {k: m[k] for k in ("accuracy", "orchard_recall", "orchard_precision", "orchard_f1")}
        print(f"  {name:26s} {rname:20s} acc {m['accuracy']:.2f}  orchard R {m['orchard_recall']:.1f} "
              f"P {m['orchard_precision']:.1f} F1 {m['orchard_f1']:.1f}", flush=True)

if MODE == "arms":
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    print(f"\n-> {out_path} ({time.time() - T0:.0f}s)")
    sys.exit(0)
# ---------------------------------------------------------------- counts and intervals: meta vs paper verifier
print("\nOrchard counts and 95% block-bootstrap intervals (2000 resamples over the 10 km blocks, rng 0):")
keys = ("accuracy", "orchard_recall", "orchard_precision", "orchard_f1")
report["operating_points"] = {}
for rname in rules:
    pm, pv = cf["meta score (no verifier)", rname], cf["all (paper, k=10)", rname]
    boot = bootstrap_metric_samples(y_ev, {"meta": pm, "verifier": pv}, n_boot=2000, seed=0, groups=blocks, keys=keys)
    print(f"\n  [{rname}]")
    rep = {}
    for label, pred in (("meta", pm), ("verifier", pv)):
        cm = confusion(y_ev, pred)
        tp = int(cm[ORCHARD, ORCHARD])
        fn_row = {NAMES[j]: int(cm[ORCHARD, j]) for j in range(9) if j != ORCHARD and cm[ORCHARD, j]}
        fp_col = {NAMES[i]: int(cm[i, ORCHARD]) for i in range(9) if i != ORCHARD and cm[i, ORCHARD]}
        m = classification_metrics(y_ev, pred)
        ci = {k: percentile_ci(boot[label][k]) for k in keys}
        in_cand = int(((pred == ORCHARD) & cand_ev).sum())
        rep[label] = dict(TP=tp, FP=int(sum(fp_col.values())), FN=int(sum(fn_row.values())), predicted=int((pred == ORCHARD).sum()),
                          FN_by_class=fn_row, FP_by_class=fp_col, metrics=m, ci=ci, predicted_in_candidates=in_cand,
                          correct=int(np.trace(cm)), n=int(cm.sum()),
                          no_l1c_acc=100 * float((pred[no_l1c] == y_ev[no_l1c]).mean()),
                          no_l1c_orchards_found=int(((pred == ORCHARD) & (y_ev == ORCHARD) & no_l1c).sum()))
        print(f"    {label:8s} acc {m['accuracy']:.2f} [{ci['accuracy'][0]:.2f},{ci['accuracy'][1]:.2f}] "
              f"({int(np.trace(cm)):,} of {int(cm.sum()):,} correct) | orchards predicted {rep[label]['predicted']} "
              f"(inside candidates {in_cand}): TP {tp}, FP {rep[label]['FP']}, FN {rep[label]['FN']} | "
              f"P {m['orchard_precision']:.1f} [{ci['orchard_precision'][0]:.1f},{ci['orchard_precision'][1]:.1f}] "
              f"R {m['orchard_recall']:.1f} [{ci['orchard_recall'][0]:.1f},{ci['orchard_recall'][1]:.1f}] "
              f"F1 {m['orchard_f1']:.1f} [{ci['orchard_f1'][0]:.1f},{ci['orchard_f1'][1]:.1f}]")
        print(f"             FP by true class {fp_col} | FN by predicted class {fn_row} | "
              f"151 parcels w/o L1C: acc {rep[label]['no_l1c_acc']:.1f}%, orchards found {rep[label]['no_l1c_orchards_found']} of 3")
    diff = {}
    for k in keys:
        dd = boot["verifier"][k] - boot["meta"][k]
        point = rep["verifier"]["metrics"][k] - rep["meta"]["metrics"][k]
        diff[k] = [point, *percentile_ci(dd)]
    rep["verifier_minus_meta"] = diff
    print("    verifier - meta: " + " | ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]" for k, v in diff.items()))
    report["operating_points"][rname] = rep


# ---------------------------------------------------------------- AP and P@R intervals (not differences)
def weighted_p_at_r(order, y, w, r):
    yw = (w * y)[order]
    tp = np.cumsum(yw)
    k = int(np.searchsorted(tp, np.ceil(r * yw.sum() - 1e-9)))
    return 100.0 * tp[k] / np.cumsum(w[order])[k]


print("\nThreshold-free metrics with 95% block-bootstrap intervals (1000 resamples, rng 0):")
ws = block_resample_weights(blocks, 1000, 0)
report["threshold_free"] = {}
for name in ("meta score (no verifier)", "all (paper, k=10)"):
    s = scores[name]
    rk = ranking(s)
    order = np.argsort(-s, kind="stable")
    yf = y_bin.astype(float)
    aps = np.array([weighted_ap(rk, yf, w) for w in ws])
    row = {"ap": [weighted_ap(rk, yf, np.ones_like(yf)), *percentile_ci(aps)]}
    for r in (0.36, 0.60, 0.75):
        vals = np.array([weighted_p_at_r(order, yf, w, r) for w in ws])
        row[f"p{int(r * 100)}"] = [precision_at_recall(y_bin, s, r), *percentile_ci(vals)]
    report["threshold_free"][name] = row
    print(f"  {name:26s} " + " | ".join(f"{k} {v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]" for k, v in row.items()))

with open(out_path, "w") as fh:
    json.dump(report, fh, indent=1, default=float)
print(f"\n-> {out_path} ({time.time() - T0:.0f}s)")
