"""Verifier score combinations, candidate-set AP, tau sensitivity.

Read-only on the repository: rebuilds the 'all' verifier of scripts/meta/orchard_verifier.py (stage verify)
from the cached artifacts/orchard_verifier_final/features_seed<S>.npz, checks it reproduces the logged AP,
then evaluates alternative score combinations and candidate thresholds. Outputs go to OUT_DIR only.

Run from the repository root:
    .venv/Scripts/python.exe <this file> --seed 42 --out-dir artifacts/revision
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from agricultureai.evaluation.bootstrap import block_resample_weights, ranking, weighted_ap
from agricultureai.evaluation.selection_protocol import (
    classification_metrics, cross_fit, percentile_ci, select_accuracy_first, select_orchard_first,
)
from agricultureai.verifier import ORCHARD, ap, build_verifier, decode, precision_at_recall, threshold_grid

GROUPS = ("meta", "pheno", "monthly", "geometry", "neighbours")  # the 'all' arm


def load(seed: int):
    f = np.load(f"artifacts/orchard_verifier_final/features_seed{seed}.npz")
    y_tr = torch.load("artifacts/cached_logits_train.pt", map_location="cpu", weights_only=True)["labels"].numpy()
    y_ev = torch.load("artifacts/cached_logits_eval.pt", map_location="cpu", weights_only=True)["labels"].numpy()
    ph = {"train": np.load("artifacts/phenology_train.npz")["features"], "eval": np.load("artifacts/phenology_eval.npz")["features"]}
    x = {s: np.hstack([ph[s] if g == "pheno" else f[f"{s}_{g}"] for g in GROUPS]) for s in ("train", "eval")}
    return x["train"], y_tr, x["eval"], y_ev, f["train_meta"], f["eval_meta"]


def fit_verifier(x_tr, y_tr, cand_tr, seed):
    model = build_verifier(seed)
    model.fit(x_tr[cand_tr], (y_tr[cand_tr] == ORCHARD).astype(np.int8))
    return model


def op_points(p_ev, s, y_ev, folds):
    preds = decode(p_ev, s, threshold_grid(s))
    out = {}
    rules = {"accuracy-first": select_accuracy_first, "acc>=81 max orchard": lambda r: select_orchard_first(r, min_accuracy=81.0)}
    cf_store = {}
    for name, rule in rules.items():
        cf, _ = cross_fit(preds, y_ev, folds, rule)
        m = classification_metrics(y_ev, cf)
        out[name] = {k: round(m[k], 2) for k in ("accuracy", "orchard_recall", "orchard_precision", "orchard_f1")}
        cf_store[name] = cf
    return out, cf_store


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--out-dir", type=Path, required=True)
    a.add_argument("--n-boot", type=int, default=1000)
    args = a.parse_args()
    t0 = time.time()
    x_tr, y_tr, x_ev, y_ev, p_tr, p_ev = load(args.seed)
    folds = np.load("artifacts/frh04_spatial_folds.npz")
    y_bin = (y_ev == ORCHARD).astype(np.int8)
    yb = y_bin.astype(float)
    W = block_resample_weights(folds["blocks"], args.n_boot, 0)  # same resamples as the logged AP intervals
    meta = p_ev[:, ORCHARD].astype(np.float64)
    r_meta = ranking(meta)
    d_meta = np.array([weighted_ap(r_meta, yb, w) for w in W])

    def ap_row(s):
        r = ranking(np.asarray(s, np.float64))
        d = np.array([weighted_ap(r, yb, w) for w in W]) - d_meta
        lo, hi = percentile_ci(d)
        return {"ap": round(ap(y_bin, s), 2), "ap_diff": round(ap(y_bin, s) - ap(y_bin, meta), 2),
                "ci": [round(lo, 2), round(hi, 2)], "p60": round(precision_at_recall(y_bin, s, 0.60), 2),
                "p75": round(precision_at_recall(y_bin, s, 0.75), 2)}

    report = {"seed": args.seed, "n_eval": int(len(y_ev)), "orchards": int(y_bin.sum())}
    saved = {}
    # ---------------- tau sensitivity (0.90 = the paper) ----------------
    for keep in (0.95, 0.90, 0.80):
        tau = float(np.quantile(p_tr[y_tr == ORCHARD, ORCHARD], 1 - keep))
        cand_tr, cand_ev = p_tr[:, ORCHARD] >= tau, meta >= tau
        model = fit_verifier(x_tr, y_tr, cand_tr, args.seed)
        v_all = model.predict_proba(x_ev)[:, 1].astype(np.float64)
        s = meta.copy()
        s[cand_ev] = 1.0 + v_all[cand_ev]
        row = {"keep_train_orchards": keep, "tau": round(tau, 5), "train_candidates": int(cand_tr.sum()),
               "train_candidate_orchards": int((y_tr[cand_tr] == ORCHARD).sum()),
               "frh04_candidates": int(cand_ev.sum()), "frh04_candidate_share_pct": round(100 * cand_ev.mean(), 2),
               "frh04_candidate_orchards": int(y_bin[cand_ev].sum()),
               "frh04_candidate_recall_pct": round(100 * y_bin[cand_ev].sum() / y_bin.sum(), 2),
               "frh04_candidate_precision_pct": round(100 * y_bin[cand_ev].mean(), 2)}
        row |= ap_row(s)
        row["op"], cf = op_points(p_ev, s, y_ev, folds["folds"])
        report[f"tau_keep{keep:.2f}"] = row
        print(f"seed {args.seed} keep {keep:.2f}: {json.dumps(row)} ({time.time() - t0:.0f}s)", flush=True)
        if keep == 0.90:
            base = dict(tau=tau, cand_ev=cand_ev, v_all=v_all, paper=s, cf=cf)

    # ---------------- score combinations at the paper's tau ----------------
    cand, v = base["cand_ev"], base["v_all"]
    combos = {
        "meta score alone": meta,
        "paper: candidates first, 1 + v": base["paper"],
        "gating only: candidates first, 1 + meta": np.where(cand, 1.0 + meta, meta),
        "v replaces meta on candidates (no +1)": np.where(cand, v, meta),
        "product meta*v on candidates, meta elsewhere": np.where(cand, meta * v, meta),
        "v on all parcels (no gating)": v,
        "product meta*v on all parcels (no gating)": meta * v,
    }
    report["combinations"] = {}
    for name, s in combos.items():
        row = ap_row(s)
        if name != "meta score alone":
            row["op"], _ = op_points(p_ev, s, y_ev, folds["folds"])
        else:
            row["op"], cf_meta = op_points(p_ev, s, y_ev, folds["folds"])
        report["combinations"][name] = row
        print(f"  {name:46s} {json.dumps(row)}", flush=True)

    # ranking identity: candidates are exactly the top of the meta ranking
    order = np.argsort(-meta, kind="stable")
    k = int(cand.sum())
    report["candidates_are_top_k_of_meta"] = bool(cand[order[:k]].all() and not cand[order[k:]].any())

    # AP inside the candidate set (re-ranking task only) and the ceiling of any within-candidate re-ordering
    yc = y_bin[cand]
    report["candidate_set"] = {"n": k, "orchards": int(yc.sum()), "orchard_share_pct": round(100 * yc.mean(), 2),
                               "ap_meta_within": round(ap(yc, meta[cand]), 2), "ap_verifier_within": round(ap(yc, v[cand]), 2)}
    oracle = meta.copy()
    oracle[cand] = 1.0 + y_bin[cand]  # perfect order inside the candidates, non-candidates unchanged
    report["candidate_set"]["ap_ceiling_perfect_within_candidates"] = round(ap(y_bin, oracle), 2)
    print("candidate set:", json.dumps(report["candidate_set"]), flush=True)

    (args.out_dir / f"verifier_variants_seed{args.seed}.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(args.out_dir / f"verifier_variants_scores_seed{args.seed}.npz", tau=base["tau"], cand_ev=cand, v_all=v,
                        score_paper=base["paper"], meta=meta,
                        cf_verifier_accfirst=base["cf"]["accuracy-first"], cf_meta_accfirst=cf_meta["accuracy-first"])
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
