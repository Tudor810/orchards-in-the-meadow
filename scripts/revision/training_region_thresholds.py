"""Operating points chosen on the training regions only (no frh04 labels), applied to frh04.

Read-only on the repository. Uses the out-of-fold (OOF) meta-classifier scores the verifier already has for
frh01-frh03 (artifacts/orchard_verifier_final/features_seed<S>.npz, key train_meta: XGBoost m = 1, each
training region scored by a meta-classifier trained on the other two) and the production frh04 scores
(eval_meta = artifacts/pruned_proba_cache_noexpens*/proba_pair_compact_m1.npz p_xgb).

Three decision rules (the paper's, fixed in advance) are applied on the pooled training regions:
  accuracy-first  max accuracy s.t. orchard recall >= 35
  orchard-first   max orchard recall s.t. accuracy >= 80.69
  acc>=81         max orchard recall s.t. accuracy >= 81 (Table 4's second rule)
and the chosen setting is applied unchanged to frh04. Compared with the same rule cross-fitted over frh04's
five spatial folds (labels of the other four folds), on the same grid.

Decoders:
  dial      XGBoost m = 1 probabilities with the paper's orchard / meadow log-biases (49 settings)
  meta-thr  orchard if meta orchard score >= t, else meta argmax without orchards (Table 4, 'meta score alone')
  verifier  orchard if verifier score >= t (1 + verifier probability on candidates), else meta argmax without
            orchards (Table 4, 'meta + verifier'); training-region verifier scores are out of fold (verifier
            trained on the candidates of the other two training regions).

Run from the repository root (after verifier_variants.py, whose saved frh04 verifier scores it reuses):
    .venv/Scripts/python.exe <this file> --seed 42 --out-dir artifacts/revision
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from agricultureai.evaluation.selection_protocol import (
    classification_metrics, cross_fit, select_accuracy_first, select_orchard_first,
)
from agricultureai.meta_features import apply_orchard_meadow_log_bias, decode_probs
from agricultureai.verifier import ORCHARD, build_verifier, decode, threshold_grid

TRAIN_REGIONS = ("frh01", "frh02", "frh03")
GROUPS = ("meta", "pheno", "monthly", "geometry", "neighbours")
RULES = {
    "accuracy-first": select_accuracy_first,
    "orchard-first (acc>=80.69)": select_orchard_first,
    "acc>=81 max orchard": lambda r: select_orchard_first(r, min_accuracy=81.0),
}
B_O = (0, 0.5, 1, 1.5, 2, 2.5, 3)
B_M = (0, 0.25, 0.5, 0.75, 1, 1.5, 2)
KEYS = ("accuracy", "orchard_recall", "orchard_precision", "orchard_f1")


def short(m):
    return {k: round(m[k], 2) for k in KEYS}


def dial_preds(p):
    return np.stack([decode_probs(apply_orchard_meadow_log_bias(p, b_orchard=bo, b_meadow=bm)).astype(np.int8)
                     for bo in B_O for bm in B_M])


def choose_on_train_apply(preds_tr, y_tr, preds_ev, y_ev, folds, label):
    """For each rule: setting chosen on training regions -> frh04; versus cross-fitted on frh04 folds."""
    rows_tr = [classification_metrics(y_tr, p) for p in preds_tr]
    out = {}
    for name, rule in RULES.items():
        i = rule(rows_tr)
        cf, picks = cross_fit(preds_ev, y_ev, folds, rule)
        out[name] = {"train_choice_index": int(i), "on_training_regions": short(rows_tr[i]),
                     "frh04_training_only": short(classification_metrics(y_ev, preds_ev[i])),
                     "frh04_crossfitted_other_folds": short(classification_metrics(y_ev, cf)),
                     "crossfit_fold_picks": [int(j) for j in picks]}
        print(f"  {label:9s} {name:27s} train {out[name]['on_training_regions']} | frh04 training-only "
              f"{out[name]['frh04_training_only']} | frh04 cross-fitted {out[name]['frh04_crossfitted_other_folds']}",
              flush=True)
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--out-dir", type=Path, required=True)
    args = a.parse_args()
    t0 = time.time()
    f = np.load(f"artifacts/orchard_verifier_final/features_seed{args.seed}.npz")
    y_tr = torch.load("artifacts/cached_logits_train.pt", map_location="cpu", weights_only=True)["labels"].numpy()
    y_ev = torch.load("artifacts/cached_logits_eval.pt", map_location="cpu", weights_only=True)["labels"].numpy()
    folds = np.load("artifacts/frh04_spatial_folds.npz")["folds"]
    p_tr, p_ev = f["train_meta"], f["eval_meta"]
    rep = {"seed": args.seed,
           "train_oof_argmax": short(classification_metrics(y_tr, p_tr.argmax(1))),
           "frh04_argmax": short(classification_metrics(y_ev, p_ev.argmax(1)))}
    print(f"seed {args.seed}: training OOF argmax {rep['train_oof_argmax']}; frh04 argmax {rep['frh04_argmax']}", flush=True)

    # 1) the 9-class dial on XGBoost m = 1
    rep["dial"] = choose_on_train_apply(dial_preds(p_tr), y_tr, dial_preds(p_ev), y_ev, folds, "dial")

    # 2) threshold on the meta orchard score
    s_tr, s_ev = p_tr[:, ORCHARD].astype(np.float64), p_ev[:, ORCHARD].astype(np.float64)
    grid = np.unique(np.concatenate([threshold_grid(s_tr), threshold_grid(s_ev)]))
    rep["meta-thr"] = choose_on_train_apply(decode(p_tr, s_tr, grid), y_tr, decode(p_ev, s_ev, grid), y_ev, folds, "meta-thr")

    # 3) verifier: out-of-fold verifier scores on the training regions
    ph_tr = np.load("artifacts/phenology_train.npz")["features"]
    x_tr = np.hstack([ph_tr if g == "pheno" else f[f"train_{g}"] for g in GROUPS])
    tau = float(np.quantile(p_tr[y_tr == ORCHARD, ORCHARD], 0.10))
    cand_tr = s_tr >= tau
    sizes = [len(np.load(f"artifacts/series_store/{r}.npz")["parcel_ids"]) for r in TRAIN_REGIONS]
    region = np.repeat(np.arange(3), sizes)
    v_tr = s_tr.copy()
    for q in range(3):
        fit_rows = cand_tr & (region != q)
        model = build_verifier(args.seed)
        model.fit(x_tr[fit_rows], (y_tr[fit_rows] == ORCHARD).astype(np.int8))
        rows = cand_tr & (region == q)
        v_tr[rows] = 1.0 + model.predict_proba(x_tr[rows])[:, 1]
        print(f"  oof verifier {TRAIN_REGIONS[q]}: fit on {int(fit_rows.sum()):,}, scored {int(rows.sum()):,} "
              f"({time.time() - t0:.0f}s)", flush=True)
    z = np.load(args.out_dir / f"verifier_variants_scores_seed{args.seed}.npz")
    assert abs(float(z["tau"]) - tau) < 1e-9
    v_ev = z["score_paper"]
    grid = np.unique(np.concatenate([threshold_grid(v_tr), threshold_grid(v_ev)]))
    rep["verifier"] = choose_on_train_apply(decode(p_tr, v_tr, grid), y_tr, decode(p_ev, v_ev, grid), y_ev, folds, "verifier")
    (args.out_dir / f"training_region_thresholds_seed{args.seed}.json").write_text(json.dumps(rep, indent=1))
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
