"""Sensitivity of the final meta-classifier to the hand-set phenology rules.

Variants (fixed before any result was seen), each changing one rule of scripts/data/compute_phenology_features.py:
  mow_loose    mowing-like drop > 0.10 NDVI, dates at most 45 days apart   (paper: 0.15, 30 days)
  mow_strict   mowing-like drop > 0.20 NDVI, dates at most 20 days apart
  late15       all season windows and the growing season 15 days later
  early15      all season windows and the growing season 15 days earlier
  clearmask    dates chosen by the networks' clear-date test instead of zero cloud fraction
Everything else is the final design (arm noexpens: 51 features, XGBoost + CatBoost, m = 1, trained on frh01-frh03).

  python .../phenology_sensitivity.py features   recompute the 15 features for every variant (one process per region)
  python .../phenology_sensitivity.py train      3 seeds x 5 variants into artifacts/phenology_sensitivity/ (resumable)
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/data")
OUT = Path("artifacts/phenology_sensitivity")
ART = Path("artifacts")
REGIONS = {"train": ("frh01", "frh02", "frh03"), "eval": ("frh04",)}
VARIANTS = ("mow_loose", "mow_strict", "late15", "early15", "clearmask")


def region_features(region: str) -> dict:
    import breizhcrops as bzh
    import compute_phenology_features as cpf
    import h5py
    from agricultureai.data.cloud_mask import clear_observation_mask
    from build_series_store import MASK

    seasons, growing = dict(cpf.SEASONS), cpf.GROWING_SEASON
    shifted = {s: {k: (lambda d, f=f, s=s: f((d - 1 - s) % 365 + 1)) for k, f in seasons.items()} for s in (15, -15)}

    def compute(raw, drop=0.15, gap=30, shift=0):
        cpf.MOW_DROP, cpf.MOW_MAX_GAP_DAYS = drop, gap
        cpf.SEASONS = shifted[shift] if shift else seasons
        cpf.GROWING_SEASON = (growing[0] + shift, growing[1] + shift)
        return cpf.parcel_features(raw)

    ds = bzh.BreizhCrops(region, level="L2A")
    out = {v: [] for v in ("base",) + VARIANTS}
    t0 = time.time()
    with h5py.File(ds.h5path, "r") as h5:
        for n, path in enumerate(ds.index["path"]):
            raw = np.array(h5[path])
            out["base"].append(compute(raw))
            out["mow_loose"].append(compute(raw, drop=0.10, gap=45))
            out["mow_strict"].append(compute(raw, drop=0.20, gap=20))
            out["late15"].append(compute(raw, shift=15))
            out["early15"].append(compute(raw, shift=-15))
            masked = raw[~np.isnan(raw[:, 1:11]).any(axis=1)]
            masked[:, cpf.CLD] = np.where(clear_observation_mask(masked, **MASK), 0.0, 1.0)
            out["clearmask"].append(compute(masked))
            if n % 50000 == 0:
                print(f"{region} {n:,} ({time.time() - t0:.0f}s)", flush=True)
    return {v: np.stack(a) for v, a in out.items()}


def stage_features() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    regions = [r for rs in REGIONS.values() for r in rs]
    with Pool(4) as pool:
        res = dict(zip(regions, pool.map(region_features, regions, chunksize=1)))
    for split, rs in REGIONS.items():
        ref = np.load(ART / f"phenology_{split}.npz")
        cols = list(ref["columns"])
        c = cols.index("compactness")
        for v in ("base",) + VARIANTS:
            x = np.vstack([res[r][v] for r in rs])
            x[:, c] = ref["features"][:, c]
            if v == "base":
                assert np.array_equal(x, ref["features"], equal_nan=True), "base features are not reproduced"
                print(f"{split}: paper features reproduced exactly", flush=True)
                continue
            np.savez(OUT / f"{v}_{split}.npz", parcel_ids=ref["parcel_ids"], labels=ref["labels"], features=x, columns=ref["columns"])
            changed = [(cols[j], 100 * float((~np.isclose(x[:, j], ref["features"][:, j], equal_nan=True)).mean())) for j in range(len(cols))]
            print(f"{split} {v}: parcels changed, % " + ", ".join(f"{n} {p:.0f}" for n, p in changed if p > 0), flush=True)
    print("FEATURES FINISHED", flush=True)


def stage_train() -> None:
    from agricultureai.meta_training import fit_predict, load_features

    ens = ART / "checkpoints/msresnet_l2a_clear_ens3"
    for seed in (42, 1, 2):
        for v in VARIANTS:
            d = OUT / f"proba_{v}{'' if seed == 42 else f'_seed{seed}'}"
            f = d / "proba_pair_compact_m1.npz"
            if f.exists():
                print(f"skip {f}", flush=True)
                continue
            t0 = time.time()
            x_tr, y_tr, _ = load_features(ART / "cached_logits_train.pt", [("pheno", OUT / f"{v}_train.npz"), ("msens", ens / "logits_train.npz")], ("l3_raw", "cereal"))
            x_ev, _, _ = load_features(ART / "cached_logits_eval.pt", [("pheno", OUT / f"{v}_eval.npz"), ("msens", ens / "logits_eval.npz")], ("l3_raw", "cereal"))
            assert x_tr.shape[1] == x_ev.shape[1] == 51
            p_xgb, p_cat, _ = fit_predict(x_tr, y_tr, x_ev, m=1.0, seed=seed)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "tmp.npz"
            np.savez(tmp, p_xgb=p_xgb.astype(np.float32), p_cat=p_cat.astype(np.float32), variant=json.dumps({"phenology": v, "seed": seed, "m": 1}))
            tmp.replace(f)
            print(f"DONE {v} seed {seed} ({time.time() - t0:.0f}s)", flush=True)
    print("TRAIN FINISHED", flush=True)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        {"features": stage_features, "train": stage_train}[stage]()
