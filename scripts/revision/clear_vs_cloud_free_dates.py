"""Per parcel: clear-date-mask count (series store) minus cloud-fraction==0 count (phenology n_clear_obs).
Read-only; run from the repository root."""
import numpy as np
ROOT = ""
for split, regions, fname in (("train", ("frh01", "frh02", "frh03"), "phenology_train.npz"), ("test", ("frh04",), "phenology_eval.npz")):
    n_mask, ids = [], []
    for r in regions:
        z = np.load(f"{ROOT}artifacts/series_store/{r}.npz")
        off, c = z["offsets"], np.concatenate([[0], np.cumsum(z["clear"].astype(np.int64))])
        n_mask.append(c[off[1:]] - c[off[:-1]]); ids.append(z["parcel_ids"])
    n_mask, ids = np.concatenate(n_mask), np.concatenate(ids)
    p = np.load(f"{ROOT}artifacts/{fname}")
    assert np.array_equal(p["parcel_ids"], ids)
    n0 = p["features"][:, list(p["columns"]).index("n_clear_obs")].astype(np.int64)
    d = n_mask - n0
    print(f"{split}: parcels {len(d):,}; mask dates {n_mask.sum():,} vs CLD=0 dates {n0.sum():,} "
          f"({100 * (n_mask.sum() / n0.sum() - 1):+.2f}%); identical count {100 * (d == 0).mean():.1f}% of parcels; "
          f"diff p1/p5/median/p95/p99 = {np.percentile(d, [1, 5, 50, 95, 99])}")
