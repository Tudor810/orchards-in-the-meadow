"""Clear-date counts per parcel by class, training (frh01-frh03) vs test (frh04).

Read-only. Sources:
  artifacts/series_store/<region>.npz  (offsets, clear flags of the clear-date mask, labels)
  artifacts/phenology_{train,eval}.npz (n_clear_obs = dates with cloud fraction exactly 0, used by the phenology block)
  artifacts/orchard_verifier_final/features_seed42.npz (monthly means: NaN when a month has no clear date)

Run from the repository root:
  .venv/Scripts/python.exe <this script>
"""
import numpy as np

ROOT = ""
CLASSES = {5: "orchards", 7: "perm. meadows", 8: "temp. meadows"}
OTHER = "other classes"


def per_parcel(region):
    z = np.load(f"{ROOT}artifacts/series_store/{region}.npz")
    off, clear, y = z["offsets"], z["clear"].astype(np.int64), z["labels"]
    n_all = np.diff(off)
    cum = np.concatenate([[0], np.cumsum(clear)])
    n_clear = cum[off[1:]] - cum[off[:-1]]
    # clear dates in the growing season April-September (doy 91-273)
    doy = z["doy"].astype(np.int64)
    gs = (clear.astype(bool) & (doy >= 91) & (doy < 274)).astype(np.int64)
    cg = np.concatenate([[0], np.cumsum(gs)])
    n_gs = cg[off[1:]] - cg[off[:-1]]
    return y, n_all, n_clear, n_gs, str(z["mask_params"])


def describe(x):
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return f"median {med:5.1f}  IQR {q1:5.1f}-{q3:5.1f}  mean {x.mean():5.1f}"


def groups(y):
    out = {name: y == c for c, name in CLASSES.items()}
    out[OTHER] = ~np.isin(y, list(CLASSES))
    out["all parcels"] = np.ones_like(y, dtype=bool)
    return out


data = {}
for split, regions in (("training frh01-frh03", ("frh01", "frh02", "frh03")), ("test frh04", ("frh04",))):
    parts = [per_parcel(r) for r in regions]
    print(f"mask parameters ({regions[0]}): {parts[0][4]}")
    y = np.concatenate([p[0] for p in parts])
    n_all = np.concatenate([p[1] for p in parts])
    n_clear = np.concatenate([p[2] for p in parts])
    n_gs = np.concatenate([p[3] for p in parts])
    data[split] = (y, n_all, n_clear, n_gs)

print("\n=== Dates per parcel (all L2A dates without NaN bands) and clear dates (clear-date mask) ===")
for split, (y, n_all, n_clear, n_gs) in data.items():
    print(f"\n-- {split} ({len(y):,} parcels)")
    for name, m in groups(y).items():
        share = n_clear[m].sum() / n_all[m].sum()
        print(f"  {name:15s} n={m.sum():7,d} | all dates {describe(n_all[m])} | clear dates {describe(n_clear[m])} "
              f"| clear share {100 * share:4.1f}% | clear Apr-Sep {describe(n_gs[m])} "
              f"| no clear date {100 * (n_clear[m] == 0).mean():4.2f}% | <5 clear {100 * (n_clear[m] < 5).mean():4.2f}%")

print("\n=== Phenology block: dates with cloud fraction exactly 0 (n_clear_obs in phenology_*.npz) ===")
for split, fname in (("training frh01-frh03", "phenology_train.npz"), ("test frh04", "phenology_eval.npz")):
    z = np.load(f"{ROOT}artifacts/{fname}")
    cols = list(z["columns"])
    n0 = z["features"][:, cols.index("n_clear_obs")]
    y = z["labels"]
    assert np.array_equal(y, data[split][0])
    print(f"\n-- {split}")
    for name, m in groups(y).items():
        print(f"  {name:15s} cloud-free (CLD=0) dates {describe(n0[m])} | none {100 * (n0[m] == 0).mean():4.2f}%")
    nan_share = {c: np.isnan(z["features"][:, i]) for i, c in enumerate(cols)}
    for name, m in groups(y).items():
        worst = sorted(((100 * nan_share[c][m].mean(), c) for c in cols), reverse=True)[:3]
        print(f"  {name:15s} most-missing phenology features: " + ", ".join(f"{c} {v:.1f}%" for v, c in worst))

print("\n=== Verifier monthly means (12 months x 13 channels): share of parcel-months without a clear date ===")
f = np.load(f"{ROOT}artifacts/orchard_verifier_final/features_seed42.npz")
for split, key in (("training frh01-frh03", "train"), ("test frh04", "eval")):
    mon = f[f"{key}_monthly"].reshape(-1, 12, 13)
    miss = np.isnan(mon[:, :, 0])  # a month is missing for all 13 channels at once
    y = data[split][0]
    print(f"\n-- {split}")
    for name, m in groups(y).items():
        per_month = 100 * miss[m].mean(0)
        print(f"  {name:15s} missing months per parcel {describe(miss[m].sum(1))} | "
              "by month (%): " + " ".join(f"{v:4.0f}" for v in per_month))
