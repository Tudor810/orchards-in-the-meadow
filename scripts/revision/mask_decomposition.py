"""What each test of the clear-date mask removes on frh04, by class, and how the number of clear dates moves
when one threshold is changed (data side only; no model is retrained).

Read-only: reads the raw BreizhCrops L2A HDF5 (breizhcrops_dataset/2017/L2A/frh04.h5) with the same row
filtering as scripts/data/build_series_store.py and the mask function src/agricultureai/data/cloud_mask.py.
Stratified sample: all 552 frh04 orchards plus N (default 5,000; seed 0) random parcels of each of permanent
meadows, temporary meadows and the other classes (the full region would take ~13 min).
Run from the repository root:
  PYTHONPATH=src .venv/Scripts/python.exe <this script> [N]
"""
import sys
import time

import breizhcrops as bzh
import h5py
import numpy as np

from agricultureai.data.cloud_mask import L2A_B2, L2A_CLD, L2A_EDG, L2A_SPECTRAL, clear_observation_mask

BASE = dict(max_cloud=0.1, max_blue=1200.0, max_edge=0.5, spike=0.15, spike_gap_days=20)
VARIANTS = {
    "base (paper)": {},
    "max_cloud 0": dict(max_cloud=0.0),
    "max_cloud 0.05": dict(max_cloud=0.05),
    "max_cloud 0.2": dict(max_cloud=0.2),
    "max_cloud 0.3": dict(max_cloud=0.3),
    "max_blue 0.10": dict(max_blue=1000.0),
    "max_blue 0.15": dict(max_blue=1500.0),
    "no blue test": dict(max_blue=1e9),
    "no edge test": dict(max_edge=1e9),
    "spike off": dict(spike=0.0),
    "spike 0.10": dict(spike=0.10),
    "spike 0.20": dict(spike=0.20),
}
CLASS = {5: "orchards", 7: "perm. meadows", 8: "temp. meadows"}

per_group = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
store = np.load("artifacts/series_store/frh04.npz")
ds = bzh.BreizhCrops("frh04", level="L2A")
all_paths = ds.index["path"].tolist()
assert np.array_equal(ds.index["id"].to_numpy(), store["parcel_ids"])
all_group = np.array([CLASS.get(int(c), "other") for c in store["labels"]])
# stratified sample: every orchard, `per_group` random parcels (seed 0) of each other group
rng = np.random.default_rng(0)
rows = np.sort(np.concatenate([np.flatnonzero(all_group == g) if g == "orchards" else
                               rng.choice(np.flatnonzero(all_group == g), per_group, replace=False)
                               for g in ("orchards", "perm. meadows", "temp. meadows", "other")]))
paths = [all_paths[i] for i in rows]
group = all_group[rows]
n = len(rows)
print(f"sample: {n:,} parcels (" + ", ".join(f"{g} {(group == g).sum():,}" for g in np.unique(group)) + ")")

t0 = time.time()
cnt = {k: np.zeros(n, np.int64) for k in VARIANTS}
steps = {k: np.zeros(n, np.int64) for k in ("dates", "cld0", "cld_le_0.1", "edge_fail", "blue_fail", "spike_removed")}
with h5py.File(ds.h5path, "r") as h5:
    for i in range(n):
        raw = np.array(h5[paths[i]])
        raw = raw[~np.isnan(raw[:, L2A_SPECTRAL]).any(axis=1)]
        cld, edg, b2 = raw[:, L2A_CLD], raw[:, L2A_EDG], raw[:, L2A_B2]
        steps["dates"][i] = len(raw)
        steps["cld0"][i] = (cld == 0).sum()
        c_ok = cld <= 0.1
        steps["cld_le_0.1"][i] = c_ok.sum()
        steps["edge_fail"][i] = (c_ok & (edg > 0.5)).sum()
        steps["blue_fail"][i] = (c_ok & (edg <= 0.5) & (b2 >= 1200)).sum()
        pre_spike = clear_observation_mask(raw, **{**BASE, "spike": 0.0})
        for k, v in VARIANTS.items():
            m = clear_observation_mask(raw, **{**BASE, **v})
            cnt[k][i] = m.sum()
        steps["spike_removed"][i] = pre_spike.sum() - cnt["base (paper)"][i]
print(f"read {n:,} parcels in {time.time() - t0:.0f}s")

# consistency with the stored mask
off = store["offsets"]
c = np.concatenate([[0], np.cumsum(store["clear"].astype(np.int64))])
stored = (c[off[1:]] - c[off[:-1]])[rows]
print(f"recomputed base mask equals stored clear count for {100 * (stored == cnt['base (paper)']).mean():.2f}% of parcels")

print("\nShare of all dates (non-NaN rows) at each step, by class:")
print(f"{'class':15s} {'dates':>9s} {'CLD=0':>7s} {'CLD<=0.1':>9s} {'edge>0.5':>9s} {'blue>=.12':>10s} {'spike':>7s} {'clear':>7s}")
for g in ("orchards", "perm. meadows", "temp. meadows", "other"):
    m = group == g
    d = steps["dates"][m].sum()
    row = [100 * steps[k][m].sum() / d for k in ("cld0", "cld_le_0.1", "edge_fail", "blue_fail", "spike_removed")]
    row.append(100 * cnt["base (paper)"][m].sum() / d)
    print(f"{g:15s} {d:9,d} " + " ".join(f"{v:8.2f}%" for v in row))

print("\nClear dates per parcel under one-threshold changes (median [IQR]; total change vs paper setting):")
base_tot = {g: cnt["base (paper)"][group == g].sum() for g in ("orchards", "perm. meadows", "temp. meadows")}
for k in VARIANTS:
    parts = []
    for g in ("orchards", "perm. meadows", "temp. meadows"):
        x = cnt[k][group == g]
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        parts.append(f"{g} {med:.0f} [{q1:.0f}-{q3:.0f}] {100 * (x.sum() / base_tot[g] - 1):+5.1f}%")
    same = 100 * (cnt[k] == cnt["base (paper)"])[group != "other"].mean()
    print(f"  {k:15s} | " + " | ".join(parts) + f" | parcels with unchanged count {same:5.1f}%")
