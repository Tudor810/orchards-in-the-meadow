"""Parcel sets of frh04 in the L2A and L1C series stores (run from the repo root)."""
import numpy as np

a, b = np.load("artifacts/series_store/frh04.npz"), np.load("artifacts/series_store_l1c/frh04.npz")
ia, ib, la, lb = a["parcel_ids"], b["parcel_ids"], a["labels"], b["labels"]
both = np.intersect1d(ia, ib)
only_a, only_b = np.setdiff1d(ia, ib), np.setdiff1d(ib, ia)
print(f"L2A parcels {len(ia):,} (unique {len(np.unique(ia)):,}), orchards {(la == 5).sum()}")
print(f"L1C parcels {len(ib):,} (unique {len(np.unique(ib)):,}), orchards {(lb == 5).sum()}")
print(f"paired {len(both):,}; L2A only {len(only_a)}; L1C only {len(only_b)}")
print(f"orchards: paired {(la[np.isin(ia, both)] == 5).sum()}, L2A only {(la[np.isin(ia, only_a)] == 5).sum()}, L1C only {(lb[np.isin(ib, only_b)] == 5).sum()}")
ka, kb = np.argsort(ia), np.argsort(ib)
same = la[ka][np.isin(ia[ka], both)] == lb[kb][np.isin(ib[kb], both)]
print(f"labels agree on paired parcels: {same.mean() * 100:.2f}%")
