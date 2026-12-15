"""Cache parcel centroids (Lambert-93, metres) for frh01-frh04, using the package's own
agricultureai.verifier.geometry (the function the verifier's features stage uses). Read-only on the repository.
Run from the repository root: PYTHONPATH=src .venv/Scripts/python.exe <this script> <out.npz>"""
import sys, time
import numpy as np
from agricultureai.verifier import geometry
out = {}
t0 = time.time()
for r in ("frh01", "frh02", "frh03", "frh04"):
    ids = np.load(f"artifacts/series_store/{r}.npz")["parcel_ids"]
    g = geometry(r, ids)
    out[f"{r}_ids"], out[f"{r}_xy"] = ids, g[:, :2]
    print(r, len(ids), "missing geometry", int(np.isnan(g[:, 0]).sum()), f"{time.time() - t0:.0f}s", flush=True)
np.savez(sys.argv[1], **out)
