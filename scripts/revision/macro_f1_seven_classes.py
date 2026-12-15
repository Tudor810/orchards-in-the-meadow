"""Macro P / R / F1 over the 7 represented classes (without sunflower and nuts).

Reads the paired confusion matrices of logs/model_metrics_frh04.json (122,557 parcels; rows = true class).
Per-class scores come from the full 9-class confusion matrix (a parcel predicted as sunflower or nuts still
counts as an error for its true class); only the averaging drops the two classes. Run from the repo root.
"""

import json

import numpy as np

d = json.load(open("logs/model_metrics_frh04.json"))
names = d["class_names"]
keep = [i for i, n in enumerate(names) if n not in ("sunflower", "nuts")]
print(f"parcels {d['parcels']:,}; classes kept: {[names[i] for i in keep]}")
for key, model in d["models"].items():
    rows = {}
    for seed, s in model["seeds"].items():
        cm = np.array(s["confusion"], dtype=float)
        tp = np.diag(cm)
        prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
        rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
        rows[seed] = {"macro9_f1": 100 * f1.mean(), "macro7_p": 100 * prec[keep].mean(),
                      "macro7_r": 100 * rec[keep].mean(), "macro7_f1": 100 * f1[keep].mean()}
    print(f"\n{model['label']} [{key}]")
    for seed, r in rows.items():
        print(f"  seed {seed:>2}: macro-F1 (9 classes) {r['macro9_f1']:.2f} | 7 classes: P {r['macro7_p']:.2f} "
              f"R {r['macro7_r']:.2f} F1 {r['macro7_f1']:.2f}")
    if len(rows) > 1:
        for k in ("macro9_f1", "macro7_p", "macro7_r", "macro7_f1"):
            v = np.array([r[k] for r in rows.values()])
            print(f"  mean+/-sd {k}: {v.mean():.2f} +/- {v.std(ddof=1):.2f}")
