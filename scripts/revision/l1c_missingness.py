"""Effect of the missing L1C series (151 test / 394 training parcels) on the final meta-classifier.

Read-only. Sources:
  artifacts/cached_logits_{train,eval}.pt         labels, parcel ids, msresnet/transformer_l1c_matched flags
  artifacts/pruned_proba_cache_noexpens{,_seed1,_seed2}/proba_pair_compact_m1.npz
      final meta-classifier (no expert blocks, 3-seed L2A network), XGBoost and CatBoost probabilities, m = 1;
      the accuracy-first configuration of every fold and seed is the weighted blend 0.7 XGB + 0.3 CatBoost, no biases
  artifacts/pruned_proba_cache_l2anet{,_seed1,_seed2}/proba_pair_compact_m1.npz
      the same design trained WITHOUT the pretrained L1C networks (reference for parcels that lack them)
  artifacts/checkpoints/msresnet_l2a_clear_ens3/logits_eval.npz   the L2A network alone (3-seed mean logits)
Run from the repository root:  .venv/Scripts/python.exe <this script>
"""
import numpy as np
import torch

ORCH, MEADOWS = 5, (7, 8)
NAMES = ["barley", "wheat", "rapeseed", "corn", "sunflower", "orchards", "nuts", "perm_meadow", "temp_meadow"]

ev = torch.load("artifacts/cached_logits_eval.pt", map_location="cpu", weights_only=True)
tr = torch.load("artifacts/cached_logits_train.pt", map_location="cpu", weights_only=True)
y = ev["labels"].numpy()
ids = ev["parcel_ids"].numpy()
miss = ~ev["msresnet_l1c_matched"].numpy().astype(bool)
assert np.array_equal(miss, ~ev["transformer_l1c_matched"].numpy().astype(bool))
miss_tr = ~tr["msresnet_l1c_matched"].numpy().astype(bool)
y_tr = tr["labels"].numpy()
print(f"test parcels without L1C: {miss.sum()} of {len(y):,}; training: {miss_tr.sum()} of {len(y_tr):,}")
print("  test classes without L1C : " + ", ".join(f"{NAMES[c]} {int(((y == c) & miss).sum())}" for c in range(9) if ((y == c) & miss).any()))
print("  train classes without L1C: " + ", ".join(f"{NAMES[c]} {int(((y_tr == c) & miss_tr).sum())}" for c in range(9) if ((y_tr == c) & miss_tr).any()))

net = np.load("artifacts/checkpoints/msresnet_l2a_clear_ens3/logits_eval.npz")
assert np.array_equal(net["parcel_ids"], ids)
net_pred = net["features"].argmax(1)


def summary(name, pred, mask):
    acc = 100 * (pred[mask] == y[mask]).mean()
    po, to = pred[mask] == ORCH, y[mask] == ORCH
    tp = int((po & to).sum())
    return f"{name}: acc {acc:6.2f}% | orchards true {int(to.sum())}, predicted {int(po.sum())}, TP {tp}"


for seed, sfx in ((42, ""), (1, "_seed1"), (2, "_seed2")):
    z = np.load(f"artifacts/pruned_proba_cache_noexpens{sfx}/proba_pair_compact_m1.npz")
    p = 0.7 * z["p_xgb"] + 0.3 * z["p_cat"]
    pred = p.argmax(1)
    r = np.load(f"artifacts/pruned_proba_cache_l2anet{sfx}/proba_pair_compact_m1.npz")
    pred_ref = (0.7 * r["p_xgb"] + 0.3 * r["p_cat"]).argmax(1)
    print(f"\nseed {seed} (accuracy-first decode = 0.7 XGB + 0.3 CatBoost, m = 1, no biases)")
    for label, m in (("  without L1C (151)", miss), ("  with L1C (122,557)", ~miss)):
        print(summary(label + " final meta", pred, m))
        print(summary(label + " meta w/o L1C nets", pred_ref, m))
    # orchard ranking inside the 151: mean orchard probability of true orchards vs others
    print(f"  without L1C: mean orchard prob, true orchards {p[miss & (y == ORCH), ORCH].mean():.3f}, "
          f"others {p[miss & (y != ORCH), ORCH].mean():.3f}")
    # where the 151 rank in the orchard score among all parcels
print("\nL2A network alone (3-seed mean logits, argmax):")
print(summary("  without L1C (151)", net_pred, miss))
print(summary("  with L1C (122,557)", net_pred, ~miss))
