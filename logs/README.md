# Logs behind the paper

Copies of the experiment outputs that every number in the paper comes from, plus every log the repository
README cites. Paths mirror `artifacts/`, where the scripts write them: `logs/X` is a copy of `artifacts/X`.
The logs are kept as the runs produced them; a few name arms by their working titles (below).
The exception is `logs/revision/`, which the scripts in `scripts/revision/` write or print (last section).

Table and figure numbers refer to the paper. "Means of three seeds" in the paper are means of the per-seed
rows printed here.

## Data

| File | Backs |
| --- | --- |
| `dataset_summary.log` | Section 3.1 and Table 1: parcels and classes per region and split, series lengths (median dates, share under 45 dates), clear dates, parcels without an L1C series, raw L2A observations with a non-zero cloud fraction (60–68%); orchards per region and per rotation fold (Section 4.7). Written by `scripts/data/dataset_summary.py --raw` |

## Comparison with other systems (Table 2, Section 4.3)

| File | Backs |
| --- | --- |
| `meta_protocol_final.log`, `.json` | Final meta-classifier at the three selection rules and its orchard AP, 35.3 (arm `final`; `noexperts` = one network instead of the three-seed average); naive vs cross-fitted selection (Section 4.2); pretrained MSResNet reference (80.77%) |
| `orchard_verifier_final/verify_seed{42,1,2}.log`, `.json` | Meta + verifier row, orchard AP 39.1; Table 4 |
| `model_metrics_frh04.log`, `.json` | Paired rows on the 122,557 parcels with an L1C series: pretrained MSResNet (8-view inputs), meta-classifier, final system; confusion matrices and micro / macro scores |
| `fig2_ap.log` | Orchard AP of the pretrained MSResNet (18.8), meta-classifier and verifier on those parcels; Fig. 3c (Fig. 2c before the first revision) |
| `run_cascade_eval.log` | Four-tier cascade row (79.65%, orchard recall 21.74%); cascade cereal accuracy 95.0% with eight views vs 86.5% zero-padded (Section 4.4) |
| `meta_vs_l2a_network_3seeds.log` | L2A MSResNet on its own vs the meta-classifier |
| `meta_protocol_l2anet_dial.log` | L2A MSResNet with the same decoding dial (arm `l2anetdial`), paired against the final system |
| `meta_protocol_e2e.log`, `e2e/paired_ap_ci.log` | Class-weighted L2A MSResNets (`orchw10*`: orchards ×10; `sqrtinv*`: inverse square-root frequency; `*dial` = same dial, `*adj` = logit-adjusted) and their orchard AP against the final system |

## Ablations (Table 3, Section 4.4)

| File | Backs |
| --- | --- |
| `meta_protocol_table2_final.log`, `.json` | Table 3 accuracy-first columns, final configuration: the final design (`final`) with its network block removed (`none`) or replaced by the 3-seed L1C average (`l1cnet`) or the 3-seed all-dates L2A average (`l2aall`) |
| `table2_final_at81.log` | Table 3 recall at accuracy ≥ 81% and orchard AP, with paired intervals (`scripts/meta/recall_at_accuracy_floor.py`) |
| `table2_final_ap_ci.log` | Table 3 orchard AP differences, paired intervals (`paired_ap_ci.py`; `noexpens` = final, `noexpnone`, `noexpl1cens`, `noexpallens`) |
| `meta_protocol_cloud_3seeds.log`, `meta_protocol_l1c_control.log`, `l1c_control_eval.log`, `cloud_ap_ci81_3seeds.log`, `max_orchard_at81_3seeds.log` | The same comparison in the earlier configuration (expert blocks included, one network per seed; README); the L2A and L1C networks on their own, and clear vs all dates for the network alone |
| `meta_protocol_frh04.log` | Eight-view inputs vs zero-padded inputs: +0.36 to +0.50 accuracy (`msfix` vs `aligned`) |
| `meta_protocol_pheno.log` | Phenology, added before the L2A network: +8–10 orchard recall at the accuracy-first and orchard-first points, orchard AP 22.4 → 26.5 (`pheno` vs `msfix`) |
| `meta_protocol_noexperts.log` | Dropping the expert blocks (`noexperts`) |
| `meta_protocol_checks245.log` | Dropping the pretrained L1C networks (`l2anet` vs `noexperts`); three-network ensemble (`noexpens`) |
| `meta_protocol_indices.log` | Vegetation indices as network inputs |
| `check3_decode_phenomsclear.log` | Decoding choices: CatBoost blend, orchard multiplier `m`, biases |

## Stacking leakage (Table 5, Section 4.6)

| File | Backs |
| --- | --- |
| `meta_protocol_leakage_final.log`, `.json` | Final design trained on frh01–frh03 vs on out-of-fold frh04 outputs (`final` vs `finaloof`) |
| `leakage/leakage_ap_ci.log` | Orchard AP of the two, paired intervals |

## Region rotation (Table 6, Fig. 4, Section 4.7)

| File | Backs |
| --- | --- |
| `rotation/<region>/protocol_B.log` | Rotation-safe design (arm B) with each region held out |
| `rotation/<region>/protocol_ablation.log` | Arms A (no L2A network) and D (no phenology) |
| `rotation/<region>/verify[_seed<s>].json` | Verifier per held-out region and seed |
| `rotation/rotation_ap_ci.log` | Orchard AP intervals for checks 1–2 (B vs A, B vs D) |
| `rotation/run.log` | Driver log of the whole rotation, including verifier AP intervals (check 3) |
| `rotation/diagnosis.log`, `verifier_diagnosis.json` | Post-hoc analysis of the verifier on frh03 |

## Development (`logs/development/`)

Text copies of older console logs, without progress bars and local folder paths.

| File | Backs |
| --- | --- |
| `l2a_network_seed{42,1,2}.log` | Training of the three L2A networks: accuracy before and after the BatchNorm statistics are recomputed (Section 3.3), training and eight-view times (Table S12) |
| `pretrained_networks_pass.log` | Table S12: eight-view pass of the pretrained networks |
| `cascade_sweep_june_{a,5k,10k}.log`, `cascade_eval_june.log` | Section S1: random search over the decoding parameters of the earlier, L1C cascade (June 2026) |

## First revision (Supplementary Tables S1–S15)

Post-hoc analyses in `logs/revision/`; the script of the same name is in `scripts/revision/` unless another one is
given. A temporary folder path was removed from four `verifier_checks` logs; nothing else was edited. `M1` and `M3`
in the summary log are working titles.

| File | Backs |
| --- | --- |
| `clear_dates_by_class.log`, `clear_vs_cloud_free_dates.log`, `mask_decomposition.log` | Table S2: clear dates by class, what each step of the clear-date test removes, and changed thresholds |
| `meta_operating_points.log`, `verifier_operating_points_seed{42,1,2}.log` | Tables S3 and S7: operating points with intervals and counts, candidate threshold, precision at fixed recall, selection floors |
| `rotation_operating_points.log`, `rotation_verifier_intervals.log` | Table S4 |
| `pooled_intervals.log` | Table S5: seed against spatial variability |
| `training_region_thresholds_seed{42,1,2}.log`, `.json` | Table S6: operating points chosen on the training regions only |
| `verifier_variants_seed{42,1,2}.log`, `.json` | Table S7: ways to combine the meta and verifier scores; candidate threshold |
| `thresholds_and_variants_summary.log` | Means over the seeds of the two rows above (`summarize_thresholds_and_variants.py`) |
| `verifier_checks_seed*.log`, `.json` | Table S8: feature groups removed, 5 and 20 neighbors (`parcel_centroids.py` first, log `parcel_centroids.log`); confusion of the verifier's errors |
| `one_vs_two_stages.log` | Table S9 |
| `macro_f1_seven_classes.log` | Macro F1 over the seven classes with enough test parcels (Section 4.3) |
| `parcel_sets.log` | Parcels with an L1C series, an L2A series, or both (Section 3.1) |
| `l1c_missingness.log` | Accuracy on the 151 test parcels without an L1C series (Section 3.1) |
| `expert_blocks_ap_ci.log` | Orchard AP with and without the expert blocks, paired intervals (`scripts/meta/paired_ap_ci.py`) |
| `size_control_{run,protocol,ap_ci,folds}.log` | Table S13 (a, b): meta-classifier trained on one fifth of the training regions |
| `nested_stacking_{run,protocol,ap_ci}.log` | Table S13 (c, d): training features from out-of-fold networks |
| `phenology_sensitivity_{run,protocol,ap_ci}.log`, `phenology_sensitivity_summary.json` | Table S14 (scored by `score_phenology_sensitivity.py`) |
| `further_checks.log`, `l1c_missing_everywhere.log` | Table S15 (`parcel_centroids.py` first): the verifier against the blend, distance to the training regions, labels needed for calibration, L1C features missing for all parcels |
| `cascade_dial.log` | Section S1: the cascade with the decision dial |

Tables S10 and S11 come from `model_metrics_frh04.json`; the second part of Table S3 from `meta_protocol_e2e.log`.

## Cited in the README only

| File | Backs |
| --- | --- |
| `model_metrics_cascade_frh04.log` | Cascade decoded from the cached outputs (79.66% / 21.2%), vs the live run in `run_cascade_eval.log` |
| `ablate_meta_layouts_msfix.log` | Feature-layout ablation (full / compact / minus-block layouts) |

Interval resamples: 2,000 for accuracy, recall and precision (`evaluate_meta_protocol.py`, recorded as
`n_boot` in the `.json` files), 1,000 for orchard AP.
