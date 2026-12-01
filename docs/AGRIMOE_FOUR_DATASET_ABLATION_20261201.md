# Frozen v9: four-dataset inference ablation

The December 1 request specifies the current frozen v9 checkpoint. This campaign extends the 14 Development interventions to every retained CDDM (1,168), PlantExpertVQA (108,865), AgMMU (768), and AgroMind (22,049) record. The sealed v9 correct-image result is the paired reference; there is no baseline regeneration, weight update, or new external inference. This is **inference intervention evidence**, not a retrained Dense/Standard/Semantic architecture comparison. The latter still requires a common pre-training parent and matched training per variant.

- 132,850 records × 14 interventions = 1,859,900 new generations, 476 shards; Dense-only dispatches first. Here Dense-only means zeroing all expert residuals while retaining the frozen dense path. The same checkpoint, cached inputs, question format, generation policy and scorer are used. Cached feature perturbations do not test raw-pixel or missing-modality robustness.
- Wrong-image assignment is a deterministic same-dataset/same-task bijection with a different visual hash. It is computed from the sealed input metadata, without labels or model outcomes.
- Up to five exclusive workers, 20 GiB per process, at least 24,000 MiB free on admission. Existing compute processes block dispatch; the resource check remains active in each worker, with a bounded wait before model load. Hard limits: 48 hours per job, 60 days per controller, up to 5,200 summed worker-wall hours, no automatic retries. These are bounds, not expected runtimes.
- Output `audit_summary.json` includes task and box details, main-score changes relative to v9, paired image-cluster confidence intervals and Holm correction over 56 contrasts. `paper_tables.md` provides the four-dataset scalar table. The frozen v9 archive and manuscript scores are preserved; this consumed-cohort analysis is not independent confirmation or Test-driven selection.

CPU tests:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q tests/test_four_dataset_ablation_v1.py tests/test_paper_campaign_v1.py tests/test_paper_campaign_v9.py
```

The full run was cancelled at the user's direction after launching one Dense-only worker, before predictions were saved. Its terminal state and interrupted receipt remain in the v1 output. V2 uses a fixed subset of 64 records per original registered task, selected by hash of sample identity from the verified retained manifests (no answers or prediction outcomes). It spans 28 strata: CDDM 64, PlantExpertVQA 576, AgMMU 320, AgroMind 832. All 14 conditions use the same 1,792 inputs, for 25,088 calls across 84 shards. The wrong-image bijection is within each selected registered task. The v9 reference is restricted to the same identities. Equal task sampling changes sample prevalence; AgMMU subset micro accuracy is not full-benchmark accuracy. All figures are exploratory paired inference ablations, not replacement benchmark scores. V2 keeps the clean-card gate and at most five workers, with a 7-day / 100 worker-hour cap and zero retries.
