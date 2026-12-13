# BANKING77: final locked test evaluation (E01–E25)

Upload `banking77_final.zip` and `run_banking77_final.ipynb` to the existing
`MyDrive/NLP_BANKING77` folder. Keep all original results, caches, data and checkpoints.
Use L4 or A100 (the original Qwen3 validation embeddings were BF16). No neural
training is performed. TF-IDF and Logistic Regression are refit deterministically
on the exact same support splits, because their weights were not saved.

## Run

From the extracted archive directory (after installing requirements_final.txt):

```bash
python -m src.final_evaluation --root /content/drive/MyDrive/NLP_BANKING77 --group preflight
python -m src.final_evaluation --root /content/drive/MyDrive/NLP_BANKING77 --group bge
python -m src.final_evaluation --root /content/drive/MyDrive/NLP_BANKING77 --group qwen
python -m src.final_evaluation --root /content/drive/MyDrive/NLP_BANKING77 --group setfit
python -m src.final_evaluation --root /content/drive/MyDrive/NLP_BANKING77 --group e2e
python -m src.final_evaluation --root /content/drive/MyDrive/NLP_BANKING77 --group report
```

The notebook runs these independent commands. Lower `HEAVY_BATCH` or `QWEN_BATCH`
if VRAM is insufficient; the Qwen dtype is locked, not changed to FP16. Use a
BF16-capable GPU. Only load your own trusted SetFit checkpoints (pickle files).

## Frozen protocol

`data/frozen/locked_config.json` contains the exact six validation configurations,
original support indices, model revisions, class-description hashes, selected HPO
configurations, fusion weights and paths extracted from the provided
`advanced_results.zip`. E15 is the primary method and E02 the primary baseline
in both shot regimes. E15 5-shot uses E10 (head .5, centroid .5); E15 10-shot
uses E14 (head .25, LogReg .75). E22 uses its original Qwen selections.
The script refuses missing or changed validation configurations, manifests and
missing checkpoints; no fallback neural training. Checkpoint inventory tracks
paths and sizes, not cryptographic hashes of the multi-GB weights. Test dataset
fingerprint is recorded. Evaluation is on all 3080 official test rows. Exact
normalized text overlaps are reported, not silently deleted. A sensitivity
analysis excludes overlaps with support or validation. The validation replay
agreement reports possible drift (warning below 99%, not a tuning criterion).
Different library/GPU versions can yield small differences. Check these warnings
before relying on the results; don't tune based on test. Original versions are
recorded in the locked config, actual versions in environment.json.

## Outputs

`final_evaluation_v1/<lock hash>/`: per-run restartable results, `metrics.csv`,
`summary.csv`, `predictions.csv`, `validation_vs_test.csv`, `validation_replay.csv`,
`paired_bootstrap.csv`, `ablation.csv`, `per_class_accuracy.csv`,
`confused_pairs.csv`, `error_examples.csv`, `overlap_audit.csv`,
`overlap_sensitivity.csv`, confusion matrices, PNG/PDF figures and COMPLETE.json.
`final_results.zip` contains report-ready outputs, split manifest and lock, but
not model weights. Send this archive for report preparation.

The paired percentile bootstrap resamples the same test queries across paired
methods and averages differences over the three fixed support seeds (10,000
replicates). These intervals do not capture all variation from resampling training
sets; no multiple-testing correction is applied. E15 vs E02 is prespecified;
other intervals are exploratory. We use 5 additional validation examples per class
and custom nested support splits, so published metrics are not automatically
comparable and no SOTA claim is implied. Top-3 uses the same class ranking as each
method. All metrics are fractions (0–1) in CSV. Standard deviations are sample SD
across seeds. Error counts across seeds count the same query more than once.

The archive includes prior training source code unchanged except optional forced
Qwen dtype. No full Colab/Hugging Face/GPU execution is possible in the local
creation environment. The notebook runs with existing checkpoints on your Drive.
