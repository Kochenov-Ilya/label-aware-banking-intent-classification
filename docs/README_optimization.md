# BANKING77 — optimization E10–E15

Upload `banking77_optimization.zip` and `run_banking77_optimization.ipynb` to the same `MyDrive/NLP_BANKING77` directory. Run notebook in order with a T4 GPU (CPU also supported). The archive includes the unchanged previous baseline and contrastive modules; their instructions are in `README_baselines.md` and `README_contrastive.md`.

## Experiments
- E10: tuned CE + label alignment (no SupCon).
- E11: tuned CE + SupCon + label alignment.
- E12: E11 with class weights initialized from the single label description, retaining the initial random row norms.
- E13: E11 with two descriptions per class; normalize mean of projected descriptions. The second descriptions were authored using AI from the label names and first descriptions only, without validation/test examples. First description and cached vector are unchanged.
- E14: E11 with hard-negative label loss; top 5 other descriptions by frozen cosine similarity have denominator weight 2 (add log(2) to corresponding logits). Correct-class logit is unchanged.
- E15: select source head among E10–E14 separately per shot by mean validation accuracy; convex mixture of its classifier probabilities, E02 logistic regression probabilities (C=10), and projected support-centroid probabilities (softmax of cosine/temperature, alpha=1). Grid step 0.25, 15 combinations including pure components; one set of weights per shot shared across seeds. E15 does not train a new head. This is score/probability fusion, not raw-logit fusion. No claim of calibrated probabilities.

## Search and evaluation
Default 12 fixed candidate configurations per family and shot, including original settings. Screen on seed 42, then evaluate top 3 on the other two seeds. Choose highest mean accuracy, then macro-F1, then fewer epochs. E12–E14 use the selected E11 configuration unchanged, each independently. 72 tuning fits + 30 final fits at most; 36 final validation rows. All runs use same cached BGE revision, nested split manifest, seeds and shots as E01–E09. Only 77 alternate descriptions need encoding if the old cache exists. The original official test is not encoded or scored by this runner. The same 385 labeled dev examples in the class-balanced validation set are used for tuning and reporting; dev results are optimistic and are not an independent test estimate. The additional validation labels and label descriptions must be disclosed. Do not compare directly with published results under a different protocol.

## Run outside notebook
```bash
pip install -r requirements.txt
python -m tests.smoke_optimization
python -m src.run_optimization --root /path/to/NLP_BANKING77 --trials 12 --top 3 --device auto
```
PyTorch is assumed installed (Colab default). `--trials 6 --top 2` is a reduced search, with a different results directory. Cache keys preserve the original encoder revision and row order. Completed trial JSONs and final checkpoints are reused on rerun with identical settings/software/device; interrupted individual training is restarted. Previous files are not overwritten. New results under `results/<protocol>/<encoder>/optimization_v1/<signature>/val/`. `selected_configs.json` records per-shot choices, checkpoint names and fusion settings; final official test evaluation should use these frozen choices without further tuning. The notebook exports `optimization_results.zip` without embeddings or model weights, which stay on Drive.

## Files
`src/optimization.py`: candidates, fit, losses, hard negatives, inference; `src/run_optimization.py`: search, persistence, results; `data/label_descriptions_multi.json`: two descriptions for each class; `tests/smoke_optimization.py`: synthetic end-to-end and resume check. Results: `tuning_trials.csv`, `fusion_grid.csv`, `selected_configs.json`, `metrics.csv`, `summary.csv`, `predictions.csv`, `run_config.json`, `COMPLETE.json`, checkpoint histories. Notebook also produces combined E01–E15 (excluding E04 unless already present) summary and graph using exact prior configuration.
