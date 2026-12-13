# BANKING77 — E05–E09

A continuation of the E01–E03 baseline package. Run `run_banking77_contrastive.ipynb` in Colab after uploading `banking77_contrastive.zip` to `MyDrive/NLP_BANKING77/`. Do not delete the previous dataset, splits, embeddings or results. The original baseline sources are included unchanged (`src/run.py` and `README_baselines.md`).

## Protocol

Same HF dataset, nested support sets (5/10 examples per class), fixed validation set (5 labeled examples per class), seeds 42/123/777 and BGE model revision as the prior run. The old manifest and exact cache keys are reused via the original data and embeddings modules. Default: validation only. The test option loads validation-trained checkpoints and refuses missing checkpoints. Published results on other splits are historical references, not strict SOTA comparisons. The 77 descriptions are manually drafted with AI assistance from class names only; no validation/test utterances are used. Some near-synonymous class names are ambiguous; descriptions are an approximation of their meanings. Descriptions provide extra semantic supervision and this is not a label-text-free setting.

## Experiments

- E05: CE with a learned cosine classifier on a shared residual projection head.
- E06: E05 + supervised contrastive loss over all non-self same-class positives.
- E07: E05 + label alignment loss over all 77 label descriptions.
- E08: CE + SupCon + label alignment.
- E09: use E08 checkpoint, average normalized support embeddings per class, normalize means, mix with normalized description embeddings (alpha=0.7 support, 0.3 description), normalize again and predict using cosine similarity. No additional optimization. `prototype_diagnostics.csv` compares the same projected centroid with and without label descriptions, to isolate inference-time label contribution.

All models are frozen BGE + the same residual 768→128→768 MLP, dropout 0.1, residual scale 0.1, cosine classifier temperature 0.07. E05–E08 use full support set as one batch, 60 AdamW updates (lr .001, weight decay .01), fixed epochs, no validation-based stopping. SupCon and label loss weights .5 each. E09 uses same E08 head. This is the initial configuration, not tuned or guaranteed to outperform E02. The full-batch setup avoids batches without positive pairs, and allows cheap training on CPU or T4. Encoder batch size 64 is only for encoding; lower to 16/32 for OOM.

## Run outside Colab

```bash
pip install -r requirements.txt
python -m tests.smoke_contrastive
python -m src.run_contrastive --root /path/to/NLP_BANKING77 --stage val --experiments E05 E06 E07 E08 E09
```

PyTorch is expected to be preinstalled (Colab). Install an appropriate PyTorch wheel separately if running locally. No model or dataset is included; the dataset is loaded through HF `datasets` when no saved dataset exists. The first run reuses the query cache if present and only encodes the 77 label descriptions. No transformer fine-tuning. Use `--device cpu` if desired.

## Outputs

`results/<protocol>/<encoder-tag>/contrastive_v1/<configuration-hash>/val/`: metrics.csv, predictions.csv, summary.csv, prototype_diagnostics.csv, run_config.json. Checkpoints and training curves are in the sibling `checkpoints/` directory, and exact label descriptions are copied beside them. Changing hyperparameters creates a new configuration directory; rerunning the same configuration reuses completed checkpoints. Baselines remain untouched. Timing fields for E09 exclude the reused E08 training from `fit_predict_seconds` (separately recorded as `head_fit_seconds`). Notebook generates combined baseline comparison and exports result tables, plots, training histories, split manifest and descriptions, excluding embedding matrices and checkpoints.

Validation/test evaluation is deterministic for fixed checkpoints; training is seeded but bitwise reproducibility across hardware and library versions is not guaranteed. Offline synthetic tests check the implementation and resume/test path; real BANKING77 scores must be obtained in Colab.
