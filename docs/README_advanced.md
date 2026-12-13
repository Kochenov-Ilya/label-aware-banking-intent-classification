# BANKING77 advanced experiments (E04, E16–E25)

Validation only. This archive extends the previous E01–E15 source code without modifying it. Use the same `MyDrive/NLP_BANKING77` directory and the existing `hf_nested_5_10_dev5_v1.json` manifest. The same 5/10-shot nested support sets (seeds 42,123,777) and fixed validation set (385 labels, additional to the support budget) are used. No official test predictions or model selection on test.

## Run in Colab

Upload `banking77_advanced.zip` and `run_banking77_advanced.ipynb` to that directory. Open the notebook, select GPU (L4 recommended for all blocks; T4 for Qwen/SetFit; L4 or A100 for end-to-end), and run cells in order. All blocks can be enabled separately with `RUN_QWEN`, `RUN_SETFIT`, `RUN_E2E`. Each block has a persistent result pointer; the export is updated after each successful block. Keep previous files, caches and checkpoints. Full training may need ~7–8 GB free Drive space, plus local model downloads. GPU memory and elapsed time depend on the runtime.

Install `pip install -r requirements_advanced.txt` if running locally. CLI examples:

```bash
python -m src.run_advanced --root /path/NLP_BANKING77 --block qwen --qwen-batch 32
python -m src.run_advanced --root /path/NLP_BANKING77 --block setfit --setfit-batch 16 --setfit-iterations 5
python -m src.run_advanced --root /path/NLP_BANKING77 --block e2e --epochs 4 --classes-per-batch 8
```

All default to both shots and three seeds. For a pilot, `--shots 5 --seeds 42` makes a separate configuration directory; its result must not be interpreted as a full evaluation. T4 OOM: reduce qwen batch to 16, SetFit batch to 8, or E2E classes per batch to 4 (changes optimization budget; rerun all E23–E25 consistently). Gradient checkpointing is on by default for E2E. No test switch in this launcher. Existing result folders are never overwritten by a different scientific configuration. Completed model checkpoints are reused; interrupted individual training starts again, not from its last epoch.

## Experiments

| ID | Method |
|---|---|
| E16 | Frozen Qwen3 + LogReg C=10 |
| E17 | Frozen Qwen3 + Nearest Centroid |
| E18 | Frozen Qwen3 + projection + CE, matched E20 parameters |
| E19 | Frozen Qwen3 + CE + Label Loss, transferred E10 config |
| E20 | Frozen Qwen3 + CE + SupCon + Label Loss, transferred E11 config |
| E21 | E20 + label hard negatives, k=5, weight=2 |
| E22 | Probability fusion of best E19–E21 head, E16 and projected support centroids; 15 validation weight combinations |
| E04 | Official SetFit package, BGE-base same revision, 1 pair-training epoch, 5 pair-sampling iterations, default sklearn classification head |
| E23 | BGE end-to-end + CE |
| E24 | BGE end-to-end + CE + Label Loss |
| E25 | BGE end-to-end + CE + Label Loss + SupCon |

Qwen3-Embedding-0.6B is pinned to `b07450f1875a5c6cba3efbc775ceea725141bca2`. Last non-padding token pooling, left padding, L2 normalization, max length 128. No retrieval prompt on queries or label descriptions (symmetric classification). Embedding cache includes model revision, input IDs/text/order, precision and pooling configuration. The head settings are taken from the actual uploaded optimization results (`data/bge_selected_configs.json`); there is no new head HPO. E18/E20/E21 use matched settings; E19 uses the independently tuned E10 settings, so its comparison to E18 is not a pure one-factor ablation. E22 is selected on validation.

E23–E25 all update the complete BGE encoder (CLS pooling) plus the residual projection/cosine head. All use the exact same support examples, deterministic balanced batches (2–3 queries per present class, each example once per epoch), 4 epochs, BGE LR 2e-5, head LR 1e-3, linear warmup/decay, weight decay .01, temperature .07, label weight .5, SupCon weight .25. E24/E25 encode all 77 label descriptions with gradient on every training step; E23 has no label loss. CUDA AMP (FP16 on T4 / BF16 where supported), FP32 losses. Final checkpoints store floating weights in FP16 to save disk; validation evaluates those same stored weights loaded into FP32. The baseline uses no external synthetic queries. No model selection by test or best validation epoch. End-to-end and SetFit do not reuse frozen query embeddings because their encoder weights change.

SetFit uses the original library and BGE checkpoint, not a custom approximation. Its pair count/training budget differs from the E2E ablation, so report as a competitive baseline, not a matched loss ablation.

## Output

`results/hf_nested_5_10_dev5_v1/advanced_v1/{qwen,setfit,e2e}/<config_hash>/val/`: `metrics.csv`, `summary.csv`, `predictions.csv`, `run_config.json`, `COMPLETE.json`, checkpoint files and available training histories. Qwen additionally saves `selected_configs.json` and `fusion_grid.csv`. The export `advanced_results.zip` includes previous result tables where available and new metadata/predictions/metrics (not weights or embeddings). Do not delete checkpoints before final test evaluation. A full run gives 42 Qwen + 6 SetFit + 18 E2E = 66 result rows, of which 24 Qwen heads, 6 SetFit and 18 end-to-end models are trained.

## Tests and limitations

`python -m tests.smoke_advanced` checks last-token pooling, balanced batching, gradient flow through a tiny encoder, FP16 checkpoint reload, synthetic E16–E22, fusion, and rerun. Actual remote model loading, SetFit training and real BGE GPU training require Colab and have not been executed locally. The previous validation set is used to select configurations; only independent official test results support final claims. Model pretraining overlap with BANKING77 cannot be ruled out from public metadata alone.

References: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B ; https://huggingface.co/BAAI/bge-base-en-v1.5 ; https://huggingface.co/docs/setfit/ ; https://github.com/huggingface/setfit/releases/tag/v1.2.0
