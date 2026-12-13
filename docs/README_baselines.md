# BANKING77 — E01–E03

First stage of Label-Aware Contrastive Learning for Few-Shot Banking Intent Classification.

## Run in Colab
1. Put `banking77_baselines.zip` into `MyDrive/NLP_BANKING77/`.
2. Open `run_banking77_baselines.ipynb` in Colab. Select a GPU runtime if available.
3. Run all cells. The default stage is validation only. The optional test cell is disabled until the method and hyperparameters are frozen.

Data are downloaded by `datasets.load_dataset('PolyAI/banking77')` and saved on Drive. No CSV download or manual data preparation is needed.

## Protocol
- Dataset: https://huggingface.co/datasets/PolyAI/banking77 (CC BY 4.0).
- Official train: 10,003; official test: 3,080; 77 labels.
- Hold out 5 examples per class from official train (385 labels, seed 2026), fixed for all runs. Training uses 5 or 10 examples per class (385 or 770), seeds 42/123/777. 5-shot is nested in 10-shot. No normalized text overlap between training and validation. Official test is not altered.
- This is our own deterministic sampling protocol, **not** the published DNNC/CPFT split. Validation labels are additional to the K-shot training budget. Compare methods within this protocol; published figures are contextual, not a direct SOTA claim.
- All preprocessing for TF-IDF and Logistic Regression is fitted only on each K-shot training subset. Frozen embeddings can be cached jointly without supervised fitting. No encoder fine-tuning.
- E01: word 1–2 and character 3–5 TF-IDF + Logistic Regression (C=10).
- E02: normalized BGE embeddings + Logistic Regression (C=10).
- E03: normalized BGE embeddings + cosine nearest centroid.
- Default encoder: BAAI/bge-base-en-v1.5, pinned in notebook to a5beb1e3e68b9ab74eb54cfd186867f64f240e1a. 128-token cap. BGE is used without retrieval instruction because this is classification.
- Accuracy and Macro-F1; report mean and sample SD over three support-set draws. The same seeds/splits apply to all methods. No hyperparameter search in E01–E03.

## CLI (optional)
From the extracted archive directory:
```bash
python -m pip install -r requirements.txt
python -m src.run --root /path/to/drive/NLP_BANKING77 --stage val --encoder BAAI/bge-base-en-v1.5 --revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a --experiments E01 E02 E03
```
Use `--stage test` only for frozen configurations. Use a pinned model revision for every backbone. For CPU-only runs, use `--batch-size 16` if needed. If running only E01, no encoder is downloaded.

## Persistent output on Drive
- `data/banking77_hf/`: Hugging Face dataset snapshot
- `splits/hf_nested_5_10_dev5_v1.json`: exact row indices and label mapping
- `splits/class_counts.csv`, `eda.json`: train statistics
- `cache/embeddings/<encoder>/`: NPZ with `row_ids` and `vectors`, plus model settings JSON
- `results/<protocol>/<encoder--revision--len128>/<val|test>/`: `metrics.csv`, `summary.csv`, `predictions.csv`, `run_config.json`
- `baseline_results.zip`: compact export produced by the notebook (results and splits, not raw data/weights)

Cached support/validation embeddings cover the union of selected examples across all seeds and K. The test cache is created separately only when test is requested. Later models can reuse the split manifest and embedding row IDs. The notebook runs code from local `/content`, keeping data/results on Drive. Model downloads use Colab's local HF cache; the persistent embedding cache avoids re-downloading for repeat runs of the same partition.

## References
- Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders: https://arxiv.org/abs/2003.04807
- BANKING77 data card: https://huggingface.co/datasets/PolyAI/banking77
- BGE model card: https://huggingface.co/BAAI/bge-base-en-v1.5
- Historical few-shot protocols: https://github.com/liangjinggui/Few-Shot-Intent-Detection-Dataset
