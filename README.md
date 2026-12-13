# Label-Aware Contrastive Learning for Few-Shot Banking Intent Classification

NLP Course, Autumn 2026 · Ilya Kochenov

This project investigates whether natural-language intent descriptions improve few-shot classification on BANKING77. We compare 25 configurations using 5 and 10 training utterances per class, three support seeds (42, 123, 777), and a fixed development set of five additional labeled utterances per class. The main method combines label-aware contrastive training with validation-selected probability fusion.

## Results

Official BANKING77 test, mean accuracy ± sample standard deviation over three seeds:

| Method | 5-shot | 10-shot |
|---|---:|---:|
| E01 TF-IDF + logistic regression | 65.13 ± 1.20 | 75.03 ± 0.77 |
| E02 Frozen BGE + logistic regression | 84.74 ± 0.73 | 87.82 ± 0.52 |
| E04 SetFit | 80.11 ± 0.51 | 83.23 ± 0.62 |
| E07 CE + label alignment | 85.31 ± 0.37 | 88.04 ± 0.10 |
| E10 Tuned label alignment | 85.93 ± 0.26 | 88.04 ± 0.10 |
| **E15 Score fusion (proposed)** | **86.02 ± 0.20** | **88.52 ± 0.41** |
| E22 Qwen3 fusion | 83.73 ± 0.25 | 87.29 ± 0.16 |
| E25 End-to-end combined | 81.83 ± 0.38 | 87.79 ± 0.23 |

E15 improves E02 by +1.28 pp (95% paired query bootstrap CI [0.74, 1.82]) and +0.69 pp ([0.30, 1.07]). The intervals condition on the three fixed support seeds. The controlled E07/E05 ablation gives +0.97 and +0.39 pp. **No SOTA claim:** custom support splits, extra validation labels and external semantic supervision limit comparability with published results.

![Few-shot results](results/final/figures/few_shot_accuracy.png)

Full results: [summary](results/final/summary.csv), [paired bootstrap](results/final/paired_bootstrap.csv), [all predictions](results/final/predictions.csv), [report](report/main.pdf).

## Repository structure

```text
src/                  Training, loss functions, encoders, final evaluation
notebooks/            Original five Colab launchers
configs/              Readable protocol and environment copies
data/                 Label descriptions and frozen evaluation manifests
results/final/        Official test predictions, metrics, tables, figures
results/splits/       Original split manifest and EDA
results/validation_archives/  Original validation/HPO exports
report/               LaTeX source and compiled report
tests/                Original smoke tests
scripts/              Colab packaging and archived-results audit
docs/                 Detailed stage-by-stage instructions
```

## Reproduction

### Verify archived results (CPU, no checkpoint downloads)

```bash
python -m pip install pandas numpy scikit-learn
python scripts/verify_results.py
```

### Run the original experiments in Colab

From the cloned repository, generate source ZIPs:

```bash
python scripts/make_colab_archive.py
```

Upload the five ZIPs from `dist/` to `MyDrive/NLP_BANKING77/`, then open the notebooks from `notebooks/` in order: baselines (E01–E03), contrastive (E05–E09), optimization (E10–E15), advanced (E04, E16–E25), final (official test). T4 is sufficient for frozen heads; L4/A100 recommended for full encoder training and BF16 Qwen inference. The dataset is loaded with Hugging Face `datasets`; no private data are required. Preserve the same Drive directory and checkpoints between stages. Detailed commands and hyperparameters: [baseline](docs/README_baselines.md), [contrastive](docs/README_contrastive.md), [optimization](docs/README_optimization.md), [advanced](docs/README_advanced.md), [final evaluation](docs/README_final.md).

The original locked final evaluator requires the exact recorded validation configurations and checkpoint paths. This repository does **not** contain the trained weights, cached embeddings, or the user's Drive. A fresh training run on another environment may create different checkpoint paths/configuration hashes or predictions; the original strict final evaluator may refuse them. The archived results can be independently checked without weights; exact model-level replay requires the original Drive artifacts. Do not select new hyperparameters on the official test. Environment details are recorded in `configs/environment.json` and the lock.

### Dataset and supervision

[BANKING77](https://huggingface.co/datasets/PolyAI/banking77), Casanueva et al. (2020), CC BY 4.0. Official train: 10,003; official test: 3,080; 77 intents. Support: 385/770; development: 385 additional labels. All classes are known; no out-of-scope task. Static label descriptions were drafted with AI assistance from class names. The report discloses the protocol, limitations and AI assistance. Pretraining exposure cannot be ruled out. No confidential banking data are used.

## Report

`report/main.tex` follows the course template. Compile with pdfLaTeX + BibTeX (`apalike`), or upload the report folder as a ZIP in Overleaf. References are in `report/lit.bib`. The repository address in the abstract is the proposed URL: https://github.com/Kochenov-Ilya/label-aware-banking-intent-classification. Update it if you publish under a different name.

## Attribution

Dataset: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders* (2020), https://aclanthology.org/2020.nlp4convai-1.5/. Dataset license: https://creativecommons.org/licenses/by/4.0/. Model and library licenses remain those of their respective providers. No code license has been assigned by the author in this package; choose one explicitly before granting reuse rights.
