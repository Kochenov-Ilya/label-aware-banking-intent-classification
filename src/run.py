import argparse
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .baselines import tfidf_logreg, embedding_logreg, nearest_centroid
from .data import load_banking, prepare_protocol, selected_indices, write_json, fingerprint, PROTOCOL
from .embeddings import encode_cached

METHODS = {'E01': 'TF-IDF + Logistic Regression',
           'E02': 'Frozen Encoder + Logistic Regression',
           'E03': 'Frozen Encoder + Nearest Centroid'}


def summarize(metrics):
    return (metrics.groupby(['experiment', 'method', 'encoder', 'split', 'shots'], as_index=False)
            .agg(n_runs=('seed', 'size'), accuracy_mean=('accuracy', 'mean'),
                 accuracy_std=('accuracy', 'std'), macro_f1_mean=('macro_f1', 'mean'),
                 macro_f1_std=('macro_f1', 'std')))


def run(root, stage, encoder, experiments, batch_size=64, max_length=128, revision=None):
    root = Path(root)
    train, test, names = load_banking(root)
    manifest = prepare_protocol(root, train, names)
    if stage == 'val':
        evaluation = train.iloc[manifest['validation']].reset_index(drop=True)
    else:
        evaluation = test.reset_index(drop=True)
    chosen = selected_indices(manifest)
    selected = train.iloc[chosen].reset_index(drop=True)
    position = {original: i for i, original in enumerate(chosen)}
    vectors = eval_vectors = None
    if any(e in experiments for e in ('E02', 'E03')):
        vectors = encode_cached(selected, root, encoder, 'train_selected', batch_size, max_length, revision)
        if stage == 'val':
            eval_vectors = vectors[[position[i] for i in manifest['validation']]]
        else:
            eval_vectors = encode_cached(evaluation, root, encoder, 'test', batch_size, max_length, revision)
    encoder_tag = encoder.replace('/', '--') + (f'--{revision}' if revision else '') + f'--len{max_length}'
    out = root / 'results' / PROTOCOL / encoder_tag / stage
    out.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ('datasets', 'sentence-transformers', 'transformers', 'torch', 'numpy', 'pandas', 'scikit-learn'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    write_json(out / 'run_config.json', {
        'protocol': PROTOCOL, 'stage': stage, 'encoder': encoder, 'revision': revision,
        'max_length': max_length, 'batch_size': batch_size, 'experiments': experiments,
        'seeds': manifest['seeds'], 'shots': manifest['shots'], 'validation_per_class': manifest['validation_per_class'],
        'logreg_C': 10.0, 'dataset_train_sha256': manifest['train_sha256'],
        'evaluation_sha256': fingerprint(evaluation), 'versions': versions,
    })
    y_eval = evaluation.label.to_numpy()
    rows = []
    prediction_parts = []
    # Rerunning a subset replaces only those experiments in the same output folder.
    metrics_path, preds_path = out / 'metrics.csv', out / 'predictions.csv'
    if metrics_path.exists() and preds_path.exists():
        old = pd.read_csv(metrics_path, keep_default_na=False)
        old_preds = pd.read_csv(preds_path, keep_default_na=False)
        rows = old.loc[~old.experiment.isin(experiments)].to_dict('records')
        prediction_parts = [old_preds.loc[~old_preds.experiment.isin(experiments)]]
    for seed in manifest['seeds']:
        for k in manifest['shots']:
            ids = manifest['train'][str(seed)][str(k)]
            subset = train.iloc[ids]
            y = subset.label.to_numpy()
            for experiment in experiments:
                start = time.perf_counter()
                if experiment == 'E01':
                    pred = tfidf_logreg(subset.text.tolist(), y, evaluation.text.tolist(), seed)
                else:
                    x = vectors[[position[i] for i in ids]]
                    if experiment == 'E02':
                        pred = embedding_logreg(x, y, eval_vectors, seed)
                    else:
                        pred = nearest_centroid(x, y, eval_vectors)
                row = {'experiment': experiment, 'method': METHODS[experiment],
                       'encoder': 'tfidf' if experiment == 'E01' else encoder,
                       'split': stage, 'shots': k, 'seed': seed,
                       'n_train': len(y), 'n_eval': len(y_eval),
                       'accuracy': accuracy_score(y_eval, pred),
                       'macro_f1': f1_score(y_eval, pred, labels=np.arange(len(names)), average='macro', zero_division=0),
                       'fit_predict_seconds': time.perf_counter() - start}
                rows.append(row)
                prediction_parts.append(pd.DataFrame({
                    'experiment': experiment, 'encoder': row['encoder'], 'split': stage,
                    'shots': k, 'seed': seed, 'row_id': evaluation.row_id,
                    'true_label': y_eval, 'pred_label': pred,
                    'true_intent': [names[i] for i in y_eval],
                    'pred_intent': [names[i] for i in pred],
                }))
                print(f'{experiment} | {k}-shot | seed={seed} | {stage} accuracy={row["accuracy"]:.4f} macro-F1={row["macro_f1"]:.4f}', flush=True)
    metrics = pd.DataFrame(rows).sort_values(['experiment', 'shots', 'seed'])
    metrics.to_csv(metrics_path, index=False)
    pd.concat(prediction_parts, ignore_index=True).to_csv(preds_path, index=False)
    summary = summarize(metrics)
    summary.to_csv(out / 'summary.csv', index=False)
    print('\n' + summary.to_string(index=False), flush=True)
    print(f'\nSaved: {out}', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--stage', choices=['val', 'test'], default='val')
    p.add_argument('--encoder', default='BAAI/bge-base-en-v1.5')
    p.add_argument('--experiments', nargs='+', choices=list(METHODS), default=list(METHODS))
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--revision', default=None)
    args = p.parse_args()
    run(args.root, args.stage, args.encoder, list(dict.fromkeys(args.experiments)), args.batch_size, args.max_length, args.revision)


if __name__ == '__main__':
    main()
