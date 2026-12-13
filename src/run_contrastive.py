import argparse
import hashlib
import importlib.metadata
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from .data import load_banking, prepare_protocol, selected_indices, write_json, fingerprint, PROTOCOL
from .embeddings import encode_cached
from .run import summarize
from .train import TrainConfig, fit_head, make_model, tensor
from .prototypes import prototype_scores

ENCODER = 'BAAI/bge-base-en-v1.5'
REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'
METHODS = {'E05': 'Projection Head + CE', 'E06': 'Projection Head + CE + SupCon',
           'E07': 'Projection Head + CE + Label Loss', 'E08': 'CE + SupCon + Label Loss',
           'E09': 'E08 + Semantic Prototypes'}
VERSION = 'contrastive_v1'


def atomic_csv(df, path):
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def run(root, stage='val', encoder=ENCODER, revision=REVISION, max_length=128,
        batch_size=64, experiments=None, cfg=None, device='auto', threads=2,
        descriptions_path=None):
    root = Path(root)
    cfg = cfg or TrainConfig()
    experiments = list(dict.fromkeys(experiments or METHODS))
    if not set(experiments) <= METHODS.keys():
        raise ValueError('Unknown experiment')
    if not (0 <= cfg.alpha <= 1 and cfg.epochs > 0 and cfg.temperature > 0 and cfg.lr > 0):
        raise ValueError('Invalid training configuration')
    torch.set_num_threads(threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    print(f'Training head on {device}', flush=True)
    train, test, names = load_banking(root)
    manifest = prepare_protocol(root, train, names)
    chosen = selected_indices(manifest)
    selected = train.iloc[chosen].reset_index(drop=True)
    pos = {i: j for j, i in enumerate(chosen)}
    descriptions_path = Path(descriptions_path or Path(__file__).resolve().parents[1] / 'data' / 'label_descriptions.json')
    descriptions = json.loads(descriptions_path.read_text(encoding='utf-8'))
    if set(descriptions) != set(names) or not all(isinstance(s, str) and s.strip() for s in descriptions.values()):
        raise ValueError('Label descriptions must cover exactly the dataset labels')
    label_frame = pd.DataFrame({'row_id': ['label:' + n for n in names], 'text': [descriptions[n] for n in names]})
    tag = encoder.replace('/', '--') + (f'--{revision}' if revision else '') + f'--len{max_length}'
    settings = {'version': VERSION, 'protocol': PROTOCOL, 'encoder': encoder, 'revision': revision,
                'max_length': max_length, 'train_sha256': manifest['train_sha256'],
                'manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                'label_sha256': hashlib.sha256(json.dumps(descriptions, sort_keys=True).encode()).hexdigest(),
                'train_config': asdict(cfg), 'training_mode': 'full_batch_fixed_epochs',
                'seeds': manifest['seeds'], 'shots': manifest['shots']}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    base = root / 'results' / PROTOCOL / tag / VERSION / signature
    out = base / stage
    ckpt_dir = base / 'checkpoints'
    if stage == 'test' and not (base / 'val' / 'summary.csv').exists():
        raise RuntimeError('Run validation for this exact configuration before test.')
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(base / 'label_descriptions.json', descriptions)
    vectors = encode_cached(selected, root, encoder, 'train_selected', batch_size, max_length, revision)
    label_vectors = encode_cached(label_frame, root, encoder, 'label_descriptions', batch_size, max_length, revision)
    if stage == 'val':
        evaluation = train.iloc[manifest['validation']].reset_index(drop=True)
        eval_vectors = vectors[[pos[i] for i in manifest['validation']]]
    elif stage == 'test':
        evaluation = test.reset_index(drop=True)
        eval_vectors = encode_cached(evaluation, root, encoder, 'test', batch_size, max_length, revision)
    else:
        raise ValueError('Invalid stage')
    if vectors.shape[1] != label_vectors.shape[1]:
        raise ValueError('Embedding dimension mismatch')
    y_eval = evaluation.label.to_numpy()
    ev = tensor(eval_vectors, device)
    ld = tensor(label_vectors, device)
    versions = {}
    for pkg in ('datasets', 'sentence-transformers', 'transformers', 'torch', 'numpy', 'pandas', 'scikit-learn'):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    write_json(out / 'run_config.json', {**settings, 'signature': signature, 'stage': stage, 'experiments': experiments,
               'device': str(device), 'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
               'versions': versions, 'evaluation_sha256': fingerprint(evaluation)})
    # Separate output directory; baseline files are never overwritten.
    metrics_path, preds_path = out / 'metrics.csv', out / 'predictions.csv'
    diag_path = out / 'prototype_diagnostics.csv'
    rows, parts, diagnostics = [], [], []
    if metrics_path.exists() and preds_path.exists():
        old = pd.read_csv(metrics_path)
        old_preds = pd.read_csv(preds_path)
        rows = old.loc[~old.experiment.isin(experiments)].to_dict('records')
        parts = [old_preds.loc[~old_preds.experiment.isin(experiments)]]
    if diag_path.exists() and 'E09' not in experiments:
        diagnostics = pd.read_csv(diag_path).to_dict('records')
    for seed in manifest['seeds']:
        for k in manifest['shots']:
            ids = manifest['train'][str(seed)][str(k)]
            x = vectors[[pos[i] for i in ids]]
            y = train.iloc[ids].label.to_numpy()
            tx, ty = tensor(x, device), tensor(y, device, True)
            models = {}
            for exp in experiments:
                start = time.perf_counter()
                head_exp = 'E08' if exp == 'E09' else exp
                if head_exp not in models:
                    file = ckpt_dir / f'{head_exp}_{k}shot_seed{seed}.pt'
                    if file.exists():
                        saved = torch.load(file, map_location='cpu', weights_only=True)
                        model = make_model(x.shape[1], len(names), cfg, device)
                        model.load_state_dict(saved['state_dict'])
                        model.eval()
                        fit_seconds = float(saved['fit_seconds'])
                        print(f'Checkpoint hit: {file.name}', flush=True)
                    else:
                        if stage == 'test':
                            raise RuntimeError(f'Missing validation-trained checkpoint {file.name}')
                        t0 = time.perf_counter()
                        model, history = fit_head(x, y, label_vectors, head_exp, seed, cfg, device)
                        if device.type == 'cuda':
                            torch.cuda.synchronize(device)
                        fit_seconds = time.perf_counter() - t0
                        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                        # Commit history before checkpoint so a resumed run retains the loss curves.
                        atomic_csv(pd.DataFrame(history), ckpt_dir / f'{file.stem}_history.csv')
                        tmp = file.with_suffix('.tmp')
                        torch.save({'state_dict': state, 'fit_seconds': fit_seconds}, tmp)
                        tmp.replace(file)
                    models[head_exp] = (model, fit_seconds)
                model, fit_seconds = models[head_exp]
                inference_start = time.perf_counter()
                with torch.inference_mode():
                    eval_z = model.encode(ev)
                    if exp == 'E09':
                        train_z, label_z = model.encode(tx), model.encode(ld)
                        scores = prototype_scores(train_z, ty, label_z, eval_z, cfg.alpha)
                        # Diagnostic control: same E08 representation, no text prototype.
                        # Not a tuning sweep; alpha is fixed for the primary E09 metric.
                        for a, variant in [(1.0, 'projected_centroid_only'), (cfg.alpha, 'mixed_prototype')]:
                            d_pred = prototype_scores(train_z, ty, label_z, eval_z, a).argmax(1).cpu().numpy()
                            diagnostics.append({'shots': k, 'seed': seed, 'variant': variant, 'alpha': a,
                                'accuracy': accuracy_score(y_eval, d_pred),
                                'macro_f1': f1_score(y_eval, d_pred, labels=np.arange(len(names)), average='macro', zero_division=0)})
                    else:
                        scores = model.classify(eval_z)
                    pred = scores.argmax(1).cpu().numpy()
                infer_seconds = time.perf_counter() - inference_start
                row = {'experiment': exp, 'method': METHODS[exp], 'encoder': encoder, 'split': stage,
                       'shots': k, 'seed': seed, 'n_train': len(y), 'n_eval': len(y_eval),
                       'accuracy': accuracy_score(y_eval, pred),
                       'macro_f1': f1_score(y_eval, pred, labels=np.arange(len(names)), average='macro', zero_division=0),
                       'fit_predict_seconds': (0 if exp == 'E09' else fit_seconds) + infer_seconds,
                       'head_fit_seconds': fit_seconds, 'inference_seconds': infer_seconds}
                rows.append(row)
                parts.append(pd.DataFrame({'experiment': exp, 'encoder': encoder, 'split': stage,
                      'shots': k, 'seed': seed, 'row_id': evaluation.row_id, 'true_label': y_eval,
                      'pred_label': pred, 'true_intent': [names[i] for i in y_eval], 'pred_intent': [names[i] for i in pred]}))
                print(f'{exp} | {k}-shot | seed={seed} | {stage} accuracy={row["accuracy"]:.4f} macro-F1={row["macro_f1"]:.4f}', flush=True)
    metrics = pd.DataFrame(rows).sort_values(['experiment', 'shots', 'seed'])
    atomic_csv(metrics, metrics_path)
    atomic_csv(pd.concat(parts, ignore_index=True), preds_path)
    summary = summarize(metrics)
    atomic_csv(summary, out / 'summary.csv')
    if diagnostics:
        atomic_csv(pd.DataFrame(diagnostics), diag_path)
    print(summary.to_string(index=False), flush=True)
    print(f'Saved: {out}', flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--stage', choices=['val', 'test'], default='val')
    p.add_argument('--encoder', default=ENCODER)
    p.add_argument('--revision', default=REVISION)
    p.add_argument('--experiments', nargs='+', choices=list(METHODS), default=list(METHODS))
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--temperature', type=float, default=0.07)
    p.add_argument('--lambda-supcon', type=float, default=0.5)
    p.add_argument('--lambda-label', type=float, default=0.5)
    p.add_argument('--alpha', type=float, default=0.7)
    p.add_argument('--path-output', help='Local file where exact results directory is recorded')
    a = p.parse_args()
    cfg = TrainConfig(epochs=a.epochs, lr=a.lr, hidden=a.hidden, dropout=a.dropout,
                      temperature=a.temperature, lambda_supcon=a.lambda_supcon, lambda_label=a.lambda_label, alpha=a.alpha)
    out = run(a.root, a.stage, a.encoder, a.revision, a.max_length, a.batch_size, a.experiments, cfg, a.device, a.threads)
    if a.path_output:
        Path(a.path_output).write_text(str(out), encoding='utf-8')


if __name__ == '__main__':
    main()
