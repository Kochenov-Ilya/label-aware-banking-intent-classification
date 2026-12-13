import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = 'PolyAI/banking77'
SEEDS = (42, 123, 777)
SHOTS = (5, 10)
VAL_SEED = 2026
VAL_PER_CLASS = 5
PROTOCOL = 'hf_nested_5_10_dev5_v1'


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def load_banking(root):
    from datasets import load_dataset, load_from_disk

    path = Path(root) / 'data' / 'banking77_hf'
    if path.exists():
        ds = load_from_disk(str(path))
    else:
        ds = load_dataset(DATASET)
        path.parent.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(str(path))
    names = list(ds['train'].features['label'].names)
    if names != list(ds['test'].features['label'].names):
        raise ValueError('Train/test class mapping mismatch')
    frames = []
    for split, expected in [('train', 10003), ('test', 3080)]:
        df = ds[split].to_pandas()[['text', 'label']].copy()
        if len(df) != expected or df.isna().any().any():
            raise ValueError(f'Unexpected BANKING77 {split} data')
        df['label'] = df['label'].astype(int)
        df.insert(0, 'row_id', [f'{split}:{i}' for i in range(len(df))])
        frames.append(df)
    if len(names) != 77 or any(set(f.label) != set(range(77)) for f in frames):
        raise ValueError('Expected 77 classes in both partitions')
    return frames[0], frames[1], names


def fingerprint(df):
    h = hashlib.sha256()
    for row in df[['row_id', 'text', 'label']].itertuples(index=False, name=None):
        h.update(json.dumps(row, ensure_ascii=False).encode('utf-8') + b'\n')
    return h.hexdigest()


def build_splits(train, seeds=SEEDS, shots=SHOTS, val_per_class=VAL_PER_CLASS,
                 val_seed=VAL_SEED):
    # Hold out the same validation examples for every seed and K.
    # Nested sampling: 5-shot is a subset of 10-shot for a given seed.
    # Identical normalized texts are kept in the same partition even if repeated.
    train = train.reset_index(drop=True)
    normalized = train.text.str.strip().str.casefold()
    rng = np.random.default_rng(val_seed)
    val = []
    for _, group in train.groupby('label', sort=True):
        ids = group.index.to_numpy()
        unique_ids = ids[~normalized.iloc[ids].duplicated().to_numpy()]
        if len(unique_ids) < val_per_class + max(shots):
            raise ValueError('Not enough distinct texts in a class')
        val.extend(rng.permutation(unique_ids)[:val_per_class].tolist())
    val_texts = set(normalized.iloc[val])
    pool = train.loc[~normalized.isin(val_texts)]
    result = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        by_k = {str(k): [] for k in shots}
        for _, group in pool.groupby('label', sort=True):
            ids = group.index.to_numpy()
            ids = ids[~normalized.iloc[ids].duplicated().to_numpy()]
            if len(ids) < max(shots):
                raise ValueError('Not enough distinct training texts')
            sampled = rng.permutation(ids)[:max(shots)]
            for k in shots:
                by_k[str(k)].extend(sampled[:k].tolist())
        result[str(seed)] = by_k
    return {'validation': sorted(val), 'train': result}


def prepare_protocol(root, train, names):
    root = Path(root)
    path = root / 'splits' / f'{PROTOCOL}.json'
    manifest = {
        'protocol': PROTOCOL, 'dataset': DATASET, 'train_sha256': fingerprint(train),
        'seeds': list(SEEDS), 'shots': list(SHOTS), 'val_seed': VAL_SEED,
        'validation_per_class': VAL_PER_CLASS, 'label_names': names,
        **build_splits(train),
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        if existing != manifest:
            raise ValueError(f'Split manifest changed: {path}. Use a new project directory.')
    else:
        write_json(path, manifest)
    # Save useful training-set statistics for the report. No test-based selection.
    stats = pd.DataFrame({'label': range(len(names)), 'intent': names})
    stats['official_train_count'] = train.label.value_counts().reindex(stats.label).to_numpy()
    stats['validation_count'] = VAL_PER_CLASS
    stats.to_csv(path.parent / 'class_counts.csv', index=False)
    write_json(path.parent / 'eda.json', {
        'official_train_rows': len(train), 'classes': len(names),
        'min_train_class_count': int(stats.official_train_count.min()),
        'max_train_class_count': int(stats.official_train_count.max()),
        'mean_words': float(train.text.str.split().str.len().mean()),
        'median_words': float(train.text.str.split().str.len().median()),
        'duplicate_normalized_train_rows': int(train.text.str.strip().str.casefold().duplicated().sum()),
        'validation_rows': len(manifest['validation']),
    })
    return manifest


def selected_indices(manifest):
    return sorted(set(manifest['validation']) | {
        i for by_k in manifest['train'].values() for ids in by_k.values() for i in ids
    })
