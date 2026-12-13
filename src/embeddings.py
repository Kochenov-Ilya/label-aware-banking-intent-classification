import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .data import write_json


def text_for_encoder(texts, encoder):
    # E5 model card recommends the query prefix for symmetric/classification tasks.
    if encoder.lower().startswith('intfloat/e5') or encoder.lower().startswith('intfloat/multilingual-e5'):
        return ['query: ' + text for text in texts]
    return list(texts)


def encode_cached(df, root, encoder, partition, batch_size=64, max_length=128, revision=None):
    # The cache key includes text, row order and model settings, so a change cannot
    # silently reuse embeddings from another split or encoder.
    settings = {'encoder': encoder, 'revision': revision or 'default',
                'max_length': max_length, 'normalized': True, 'format': 1,
                'prefix': 'query: ' if encoder.lower().startswith(('intfloat/e5', 'intfloat/multilingual-e5')) else ''}
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for row in df[['row_id', 'text']].itertuples(index=False, name=None):
        h.update(json.dumps(row, ensure_ascii=False).encode() + b'\n')
    key = h.hexdigest()[:20]
    folder = Path(root) / 'cache' / 'embeddings' / encoder.replace('/', '--')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{partition}_{key}.npz'
    ids = df.row_id.to_numpy(dtype=str)
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if not np.array_equal(stored['row_ids'], ids):
                raise ValueError('Embedding cache IDs mismatch')
            vectors = stored['vectors']
        print(f'Cache hit: {path}', flush=True)
    else:
        import torch
        from sentence_transformers import SentenceTransformer

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        kwargs = {'device': device}
        if revision:
            kwargs['revision'] = revision
        model = SentenceTransformer(encoder, **kwargs)
        model.max_seq_length = max_length
        print(f'Encoding {len(df)} texts with {encoder} on {device}', flush=True)
        vectors = model.encode(text_for_encoder(df.text.tolist(), encoder),
                               batch_size=batch_size, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=True).astype('float32')
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f, row_ids=ids, vectors=vectors)
        os.replace(tmp, path)
        commit = getattr(model[0].auto_model.config, '_commit_hash', None) if hasattr(model[0], 'auto_model') else None
        write_json(path.with_suffix('.json'), {**settings, 'resolved_commit': commit,
                                             'shape': list(vectors.shape), 'key': key})
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()
    if vectors.ndim != 2 or vectors.shape[0] != len(df) or not np.isfinite(vectors).all():
        raise ValueError('Invalid cached embeddings')
    return vectors
