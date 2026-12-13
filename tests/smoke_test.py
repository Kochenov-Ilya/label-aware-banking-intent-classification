"""Offline synthetic integration test; does not download the dataset or encoder."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data import build_splits, selected_indices
from src.run import run


def main():
    names = ['card', 'cash', 'transfer', 'account']
    def frame(split, n):
        return pd.DataFrame([{'row_id': f'{split}:{c*n+i}', 'text': f'{name} {split} request number {i}', 'label': c}
                             for c, name in enumerate(names) for i in range(n)])
    train, test = frame('train', 25), frame('test', 5)
    manifest = build_splits(train)
    val = set(manifest['validation'])
    for by_k in manifest['train'].values():
        assert len(by_k['5']) == 20 and len(by_k['10']) == 40
        assert set(by_k['5']) <= set(by_k['10'])
        assert not val.intersection(by_k['10'])
    assert len(selected_indices(manifest)) <= len(train)
    def fake_encoder(df, *args, **kwargs):
        return np.eye(len(names), dtype=np.float32)[df.label.to_numpy()]
    with tempfile.TemporaryDirectory() as root:
        with patch('src.run.load_banking', return_value=(train, test, names)), patch('src.run.encode_cached', side_effect=fake_encoder):
            summary = run(root, 'val', 'synthetic', ['E01', 'E02', 'E03'])
            assert len(summary) == 6 and (summary.n_runs == 3).all()
            assert (summary.accuracy_mean == 1).all()
            summary = run(root, 'test', 'synthetic', ['E01', 'E02', 'E03'])
            assert len(summary) == 6 and (summary.accuracy_mean == 1).all()
            assert len(list(Path(root).rglob('predictions.csv'))) == 2
            summary = run(root, 'val', 'synthetic', ['E03'])
            assert len(summary) == 6
    print('Offline smoke test passed.')


if __name__ == '__main__':
    main()
