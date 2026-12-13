"""Offline synthetic integration test. No network or GPU required."""
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from src.losses import supervised_contrastive_loss, label_alignment_loss
from src.prototypes import prototype_scores
from src.train import TrainConfig
from src.run_contrastive import run


def main():
    z = torch.randn(4, 8, requires_grad=True)
    loss = supervised_contrastive_loss(z, torch.tensor([0,0,1,1])) + label_alignment_loss(z, torch.randn(2,8), torch.tensor([0,0,1,1]))
    loss.backward()
    assert torch.isfinite(z.grad).all()
    assert supervised_contrastive_loss(z, torch.arange(4)).item() == 0
    assert torch.equal(prototype_scores(torch.eye(3), torch.arange(3), torch.eye(3), torch.eye(3)).argmax(1), torch.arange(3))
    names = ['card', 'cash', 'transfer', 'account']
    def frame(split,n):
        return pd.DataFrame([{'row_id': f'{split}:{c*n+i}', 'text': f'{name} {split} request {i}', 'label': c} for c,name in enumerate(names) for i in range(n)])
    train,test = frame('train',25),frame('test',5)
    def fake_encoder(df, *args, **kwargs):
        return np.eye(len(names), dtype=np.float32)[df.label.to_numpy()] if 'label' in df else np.eye(len(names), dtype=np.float32)
    with tempfile.TemporaryDirectory() as root:
        desc = Path(root)/'descriptions.json'; desc.write_text(json.dumps({n:n for n in names}))
        cfg = TrainConfig(epochs=3, hidden=8)
        with patch('src.run_contrastive.load_banking', return_value=(train,test,names)), patch('src.run_contrastive.encode_cached', side_effect=fake_encoder):
            args = dict(root=root,cfg=cfg,device='cpu',descriptions_path=desc)
            val=run(**args)
            metrics=pd.read_csv(val/'metrics.csv')
            assert len(metrics)==30 and len(pd.read_csv(val/'summary.csv'))==10
            assert np.isfinite(metrics.accuracy).all()
            assert len(list((val.parent/'checkpoints').glob('*.pt')))==24
            assert len(pd.read_csv(val/'prototype_diagnostics.csv'))==12
            again=run(**args,experiments=['E09'])
            assert len(pd.read_csv(again/'metrics.csv'))==30
            assert len(list((val.parent/'checkpoints').glob('*.pt')))==24
            tst=run(**args,stage='test')
            assert len(pd.read_csv(tst/'metrics.csv'))==30
            assert len(pd.read_csv(tst/'predictions.csv'))==600
    print('Contrastive smoke test passed.')

if __name__=='__main__':
    main()
