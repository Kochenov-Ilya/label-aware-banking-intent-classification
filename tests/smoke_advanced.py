"""Offline tests: synthetic heads, fusion, cached restart, pooling and end-to-end gradient flow."""
import tempfile,json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.qwen_advanced import last_token,run
from src.e2e_advanced import balanced_batches,EndToEnd,objective,save_half
from src.data import write_json


def main():
    torch.set_num_threads(2)
    hidden=torch.arange(2*4*3).reshape(2,4,3)
    mask=torch.tensor([[0,0,1,1],[1,1,0,0]])
    assert torch.equal(last_token(hidden,mask),torch.stack([hidden[0,3],hidden[1,1]]))
    for k in (5,10):
        y=np.repeat(np.arange(77),k); groups=balanced_batches(y,8,42)
        assert sorted(np.concatenate(groups))==list(range(len(y)))
        for g in groups:
            counts=np.bincount(y[g]); assert counts[counts>0].min()>=2
        assert all(np.array_equal(a,b) for a,b in zip(groups,balanced_batches(y,8,42)))
    class TinyBody(nn.Module):
        def __init__(self):
            super().__init__(); self.config=SimpleNamespace(hidden_size=12); self.embedding=nn.Embedding(30,12)
        def forward(self,input_ids): return SimpleNamespace(last_hidden_state=self.embedding(input_ids))
    for e in ('E23','E24','E25'):
        model=EndToEnd(TinyBody(),4,hidden=8)
        x={'input_ids':torch.randint(0,30,(8,3))}; d={'input_ids':torch.randint(0,30,(4,3))}; y=torch.arange(4).repeat_interleave(2)
        logits,z=model(x); labels=model.encode(d) if e!='E23' else None
        loss,*_=objective(logits,z,y,labels,e); loss.backward()
        assert torch.isfinite(loss) and model.body.embedding.weight.grad.abs().sum()>0
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'state.pt'; save_half(model,p); other=EndToEnd(TinyBody(),4,hidden=8); other.load_state_dict(torch.load(p,weights_only=True)); model.eval(); other.eval()
            assert torch.equal(model(x)[0],other(x)[0])
    n=4; k=5; seed=42; rng=np.random.default_rng(42)
    y=np.repeat(np.arange(n),k+2); names=[f'c{i}' for i in range(n)]
    train=pd.DataFrame({'row_id':[f'train:{i}' for i in range(len(y))],'text':[f'text{i}' for i in range(len(y))],'label':y})
    val=[c*(k+2)+j for c in range(n) for j in (k,k+1)]
    support=[c*(k+2)+j for c in range(n) for j in range(k)]
    m={'validation':val,'train':{str(seed):{str(k):support}},'shots':[k],'seeds':[seed]}
    ev=train.iloc[val].reset_index(drop=True); desc=[f'class {i}' for i in range(n)]
    centres=rng.normal(size=(n,16)); v=np.concatenate([centres[y]+rng.normal(scale=.25,size=(len(y),16)),centres],axis=0); v=(v/np.linalg.norm(v,axis=1,keepdims=True)).astype('float32')
    with tempfile.TemporaryDirectory() as td:
        with patch('src.qwen_advanced.prepare',return_value=(train,m,names,desc,ev)),patch('src.qwen_advanced.encode_qwen',return_value=(v,{'synthetic':True})):
            out=run(td,torch.device('cpu'),8,[k],[seed]); assert len(pd.read_csv(out/'metrics.csv'))==7
            assert json.loads((out/'COMPLETE.json').read_text())['runs']==7
            out2=run(td,torch.device('cpu'),8,[k],[seed]); assert out2==out
            assert len(pd.read_csv(out/'predictions.csv'))==7*len(ev)
    print('Advanced synthetic checks passed.')

if __name__=='__main__': main()
