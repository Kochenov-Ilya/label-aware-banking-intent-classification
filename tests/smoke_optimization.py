import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.optimization import hard_label_mask, candidates, fusion_weights
from src.run_optimization import execute


def main():
    torch.set_num_threads(2); torch.manual_seed(7)
    n,d=4,12; labels=torch.nn.functional.normalize(torch.randn(n,2,d),dim=-1)
    assert not hard_label_mask(labels).diag().any()
    assert all(abs(sum(w)-1)<1e-8 for w in fusion_weights())
    assert len(candidates('E11',12))==12
    names=[str(i) for i in range(n)]; seeds=[42,123,777]; shots=[2,3]
    support={}
    for k in shots:
        for s in seeds:
            y=torch.arange(n).repeat_interleave(k); support[k,s]=(labels[y,0]+.1*torch.randn(n*k,d),y)
    y=torch.arange(n).repeat_interleave(3); ev=labels[y,0]+.1*torch.randn(len(y),d)
    df=pd.DataFrame({'row_id':[f'val:{i}' for i in range(len(y))]})
    with tempfile.TemporaryDirectory() as tmp:
        kwargs=(Path(tmp),dict(seeds=seeds,shots=shots),names,support,ev,y.numpy(),df,labels[:,:1],labels,dict(encoder='synthetic'))
        execute(*kwargs,trials=1,top=1)
        m=pd.read_csv(Path(tmp)/'metrics.csv'); assert len(m)==36 and m.accuracy.between(0,1).all()
        execute(*kwargs,trials=1,top=1)
        pd.testing.assert_frame_equal(m,pd.read_csv(Path(tmp)/'metrics.csv'))
        assert len(list((Path(tmp)/'checkpoints').glob('*.pt')))==30
    print('Optimization smoke test passed (including resume).')

if __name__=='__main__': main()
