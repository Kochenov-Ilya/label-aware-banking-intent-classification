"""Local tests without network, real test data or GPU."""
import tempfile,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src import final_evaluation as f
from src.final_analysis import paired_bootstrap

def main():
    assert len(f.EXPECTED)==150
    assert len({str(f.checkpoint('/x',e,k,s)) for e,k,s in f.EXPECTED if f.checkpoint('/x',e,k,s) is not None})==102
    assert f.checkpoint('/x','E15',5,42)==f.checkpoint('/x','E10',5,42)
    assert f.checkpoint('/x','E15',10,42)==f.checkpoint('/x','E14',10,42)
    assert f.checkpoint('/x','E22',10,42)==f.checkpoint('/x','E19',10,42)
    assert f.checkpoint('/x','E09',5,42)==f.checkpoint('/x','E08',5,42)
    rng=np.random.default_rng(42); x=rng.normal(size=(385,16)); y=np.repeat(np.arange(77),5); ev=rng.normal(size=(7,16))
    assert f.lr_scores(x,y,ev,42).shape==(7,77)
    assert f.cent_scores(x,y,ev).shape==(7,77)
    a=np.full((2,77),1/77); assert np.allclose(f.mix(a,a,a,{'head':.5,'logreg':0,'prototype':.5}),a)
    assert np.allclose(paired_bootstrap(np.full((3,50),.05),100),(.05,.05,.05))
    # Reuse actual saved validation predictions, but synthetic test scores/labels.
    v=f.VP_GROUPS['E02',5,42].reset_index(); val=v[['row_id','true_label']].rename(columns={'true_label':'label'}); test=pd.DataFrame({'row_id':['test:'+str(i) for i in range(77)],'label':np.arange(77)})
    with tempfile.TemporaryDirectory() as t:
        rec=f.Recorder(Path(t),val,test,f.M['label_names']); vs=np.eye(77)[v.pred_label]; ts=np.eye(77)
        rec.record('E02',5,42,vs,ts); assert rec.done('E02',5,42)
        j=json.loads(rec.paths('E02',5,42)[1].read_text()); assert j['validation_agreement']==1 and j['accuracy']==1 and j['top3_accuracy']==1
    print('Final smoke tests passed')
if __name__=='__main__':main()
