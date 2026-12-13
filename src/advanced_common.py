"""Shared validation protocol and restartable per-run outputs."""
import hashlib
import json
import time
from pathlib import Path
import importlib.metadata
import os
import numpy as np
import pandas as pd
import torch
from .data import load_banking, prepare_protocol, selected_indices, write_json, PROTOCOL
from .run import summarize
from .run_contrastive import ENCODER as BGE, REVISION as BGE_REV, atomic_csv
from .run_optimization import stats, digest

QWEN='Qwen/Qwen3-Embedding-0.6B'
QWEN_REV='b07450f1875a5c6cba3efbc775ceea725141bca2'
DATA=Path(__file__).resolve().parents[1]/'data'
METHODS={'E04':'SetFit (BGE)', 'E16':'Qwen3 + Logistic Regression', 'E17':'Qwen3 + Nearest Centroid',
         'E18':'Qwen3 + CE', 'E19':'Qwen3 + Tuned Label Loss', 'E20':'Qwen3 + Tuned Combined Loss',
         'E21':'Qwen3 + Hard Negative Label Loss', 'E22':'Qwen3 + Score Fusion',
         'E23':'BGE End-to-End CE', 'E24':'BGE End-to-End CE + Label Loss',
         'E25':'BGE End-to-End CE + SupCon + Label Loss'}
BLOCKS={'qwen':tuple(f'E{i}' for i in range(16,23)), 'setfit':('E04',), 'e2e':('E23','E24','E25')}

def prepare(root):
    train, _, names=load_banking(root)
    m=prepare_protocol(root,train,names)
    desc=json.loads((DATA/'label_descriptions.json').read_text())
    if set(desc)!=set(names): raise ValueError('Label mismatch')
    return train,m,names,[desc[n] for n in names],train.iloc[m['validation']].reset_index(drop=True)

def config(root,block,manifest,descriptions,params):
    settings=dict(version='advanced_v1',protocol=PROTOCOL,block=block,manifest_sha256=digest(manifest),
                  descriptions_sha256=digest(descriptions),**params)
    settings['versions']={p:importlib.metadata.version(p) for p in ('torch','numpy','pandas','scikit-learn','transformers','sentence-transformers','datasets','setfit') if _installed(p)}
    out=Path(root)/'results'/PROTOCOL/'advanced_v1'/block/digest(settings)[:16]/'val'
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'run_config.json',settings)
    print('Results:',out,flush=True)
    return out,settings

def _installed(p):
    try: importlib.metadata.version(p); return True
    except importlib.metadata.PackageNotFoundError: return False

def save_npz(path,**arrays):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez(f,**arrays)
    os.replace(tmp,path)

class Results:
    def __init__(self,out,ev,names,encoder):
        self.out=Path(out); self.ev=ev; self.names=names; self.encoder=encoder
        self.runs=self.out/'runs'; self.runs.mkdir(exist_ok=True)
    def key(self,e,k,s): return f'{e}_{k}shot_seed{s}'
    def completed(self,e,k,s): return (self.runs/(self.key(e,k,s)+'.json')).exists()
    def record(self,e,k,s,pred,seconds=0.,checkpoint=None):
        pred=np.asarray(pred,dtype=int); y=self.ev.label.to_numpy(); n=len(self.names)
        if pred.shape!=y.shape or np.any((pred<0)|(pred>=n)): raise ValueError('Bad predictions')
        key=self.key(e,k,s)
        r=dict(experiment=e,method=METHODS[e],encoder=self.encoder,split='val',shots=k,seed=s,n_train=k*n,n_eval=len(y),**stats(y,pred,n),fit_seconds=float(seconds),checkpoint=checkpoint)
        df=pd.DataFrame(dict(experiment=e,encoder=self.encoder,split='val',shots=k,seed=s,row_id=self.ev.row_id,true_label=y,pred_label=pred,true_intent=[self.names[i] for i in y],pred_intent=[self.names[i] for i in pred]))
        atomic_csv(df,self.runs/(key+'.csv')); write_json(self.runs/(key+'.json'),r)
        print(f'{e} {k}-shot seed={s} val accuracy={r["accuracy"]:.4f}',flush=True)
        self.flush()
        return r
    def flush(self):
        paths=sorted(self.runs.glob('*.json'))
        if not paths: return
        rows=[json.loads(p.read_text()) for p in paths]
        metrics=pd.DataFrame(rows).sort_values(['experiment','shots','seed'])
        atomic_csv(metrics,self.out/'metrics.csv')
        atomic_csv(summarize(metrics),self.out/'summary.csv')
        atomic_csv(pd.concat([pd.read_csv(p.with_suffix('.csv')) for p in paths],ignore_index=True),self.out/'predictions.csv')
    def finish(self,experiments,shots,seeds):
        expected={(e,k,s) for e in experiments for k in shots for s in seeds}
        done={(e,k,s) for e,k,s in expected if self.completed(e,k,s)}
        self.flush()
        if expected!=done: raise RuntimeError(f'Missing runs: {expected-done}')
        write_json(self.out/'COMPLETE.json',dict(runs=len(done),experiments=list(experiments),shots=list(shots),seeds=list(seeds)))

def release():
    import gc
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
