"""Run validation-only E10–E15. No test encoding, prediction or tuning."""
import argparse
import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from .data import load_banking, prepare_protocol, selected_indices, write_json, PROTOCOL
from .embeddings import encode_cached
from .run import summarize
from .run_contrastive import ENCODER, REVISION, atomic_csv
from .train import TrainConfig, make_model, tensor
from .optimization import METHODS, candidates, fit, scores, probabilities, fusion_weights

VERSION='optimization_v1'


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def stats(y,p,n):
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=np.arange(n),average='macro',zero_division=0)))


def execute(root, manifest, names, support, ev, y_eval, evaluation, single, multi, settings, trials=12, top=3):
    """All inputs are tensors/metadata from official train only. support[(k,seed)]=(x,y)."""
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    checkpoints=root/'checkpoints'; checkpoints.mkdir(exist_ok=True)
    search=root/'search'; search.mkdir(exist_ok=True)
    n=len(names); seeds=manifest['seeds']; shots=manifest['shots']
    write_json(root/'run_config.json',settings)
    trial_rows=[]; selections={}; final_rows=[]; pred_parts=[]; fuse_rows=[]
    def fit_eval(k,seed,exp,cfg,final=False):
        x,y=support[k,seed]; labels=multi if exp=='E13' else single
        key=f'{exp}_{k}shot_seed{seed}_{digest(asdict(cfg))[:16]}'
        path=checkpoints/f'{key}.pt'
        t0=time.perf_counter()
        if final and path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            model=make_model(x.shape[1],n,cfg,x.device)
            model.load_state_dict(saved['state_dict']); model.eval()
            elapsed=float(saved['fit_seconds'])
        else:
            model,hist=fit(x,y,labels,exp,seed,cfg)
            if x.is_cuda: torch.cuda.synchronize(x.device)
            elapsed=time.perf_counter()-t0
            if final:
                atomic_csv(pd.DataFrame(hist),checkpoints/f'{key}_history.csv')
                tmp=path.with_suffix('.tmp')
                torch.save({'state_dict':{a:b.detach().cpu() for a,b in model.state_dict().items()},'fit_seconds':elapsed},tmp)
                tmp.replace(path)
        logits,proto=scores(model,x,y,labels,ev)
        return logits,proto,elapsed,path.name
    def trial(k,seed,exp,cfg):
        cid=digest(asdict(cfg))[:16]
        f=search/f'{exp}_{k}shot_seed{seed}_{cid}.json'
        if f.exists(): r=json.loads(f.read_text())
        else:
            logits,_,seconds,_=fit_eval(k,seed,exp,cfg)
            r=dict(experiment=exp,shots=k,seed=seed,config_id=cid,**asdict(cfg),**stats(y_eval,logits.argmax(1),n),fit_seconds=seconds)
            write_json(f,r)
        trial_rows.append(r)
        return r
    def choose(k,exp):
        cs=candidates(exp,trials)
        ranked=sorted([(c,trial(k,seeds[0],exp,c)) for c in cs],key=lambda t:(-t[1]['accuracy'],-t[1]['macro_f1'],t[0].epochs))
        shortlist=[]
        for c,r in ranked[:top]:
            rr=[r]+[trial(k,s,exp,c) for s in seeds[1:]]
            shortlist.append((c,float(np.mean([a['accuracy'] for a in rr])),float(np.mean([a['macro_f1'] for a in rr]))))
        c,acc,f1=sorted(shortlist,key=lambda t:(-t[1],-t[2],t[0].epochs))[0]
        print(f'{exp} {k}-shot selected: {asdict(c)} | val {acc:.4f}',flush=True)
        return c
    def record(exp,k,seed,pred,seconds=0.,checkpoint=None):
        x,y=support[k,seed]
        r=dict(experiment=exp,method=METHODS[exp],encoder=settings['encoder'],split='val',shots=k,seed=seed,n_train=len(y),n_eval=len(y_eval),**stats(y_eval,pred,n),head_fit_seconds=seconds,checkpoint=checkpoint)
        final_rows.append(r)
        pred_parts.append(pd.DataFrame(dict(experiment=exp,encoder=settings['encoder'],split='val',shots=k,seed=seed,row_id=evaluation.row_id.to_numpy(),true_label=y_eval,pred_label=pred,true_intent=[names[i] for i in y_eval],pred_intent=[names[i] for i in pred])))
        print(f'{exp} | {k}-shot | seed={seed} | val accuracy={r["accuracy"]:.4f}',flush=True)
    for k in shots:
        print(f'=== {k}-shot ===',flush=True)
        cfg10=choose(k,'E10'); cfg11=choose(k,'E11')
        atomic_csv(pd.DataFrame(trial_rows),root/'tuning_trials.csv')
        configs={e:(cfg10 if e=='E10' else cfg11) for e in ('E10','E11','E12','E13','E14')}
        selections[str(k)]={'configs':{e:asdict(c) for e,c in configs.items()},'checkpoints':{}}
        banks={e:{} for e in configs}
        for e,c in configs.items():
            for seed in seeds:
                logits,proto,seconds,ckpt=fit_eval(k,seed,e,c,final=True)
                banks[e][seed]=(probabilities(logits),probabilities(proto))
                record(e,k,seed,logits.argmax(1),seconds,ckpt)
                selections[str(k)]['checkpoints'][f'{e}_{seed}']=ckpt
        # Select one source head by mean validation accuracy across all seeds.
        ranks={e:np.mean([r['accuracy'] for r in final_rows if r['shots']==k and r['experiment']==e]) for e in configs}
        best=max(configs,key=lambda e:ranks[e])
        lr={}
        for seed in seeds:
            x,y=support[k,seed]
            m=LogisticRegression(C=10.,max_iter=500,random_state=seed)
            m.fit(x.cpu().numpy(),y.cpu().numpy())
            if not np.array_equal(m.classes_,np.arange(n)): raise ValueError('Missing class in support')
            lr[seed]=m.predict_proba(ev.cpu().numpy())
        # Probabilities instead of raw logits: different score scales.
        def mixture(seed,w):
            head,proto=banks[best][seed]
            return (w[0]*head+w[1]*lr[seed]+w[2]*proto).argmax(1)
        options=[]
        for w in fusion_weights():
            rr=[stats(y_eval,mixture(s,w),n) for s in seeds]
            acc=float(np.mean([r['accuracy'] for r in rr])); f1=float(np.mean([r['macro_f1'] for r in rr]))
            options.append((w,acc,f1))
            fuse_rows.append(dict(shots=k,source_head=best,head_weight=w[0],logreg_weight=w[1],prototype_weight=w[2],accuracy_mean=acc,macro_f1_mean=f1))
        w,_,_=max(options,key=lambda t:(t[1],t[2]))
        selections[str(k)]['fusion']={'source_head':best,'weights':dict(head=w[0],logreg=w[1],prototype=w[2]),'prototype_alpha':1.,'logreg_C':10.}
        for seed in seeds: record('E15',k,seed,mixture(seed,w),checkpoint=selections[str(k)]['checkpoints'][f'{best}_{seed}'])
        write_json(root/'selected_configs.json',selections)
        atomic_csv(pd.DataFrame(fuse_rows),root/'fusion_grid.csv')
        metrics=pd.DataFrame(final_rows).sort_values(['experiment','shots','seed'])
        atomic_csv(metrics,root/'metrics.csv')
        atomic_csv(pd.concat(pred_parts,ignore_index=True),root/'predictions.csv')
        atomic_csv(summarize(metrics),root/'summary.csv')
    write_json(root/'COMPLETE.json',{'runs':len(final_rows),'expected':len(shots)*len(seeds)*len(METHODS)})
    return root


def run(root,device='auto',trials=12,top=3,batch_size=64,threads=2):
    if not 1<=top<=trials<=100: raise ValueError('Require 1 <= top <= trials <= 100')
    root=Path(root); torch.set_num_threads(threads)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device)
    train,_,names=load_banking(root)
    manifest=prepare_protocol(root,train,names)
    chosen=selected_indices(manifest); pos={i:j for j,i in enumerate(chosen)}
    selected=train.iloc[chosen].reset_index(drop=True)
    label_dir=Path(__file__).resolve().parents[1]/'data'
    desc=json.loads((label_dir/'label_descriptions.json').read_text())
    alt=json.loads((label_dir/'label_descriptions_multi.json').read_text())
    if set(desc)!=set(names) or set(alt)!=set(names) or any(len(alt[n])!=2 or alt[n][0]!=desc[n] for n in names): raise ValueError('Label mismatch')
    # Preserve the exact old label frame and its cache key.
    label_frame=pd.DataFrame({'row_id':['label:'+n for n in names],'text':[desc[n] for n in names]})
    alt_frame=pd.DataFrame({'row_id':['label_alt:'+n for n in names],'text':[alt[n][1] for n in names]})
    def enc(df,part): return encode_cached(df,root,ENCODER,part,batch_size,128,REVISION)
    vec=enc(selected,'train_selected'); a=enc(label_frame,'label_descriptions'); b=enc(alt_frame,'label_descriptions_alt')
    if vec.shape[1]!=a.shape[1] or a.shape!=b.shape: raise ValueError('Embedding dimension mismatch')
    single=tensor(a[:,None,:],device); multi=tensor(np.stack([a,b],axis=1),device)
    evaluation=train.iloc[manifest['validation']].reset_index(drop=True)
    ev=tensor(vec[[pos[i] for i in manifest['validation']]],device)
    support={}
    for k in manifest['shots']:
        for s in manifest['seeds']:
            ids=manifest['train'][str(s)][str(k)]
            support[k,s]=(tensor(vec[[pos[i] for i in ids]],device),tensor(train.iloc[ids].label.to_numpy(),device,True))
    settings=dict(version=VERSION,protocol=PROTOCOL,encoder=ENCODER,revision=REVISION,max_length=128,manifest_sha256=digest(manifest),labels_sha256=digest(alt),trials=trials,top=top,seeds=manifest['seeds'],shots=manifest['shots'],hard_k=5,hard_weight=2.,device=str(device),versions={p:importlib.metadata.version(p) for p in ('torch','numpy','pandas','scikit-learn','transformers','sentence-transformers','datasets')})
    tag=ENCODER.replace('/','--')+f'--{REVISION}--len128'
    out=root/'results'/PROTOCOL/tag/VERSION/digest(settings)[:16]/'val'
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'label_descriptions_multi.json',alt)
    print(f'Validation results directory: {out}',flush=True)
    return execute(out,manifest,names,support,ev,evaluation.label.to_numpy(),evaluation,single,multi,settings,trials,top)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--trials',type=int,default=12); p.add_argument('--top',type=int,default=3); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--threads',type=int,default=2); p.add_argument('--path-output')
    a=p.parse_args(); out=run(a.root,a.device,a.trials,a.top,a.batch_size,a.threads)
    if a.path_output: Path(a.path_output).write_text(str(out))

if __name__=='__main__': main()
