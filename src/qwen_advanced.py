"""E16–E22: frozen Qwen3 embeddings, no new backbone hyperparameter search."""
import hashlib,json,time
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from .advanced_common import QWEN,QWEN_REV,DATA,prepare,config,Results,save_npz,release,BLOCKS
from .data import selected_indices,write_json
from .train import TrainConfig,tensor,fit_head,make_model
from .optimization import fit,scores,probabilities,fusion_weights
from .run_optimization import stats
from .run_contrastive import atomic_csv
from .baselines import nearest_centroid


def last_token(hidden,mask):
    positions=torch.arange(mask.shape[1],device=mask.device).expand_as(mask)
    idx=positions.masked_fill(mask==0,-1).max(dim=1).values
    if (idx<0).any(): raise ValueError('Empty token sequence')
    return hidden[torch.arange(len(idx),device=hidden.device),idx]


def encode_qwen(texts, ids, root, device, batch_size, max_length=128, revision=QWEN_REV, force_dtype=None):
    # Plain text, symmetric classification: no retrieval instruction on either side.
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type=='cuda' else torch.float32
    if force_dtype is not None:
        dtype = getattr(torch, force_dtype.removeprefix('torch.'))
        if dtype == torch.bfloat16 and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Original Qwen precision is BF16; use L4/A100 or a BF16-capable GPU.')
    meta=dict(encoder=QWEN,revision=revision,max_length=max_length,pooling='last_nonpad',padding='left',prompt='',dtype=str(dtype),normalized=True,format=1)
    h=hashlib.sha256(json.dumps(meta,sort_keys=True).encode())
    for i,t in zip(ids,texts): h.update(json.dumps([i,t],ensure_ascii=False).encode()+b'\n')
    path=Path(root)/'cache'/'embeddings'/QWEN.replace('/','--')/f'advanced_{h.hexdigest()[:20]}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if not np.array_equal(z['row_ids'],ids): raise ValueError('Cache row mismatch')
            v=z['vectors']
        print('Qwen cache hit:',path,flush=True)
    else:
        from transformers import AutoModel,AutoTokenizer
        from tqdm.auto import tqdm
        tok=AutoTokenizer.from_pretrained(QWEN,revision=revision,padding_side='left')
        model=AutoModel.from_pretrained(QWEN,revision=revision,torch_dtype=dtype).to(device).eval()
        parts=[]
        with torch.inference_mode():
            for i in tqdm(range(0,len(texts),batch_size),desc='Qwen encoding'):
                x=tok(texts[i:i+batch_size],padding=True,truncation=True,max_length=max_length,return_tensors='pt').to(device)
                hidden=model(**x,use_cache=False).last_hidden_state
                parts.append(F.normalize(last_token(hidden,x['attention_mask']).float(),dim=-1).cpu().numpy())
        v=np.concatenate(parts).astype('float32'); del model; release()
        if not np.isfinite(v).all(): raise FloatingPointError('Qwen embeddings nonfinite')
        save_npz(path,row_ids=np.asarray(ids,dtype=str),vectors=v)
        write_json(path.with_suffix('.json'),{**meta,'shape':list(v.shape)})
    if v.shape!=(len(texts),1024) or not np.isfinite(v).all(): raise ValueError('Invalid Qwen vectors')
    return v,meta


def run(root,device,batch_size,shots,seeds):
    train,m,names,desc,ev=prepare(root); chosen=selected_indices(m); pos={i:j for j,i in enumerate(chosen)}
    selected=train.iloc[chosen]; texts=selected.text.tolist()+desc; ids=selected.row_id.tolist()+['label:'+n for n in names]
    vectors,meta=encode_qwen(texts,ids,root,device,batch_size)
    labels=tensor(vectors[len(chosen):,None,:],device); vec=vectors[:len(chosen)]
    evx=tensor(vec[[pos[i] for i in m['validation']]],device); yev=ev.label.to_numpy()
    old=json.loads((DATA/'bge_selected_configs.json').read_text())
    out,settings=config(root,'qwen',m,desc,dict(encoder=QWEN,embedding=meta,shots=list(shots),seeds=list(seeds),transferred_configs=old,device=str(device),fusion_grid_step=.25))
    res=Results(out,ev,names,QWEN); ck=out/'checkpoints'; ck.mkdir(exist_ok=True)
    selections={}; fusion_rows=[]
    for k in shots:
        cfg19=TrainConfig(**old[str(k)]['configs']['E10']); cfg20=TrainConfig(**old[str(k)]['configs']['E11'])
        cfgs={'E18':replace(cfg20,lambda_supcon=0.,lambda_label=0.),'E19':cfg19,'E20':cfg20,'E21':cfg20}
        banks={e:{} for e in cfgs}; lrs={}
        for s in seeds:
            ii=m['train'][str(s)][str(k)]; x=tensor(vec[[pos[i] for i in ii]],device); y=tensor(train.iloc[ii].label.to_numpy(),device,True)
            xa=x.cpu().numpy(); ya=y.cpu().numpy(); ea=evx.cpu().numpy()
            t=time.perf_counter(); lr=LogisticRegression(C=10.,max_iter=500,random_state=s).fit(xa,ya)
            if not np.array_equal(lr.classes_,np.arange(len(names))): raise ValueError('LogReg class order mismatch')
            lrs[s]=lr.predict_proba(ea)
            if not res.completed('E16',k,s): res.record('E16',k,s,lrs[s].argmax(1),time.perf_counter()-t)
            if not res.completed('E17',k,s): res.record('E17',k,s,nearest_centroid(xa,ya,ea))
            for e,c in cfgs.items():
                path=ck/(res.key(e,k,s)+'.pt'); t=time.perf_counter()
                if path.exists():
                    state=torch.load(path,map_location='cpu',weights_only=True); model=make_model(x.shape[1],len(names),c,device); model.load_state_dict(state['state_dict']); model.eval(); seconds=state['fit_seconds']
                else:
                    if e=='E18': model,h=fit_head(xa,ya,labels[:,0].cpu().numpy(),'E05',s,c,device)
                    else: model,h=fit(x,y,labels,{'E19':'E10','E20':'E11','E21':'E14'}[e],s,c)
                    if device.type=='cuda': torch.cuda.synchronize()
                    seconds=time.perf_counter()-t
                    atomic_csv(pd.DataFrame(h),path.with_suffix('.csv'))
                    tmp=path.with_suffix('.tmp'); torch.save(dict(state_dict={a:b.detach().cpu() for a,b in model.state_dict().items()},fit_seconds=seconds),tmp); tmp.replace(path)
                logits,proto=scores(model,x,y,labels,evx)
                banks[e][s]=(probabilities(logits),probabilities(proto))
                if not res.completed(e,k,s): res.record(e,k,s,logits.argmax(1),seconds,str(path.relative_to(out)))
                del model
        # All choices made on validation, global across seeds, not per-seed.
        best=max(('E19','E20','E21'),key=lambda e:np.mean([stats(yev,banks[e][s][0].argmax(1),len(names))['accuracy'] for s in seeds]))
        def mix(s,w): return (w[0]*banks[best][s][0]+w[1]*lrs[s]+w[2]*banks[best][s][1]).argmax(1)
        opts=[]
        for w in fusion_weights():
            rr=[stats(yev,mix(s,w),len(names)) for s in seeds]; a=np.mean([r['accuracy'] for r in rr]); f=np.mean([r['macro_f1'] for r in rr]); opts.append((w,a,f))
            fusion_rows.append(dict(shots=k,source_head=best,head_weight=w[0],logreg_weight=w[1],prototype_weight=w[2],accuracy_mean=a,macro_f1_mean=f))
        w,_,_=max(opts,key=lambda z:(z[1],z[2]))
        for s in seeds:
            if not res.completed('E22',k,s): res.record('E22',k,s,mix(s,w),checkpoint='checkpoints/'+res.key(best,k,s)+'.pt')
        selections[str(k)]=dict(configs={e:asdict(c) for e,c in cfgs.items()},fusion=dict(source_head=best,weights=dict(head=w[0],logreg=w[1],prototype=w[2]),prototype_alpha=1.,logreg_C=10.))
        write_json(out/'selected_configs.json',selections); atomic_csv(pd.DataFrame(fusion_rows),out/'fusion_grid.csv')
    res.finish(BLOCKS['qwen'],shots,seeds)
    return out
