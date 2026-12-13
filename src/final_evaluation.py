"""Locked evaluation of the exact 150 validation runs; no neural training or tuning."""
import argparse, hashlib, importlib.metadata, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics import accuracy_score, f1_score
from .data import load_banking, fingerprint, selected_indices, write_json
from .embeddings import encode_cached
from .train import TrainConfig, make_model, tensor
from .prototypes import prototype_scores
from .optimization import scores, probabilities
from .advanced_common import release
from .qwen_advanced import encode_qwen
from .e2e_advanced import EndToEnd, tokenize
from .run_contrastive import atomic_csv

DATA = Path(__file__).resolve().parents[1] / 'data'
FROZEN = DATA / 'frozen'
LOCK = json.loads((FROZEN/'locked_config.json').read_text())
M = LOCK['manifest']; BLOCKS=LOCK['blocks']; SEEDS=M['seeds']; SHOTS=M['shots']; N=len(M['label_names'])
GROUPS={'bge':['E01','E02','E03']+[f'E{i:02}' for i in range(5,16)],'qwen':[f'E{i:02}' for i in range(16,23)],'setfit':['E04'],'e2e':['E23','E24','E25']}
EXPECTED={(f'E{i:02}',k,s) for i in range(1,26) for k in SHOTS for s in SEEDS}
VAL=pd.read_csv(FROZEN/'validation_metrics.csv').set_index(['experiment','shots','seed'])
VP=pd.read_csv(FROZEN/'validation_predictions.csv')
VP_GROUPS={key:df.set_index('row_id') for key,df in VP.groupby(['experiment','shots','seed'])}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def outdir(root): return Path(root)/'final_evaluation_v1'/sha(FROZEN/'locked_config.json')[:16]
def block_path(root,b): return Path(root)/BLOCKS[b]['relative_path']
def checkpoint(root,e,k,s):
    if e in ('E01','E02','E03','E16','E17'): return None
    if e in ('E05','E06','E07','E08','E09'):
        return block_path(root,'contrastive').parent/'checkpoints'/f'{"E08" if e=="E09" else e}_{k}shot_seed{s}.pt'
    if e in ('E10','E11','E12','E13','E14','E15'):
        sel=BLOCKS['optimization']['selected'][str(k)]; src=sel['fusion']['source_head'] if e=='E15' else e
        return block_path(root,'optimization')/'checkpoints'/sel['checkpoints'][f'{src}_{s}']
    if e=='E04': return block_path(root,'setfit')/'checkpoints'/f'{e}_{k}shot_seed{s}'
    if e in ('E23','E24','E25'): return block_path(root,'e2e')/'checkpoints'/f'{e}_{k}shot_seed{s}.pt'
    src=BLOCKS['qwen']['selected'][str(k)]['fusion']['source_head'] if e=='E22' else e
    return block_path(root,'qwen')/'checkpoints'/f'{src}_{k}shot_seed{s}.pt'

def preflight(root):
    root=Path(root); out=outdir(root); out.mkdir(parents=True,exist_ok=True)
    if set(VAL.index)!=EXPECTED or len(VAL)!=150: raise ValueError('Frozen validation incomplete')
    for name,h in LOCK['description_files'].items():
        if sha(DATA/name)!=h: raise ValueError('Description file changed: '+name)
    mf=root/'splits'/f'{M["protocol"]}.json'
    if not mf.exists() or json.loads(mf.read_text())!=M: raise ValueError('Original split manifest missing or changed: '+str(mf))
    for b,entry in BLOCKS.items():
        p=block_path(root,b)
        if json.loads((p/'run_config.json').read_text())!=entry['config']: raise ValueError('Original configuration changed: '+str(p))
        if 'selected' in entry and json.loads((p/'selected_configs.json').read_text())!=entry['selected']: raise ValueError('Selected configurations changed: '+str(p))
    missing=[]; inventory={}
    for e,k,s in sorted(EXPECTED):
        p=checkpoint(root,e,k,s)
        if p is None: continue
        ok=p.is_file() if e!='E04' else p.is_dir() and (p/'fit_metadata.json').is_file() and (p/'model_head.pkl').is_file()
        if not ok: missing.append(str(p)); continue
        inventory[str(p.relative_to(root))]={'bytes':p.stat().st_size} if p.is_file() else {'files':{str(f.relative_to(p)):f.stat().st_size for f in p.rglob('*') if f.is_file()}}
    if missing: raise FileNotFoundError('Missing original checkpoints (do not retrain on test):\n'+'\n'.join(sorted(set(missing))))
    train,test,names=load_banking(root)
    if names!=M['label_names'] or fingerprint(train)!=M['train_sha256']: raise ValueError('Dataset identity mismatch')
    if len(test)!=3080: raise ValueError('Expected full official test')
    v=sorted(M['validation']); norm=lambda df:df.text.str.strip().str.casefold()
    tn=norm(test); vn=set(norm(train.iloc[v])); rows=[]
    for k in SHOTS:
        for s in SEEDS:
            ii=M['train'][str(s)][str(k)]; sup=train.iloc[ii]; sn=set(norm(sup))
            if set(ii)&set(v) or sn&vn or len(ii)!=k*N or not (sup.label.value_counts()==k).all(): raise ValueError('Invalid support split')
            rows.append(dict(shots=k,seed=s,train_val_overlap=0,test_rows_matching_support=int(tn.isin(sn).sum()),test_rows_matching_validation=int(tn.isin(vn).sum()),test_duplicate_rows=int(tn.duplicated().sum()),test_rows_matching_official_train=int(tn.isin(set(norm(train))).sum())))
    # Official test stays intact, even if the original dataset contains duplicates.
    atomic_csv(pd.DataFrame(rows),out/'overlap_audit.csv')
    frozen=dict(lock=LOCK,checkpoint_inventory=inventory,test_sha256=fingerprint(test))
    path=out/'frozen_manifest.json'
    if path.exists() and json.loads(path.read_text())!=frozen: raise ValueError('Frozen manifest differs from previous run')
    write_json(path,frozen)
    VAL.reset_index().to_csv(out/'validation_metrics.csv',index=False)
    versions={}
    for p in ('torch','numpy','pandas','scikit-learn','transformers','sentence-transformers','datasets','setfit'):
        try: versions[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError: pass
    write_json(out/'environment.json',dict(versions=versions,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None))
    print(f'Frozen E01–E25; {len(inventory)} distinct saved checkpoints; output: {out}',flush=True)
    return out,train,test,names

def tfidf(text,y,seed):
    return Pipeline([('tfidf',FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))])),('clf',LogisticRegression(C=10.,max_iter=500,random_state=seed))]).fit(text,y)

def lr_scores(x,y,ev,s):
    model=LogisticRegression(C=10.,max_iter=500,random_state=s).fit(x,y)
    if not np.array_equal(model.classes_,np.arange(N)): raise ValueError('Class order')
    return model.predict_proba(ev)

def cent_scores(x,y,ev):
    x=normalize(x); return normalize(ev)@normalize(np.stack([x[y==c].mean(0) for c in range(N)])).T

def load_head(root,e,k,s,cfg,dim,device):
    model=make_model(dim,N,cfg,device); state=torch.load(checkpoint(root,e,k,s),map_location='cpu',weights_only=True); model.load_state_dict(state['state_dict']); return model.eval()

def mix(head,lr,proto,weights): return weights['head']*head+weights['logreg']*lr+weights['prototype']*proto

class Recorder:
    def __init__(self,out,val,test,names):
        self.out=out; self.val=val; self.test=test; self.names=names; self.runs=out/'runs'; self.runs.mkdir(exist_ok=True)
    def paths(self,e,k,s):
        key=f'{e}_{k}shot_seed{s}'; return self.runs/(key+'.csv'),self.runs/(key+'.json')
    def done(self,e,k,s):
        p,j=self.paths(e,k,s); return p.is_file() and j.is_file()
    def record(self,e,k,s,v,t):
        v=np.asarray(v);t=np.asarray(t)
        if v.shape!=(len(self.val),N) or t.shape!=(len(self.test),N) or not np.isfinite(v).all() or not np.isfinite(t).all(): raise ValueError(f'Invalid scores {e,k,s}')
        vp=v.argmax(1); pred=t.argmax(1); top=np.argsort(-t,axis=1,kind='stable')[:,:3]; y=self.test.label.to_numpy(); yv=self.val.label.to_numpy()
        old=VP_GROUPS[e,k,s].loc[self.val.row_id]; assert np.array_equal(old.true_label,yv)
        replay=float(np.mean(vp==old.pred_label.to_numpy()))
        # Report numerical/version drift; no configuration choice based on test.
        if replay<.99: print(f'WARNING: validation prediction agreement {e,k,s} = {replay:.3%}; inspect environment before reporting.',flush=True)
        info=VAL.loc[e,k,s]; p,j=self.paths(e,k,s)
        row=dict(experiment=e,method=info.method,encoder=info.encoder,split='test',shots=k,seed=s,n_train=k*N,n_eval=len(y),accuracy=float(np.mean(pred==y)),macro_f1=float(f1_score(y,pred,labels=np.arange(N),average='macro',zero_division=0)),top3_accuracy=float(np.mean((top==y[:,None]).any(1))),validation_original_accuracy=float(info.accuracy),validation_replay_accuracy=float(np.mean(vp==yv)),validation_agreement=replay)
        frame=pd.DataFrame(dict(experiment=e,shots=k,seed=s,row_id=self.test.row_id,true_label=y,pred_label=pred,true_intent=[self.names[i] for i in y],pred_intent=[self.names[i] for i in pred],top2_label=top[:,1],top3_label=top[:,2]))
        atomic_csv(frame,p); write_json(j,row); print(f'{e} {k}-shot seed={s}: test {row["accuracy"]:.4f}; val agreement {replay:.3%}',flush=True)
    def both(self,e,k,s,arr): self.record(e,k,s,arr[:len(self.val)],arr[len(self.val):])

@torch.inference_mode()
def frozen_heads(root,group,train,test,val,names,rec,device,bge_batch,qwen_batch):
    if all(rec.done(e,k,s) for e in GROUPS[group] for k in SHOTS for s in SEEDS): return
    chosen=selected_indices(M); pos={i:j for j,i in enumerate(chosen)}; selected=train.iloc[chosen].reset_index(drop=True)
    desc=json.loads((DATA/'label_descriptions.json').read_text()); alt=json.loads((DATA/'label_descriptions_multi.json').read_text())
    texts=[desc[n] for n in names]; ids=['label:'+n for n in names]
    if group=='bge':
        c=BLOCKS['baseline']['config']; enc=lambda df,part:encode_cached(df,root,c['encoder'],part,bge_batch,c['max_length'],c['revision'])
        vec=enc(selected,'train_selected'); tv=enc(test,'test'); a=enc(pd.DataFrame(dict(row_id=ids,text=texts)),'label_descriptions'); b=enc(pd.DataFrame(dict(row_id=['label_alt:'+n for n in names],text=[alt[n][1] for n in names])),'label_descriptions_alt')
        multi=tensor(np.stack([a,b],axis=1),device); select=BLOCKS['optimization']['selected']
    else:
        c=BLOCKS['qwen']['config']['embedding']; enc=lambda t,i:encode_qwen(t,i,root,device,qwen_batch,c['max_length'],c['revision'],force_dtype=c['dtype'])[0]
        allv=enc(selected.text.tolist()+texts,selected.row_id.tolist()+ids); vec=allv[:len(chosen)]; a=allv[len(chosen):]; tv=enc(test.text.tolist(),test.row_id.tolist()); select=BLOCKS['qwen']['selected']
    single=tensor(a[:,None,:],device); ev=np.concatenate([vec[[pos[i] for i in M['validation']]],tv]); tev=tensor(ev,device); eval_text=val.text.tolist()+test.text.tolist()
    for k in SHOTS:
        for s in SEEDS:
            if all(rec.done(e,k,s) for e in GROUPS[group]): continue
            ii=M['train'][str(s)][str(k)]; x=vec[[pos[i] for i in ii]]; y=train.iloc[ii].label.to_numpy(); tx=tensor(x,device); ty=tensor(y,device,True)
            lr=lr_scores(x,y,ev,s); lr_id='E02' if group=='bge' else 'E16'; cent_id='E03' if group=='bge' else 'E17'
            if group=='bge' and not rec.done('E01',k,s):
                model=tfidf(train.iloc[ii].text.tolist(),y,s); rec.both('E01',k,s,model.predict_proba(eval_text))
            if not rec.done(lr_id,k,s): rec.both(lr_id,k,s,lr)
            if not rec.done(cent_id,k,s): rec.both(cent_id,k,s,cent_scores(x,y,ev))
            if group=='bge':
                cfg=TrainConfig(**BLOCKS['contrastive']['config']['train_config'])
                for e in ['E05','E06','E07','E08']:
                    if rec.done(e,k,s) and (e!='E08' or rec.done('E09',k,s)): continue
                    model=load_head(root,e,k,s,cfg,x.shape[1],device); z=model.encode(tev)
                    if not rec.done(e,k,s): rec.both(e,k,s,model.classify(z).cpu().numpy())
                    if e=='E08' and not rec.done('E09',k,s): rec.both('E09',k,s,prototype_scores(model.encode(tx),ty,model.encode(single[:,0]),z,cfg.alpha).cpu().numpy())
                exps=['E10','E11','E12','E13','E14']; fusion='E15'
            else: exps=['E18','E19','E20','E21']; fusion='E22'
            f=select[str(k)]['fusion']; source=f['source_head']; bank=None
            for e in exps:
                if rec.done(e,k,s) and (e!=source or rec.done(fusion,k,s)): continue
                cfg=TrainConfig(**select[str(k)]['configs'][e]); model=load_head(root,e,k,s,cfg,x.shape[1],device); l,p=scores(model,tx,ty,multi if e=='E13' else single,tev)
                if not rec.done(e,k,s): rec.both(e,k,s,l)
                if e==source: bank=(probabilities(l),probabilities(p))
            if not rec.done(fusion,k,s):
                if bank is None: raise RuntimeError('Fusion source missing')
                rec.both(fusion,k,s,mix(bank[0],lr,bank[1],f['weights']))
    release()

@torch.inference_mode()
def heavy(root,group,val,test,rec,device,batch):
    if all(rec.done(e,k,s) for e in GROUPS[group] for k in SHOTS for s in SEEDS): return
    texts=val.text.tolist()+test.text.tolist(); settings=BLOCKS[group]['config']
    if group=='e2e':
        from transformers import AutoConfig,AutoModel,AutoTokenizer
        conf=AutoConfig.from_pretrained(settings['encoder'],revision=settings['revision']); tok=AutoTokenizer.from_pretrained(settings['encoder'],revision=settings['revision'])
    else: from setfit import SetFitModel
    for k in SHOTS:
        for s in SEEDS:
            for e in GROUPS[group]:
                if rec.done(e,k,s): continue
                path=checkpoint(root,e,k,s)
                if group=='setfit':
                    # Only load own trusted checkpoints; sklearn heads are pickled.
                    model=SetFitModel.from_pretrained(str(path),device=str(device)); model.model_body.max_seq_length=settings['max_length']
                    if not np.array_equal(model.model_head.classes_,np.arange(N)): raise ValueError('SetFit class order mismatch')
                    arr=np.asarray(model.predict_proba(texts,batch_size=batch,as_numpy=True))
                else:
                    model=EndToEnd(AutoModel.from_config(conf),N,settings['hidden'],settings['dropout'],settings['temperature'])
                    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); model=model.to(device).eval(); chunks=[]
                    for i in range(0,len(texts),batch):
                        logits,_=model(tokenize(tok,texts[i:i+batch],device,settings['max_length'])); chunks.append(logits.cpu().numpy())
                    arr=np.concatenate(chunks)
                rec.both(e,k,s,arr); del model; release()

def run(root,group,bge_batch=64,qwen_batch=32,heavy_batch=32):
    out,train,test,names=preflight(root); val=train.iloc[M['validation']].reset_index(drop=True); rec=Recorder(out,val,test,names)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.set_num_threads(2)
    if group in ('bge','qwen'): frozen_heads(root,group,train,test,val,names,rec,device,bge_batch,qwen_batch)
    else: heavy(root,group,val,test,rec,device,heavy_batch)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--group',choices=['preflight',*GROUPS,'all','report'],default='all'); p.add_argument('--bge-batch',type=int,default=64); p.add_argument('--qwen-batch',type=int,default=32); p.add_argument('--heavy-batch',type=int,default=32); a=p.parse_args()
    if a.group=='preflight': preflight(a.root)
    elif a.group=='report':
        from .final_analysis import report
        report(a.root)
    else:
        for g in GROUPS if a.group=='all' else [a.group]: run(a.root,g,a.bge_batch,a.qwen_batch,a.heavy_batch)
        if a.group=='all':
            from .final_analysis import report
            report(a.root)
if __name__=='__main__': main()
