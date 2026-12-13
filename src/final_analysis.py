"""Aggregate held-out predictions, fixed-seed paired bootstrap and report figures."""
import json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .final_evaluation import LOCK,M,EXPECTED,SEEDS,SHOTS,VAL,outdir,block_path
from .data import write_json,load_banking,fingerprint
from .run_contrastive import atomic_csv


def paired_bootstrap(delta, iterations=10000, seed=20261212):
    # delta [seeds, queries]; keep seeds paired and fixed; resample queries jointly.
    d=np.asarray(delta,dtype=float).mean(0); rng=np.random.default_rng(seed); samples=[]
    for i in range(0,iterations,128):
        idx=rng.integers(0,len(d),size=(min(128,iterations-i),len(d)))
        samples.extend(d[idx].mean(1))
    low,high=np.quantile(samples,[.025,.975]); return float(d.mean()),float(low),float(high)


def save(fig,folder,name):
    for ext in ('png','pdf'): fig.savefig(folder/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def report(root):
    root=Path(root); out=outdir(root); runs=out/'runs'; figdir=out/'figures'; figdir.mkdir(exist_ok=True,parents=True)
    frames=[]; rows=[]; missing=[]
    for e,k,s in sorted(EXPECTED):
        p=runs/f'{e}_{k}shot_seed{s}.csv'; j=p.with_suffix('.json')
        if not (p.exists() and j.exists()): missing.append((e,k,s)); continue
        df=pd.read_csv(p); meta=json.loads(j.read_text())
        if len(df)!=3080 or df.row_id.nunique()!=3080 or set(zip(df.experiment,df.shots,df.seed))!={(e,k,s)}: raise ValueError(f'Bad predictions {p}')
        if (meta['experiment'],meta['shots'],meta['seed'])!=(e,k,s): raise ValueError(f'Bad metrics {j}')
        frames.append(df); rows.append(meta)
    if missing: raise RuntimeError(f'Incomplete test: {len(missing)} runs missing: {missing}')
    metrics=pd.DataFrame(rows); preds=pd.concat(frames,ignore_index=True); names=M['label_names']
    atomic_csv(metrics,out/'metrics.csv'); atomic_csv(preds,out/'predictions.csv')
    summary=metrics.groupby(['experiment','method','encoder','shots'],as_index=False).agg(n_runs=('seed','size'),accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_std=('macro_f1','std'),top3_mean=('top3_accuracy','mean'),top3_std=('top3_accuracy','std'),validation_agreement_min=('validation_agreement','min'))
    atomic_csv(summary,out/'summary.csv')
    val=VAL.reset_index().groupby(['experiment','shots'],as_index=False).agg(val_accuracy=('accuracy','mean'),val_macro_f1=('macro_f1','mean'))
    atomic_csv(summary.merge(val,on=['experiment','shots']),out/'validation_vs_test.csv')
    atomic_csv(metrics[['experiment','shots','seed','validation_original_accuracy','validation_replay_accuracy','validation_agreement']],out/'validation_replay.csv')
    train,test,_=load_banking(root)
    if fingerprint(test)!=json.loads((out/'frozen_manifest.json').read_text())['test_sha256']: raise ValueError('Test changed')
    ids=test.row_id.tolist(); y=test.label.to_numpy(); banks={}
    for key,g in preds.groupby(['experiment','shots','seed']):
        g=g.set_index('row_id').loc[ids]
        if not np.array_equal(g.true_label,y): raise ValueError('True labels mismatch')
        banks[key]=g.pred_label.to_numpy()==y
    cfg=LOCK['bootstrap']; ci=[]
    for a,b in cfg['comparisons']:
        for k in SHOTS:
            delta=np.stack([banks[a,k,s].astype(float)-banks[b,k,s] for s in SEEDS])
            d,lo,hi=paired_bootstrap(delta,cfg['iterations'],cfg['seed']); ci.append(dict(method=a,reference=b,shots=k,delta_accuracy=d,ci_low=lo,ci_high=hi,primary=(a=='E15' and b=='E02'),n_queries=len(y),n_seeds=len(SEEDS),ci_excludes_zero=bool(lo>0 or hi<0)))
    ci=pd.DataFrame(ci); atomic_csv(ci,out/'paired_bootstrap.csv')
    # Prespecified ablations, not a test-based choice of the best model.
    pairs=[('E06','E05','SupCon'),('E07','E05','Label loss'),('E08','E05','Combined loss'),('E09','E08','Semantic prototypes'),('E10','E07','Label loss tuning'),('E11','E08','Combined tuning'),('E12','E11','Label initialization'),('E13','E11','Multiple descriptions'),('E14','E11','Hard negatives'),('E15','E02','Final vs baseline'),('E19','E18','Qwen label loss (confounded by tuning)'),('E24','E23','End-to-end label loss')]
    lookup=summary.set_index(['experiment','shots']).accuracy_mean
    ab=pd.DataFrame([dict(method=a,reference=b,component=n,shots=k,delta_accuracy=lookup[a,k]-lookup[b,k]) for a,b,n in pairs for k in SHOTS]); atomic_csv(ab,out/'ablation.csv')
    # Count errors over seeds; not independent observations. Compare E02 vs fixed E15.
    sub=preds[preds.experiment.isin(['E02','E15'])].copy(); sub['correct']=sub.true_label==sub.pred_label
    per=sub.groupby(['experiment','shots','true_intent'],as_index=False).agg(accuracy=('correct','mean'),n_predictions=('correct','size')); atomic_csv(per,out/'per_class_accuracy.csv')
    err=sub[~sub.correct].groupby(['experiment','shots','true_intent','pred_intent'],as_index=False).size().sort_values('size',ascending=False); atomic_csv(err,out/'confused_pairs.csv')
    paired=sub.pivot(index=['shots','seed','row_id','true_label'],columns='experiment',values='pred_label').reset_index(); paired['change']=np.select([(paired.E02!=paired.true_label)&(paired.E15==paired.true_label),(paired.E02==paired.true_label)&(paired.E15!=paired.true_label)],['fixed','regressed'],default='unchanged_correctness'); paired=paired.merge(test[['row_id','text']],on='row_id',validate='many_to_one'); atomic_csv(paired,out/'error_examples.csv')
    # Official test and overlap-excluded sensitivity analysis (never replaces primary).
    norm=lambda d:d.text.str.strip().str.casefold(); sens=[]; vn=set(norm(train.iloc[M['validation']])); tn=norm(test)
    for (e,k,s),correct in banks.items():
        sn=set(norm(train.iloc[M['train'][str(s)][str(k)]])); mask=~tn.isin(sn|vn).to_numpy(); sens.append(dict(experiment=e,shots=k,seed=s,n_eval=int(mask.sum()),accuracy=float(correct[mask].mean())))
    atomic_csv(pd.DataFrame(sens),out/'overlap_sensitivity.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    # All methods, two shots, fixed ordering.
    fig,ax=plt.subplots(figsize=(11,9)); yy=np.arange(25)
    for k,off in [(5,-.17),(10,.17)]:
        t=summary[summary.shots==k].sort_values('experiment'); ax.barh(yy+off,100*t.accuracy_mean,height=.32,xerr=100*t.accuracy_std,label=f'{k}-shot',capsize=2)
    ax.set_yticks(yy,[f'E{i:02}' for i in range(1,26)]); ax.invert_yaxis(); ax.set_xlim(0,100); ax.set_xlabel('Test accuracy (%) · mean ± SD across three seeds'); ax.legend(); fig.tight_layout(); save(fig,figdir,'all_methods')
    fig,ax=plt.subplots(figsize=(8,4));
    for e in ['E01','E02','E04','E07','E15','E19','E22','E24','E25']:
        t=summary[summary.experiment==e].sort_values('shots'); ax.plot(t.shots,t.accuracy_mean*100,marker='o',label=e)
    ax.set_xticks(SHOTS); ax.set_xlabel('Labeled support examples per class'); ax.set_ylabel('Test accuracy (%)'); ax.legend(ncol=3,fontsize=8); fig.tight_layout(); save(fig,figdir,'few_shot_accuracy')
    fig,ax=plt.subplots(figsize=(10,6)); yy=np.arange(len(pairs));
    for k,off in [(5,-.17),(10,.17)]: ax.barh(yy+off,100*ab[ab.shots==k].delta_accuracy,height=.32,label=f'{k}-shot')
    ax.set_yticks(yy,[p[2] for p in pairs]); ax.invert_yaxis(); ax.axvline(0,color='black',lw=.8); ax.set_xlabel('Accuracy difference (percentage points)'); ax.legend(); fig.tight_layout(); save(fig,figdir,'ablation')
    fig,ax=plt.subplots(figsize=(9,8)); yy=np.arange(len(ci)); d=ci.delta_accuracy.to_numpy()*100; lo=ci.ci_low.to_numpy()*100; hi=ci.ci_high.to_numpy()*100
    ax.errorbar(d,yy,xerr=np.maximum(0,np.stack([d-lo,hi-d])),fmt='o',capsize=3); ax.axvline(0,color='black',lw=.8); ax.set_yticks(yy,[f'{r.method} − {r.reference}, {r.shots}-shot' for r in ci.itertuples()]); ax.invert_yaxis(); ax.set_xlabel('Accuracy gain (pp), paired 95% bootstrap CI'); fig.tight_layout(); save(fig,figdir,'bootstrap_ci')
    # Show the same frequent confused labels for baseline and final, separately by K.
    for k in SHOTS:
        top=err[(err.shots==k)&(err.experiment=='E02')].head(6); labels=list(dict.fromkeys(top.true_intent.tolist()+top.pred_intent.tolist())); fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained'); matrices=[]
        for e in ['E02','E15']:
            t=sub[(sub.shots==k)&(sub.experiment==e)]; full=pd.crosstab(t.true_intent,t.pred_intent).reindex(index=names,columns=names,fill_value=0); rates=full.div(full.sum(axis=1),axis=0); matrices.append(rates.loc[labels,labels].to_numpy()); full.to_csv(out/f'confusion_{e}_{k}shot.csv')
        for ax,e,a in zip(axes,['E02','E15'],matrices):
            im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues'); ax.set_title(f'{e}, {k}-shot'); ax.set_xticks(range(len(labels)),labels,rotation=70,ha='right',fontsize=7); ax.set_yticks(range(len(labels)),labels,fontsize=7); ax.set_xlabel('Predicted intent'); ax.set_ylabel('True intent')
        fig.colorbar(im,ax=axes,shrink=.7,label='Fraction of true class'); save(fig,figdir,f'confusion_{k}shot')
    fig,ax=plt.subplots(figsize=(10,3)); ax.bar(np.arange(77),train.label.value_counts().reindex(range(77)).to_numpy()); ax.set_xlabel('Intent index'); ax.set_ylabel('Official train count'); fig.tight_layout(); save(fig,figdir,'class_distribution')
    fig,ax=plt.subplots(figsize=(7,4)); ax.hist(train.text.str.split().str.len(),bins=40); ax.set_xlabel('Words per query (official train)'); ax.set_ylabel('Queries'); fig.tight_layout(); save(fig,figdir,'query_lengths')
    # Learning curves from original validation-trained checkpoint histories, if available.
    histdir=block_path(root,'contrastive').parent/'checkpoints'; histories=[]
    for e in ['E05','E06','E07','E08']:
        for k in SHOTS:
            for s in SEEDS:
                p=histdir/f'{e}_{k}shot_seed{s}_history.csv'
                if p.exists(): histories.append(pd.read_csv(p).assign(experiment=e,shots=k,seed=s))
    if histories:
        hist=pd.concat(histories,ignore_index=True); atomic_csv(hist,out/'learning_curves.csv'); fig,ax=plt.subplots(figsize=(8,4))
        for (e,k),g in hist.groupby(['experiment','shots']):
            a=g.groupby('epoch').ce.mean(); ax.plot(a.index,a.values,label=f'{e}, {k}-shot')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Training cross-entropy'); ax.legend(ncol=2,fontsize=8); fig.tight_layout(); save(fig,figdir,'learning_curves')
    warning=metrics.loc[metrics.validation_agreement<.99,['experiment','shots','seed','validation_agreement']].to_dict('records')
    write_json(out/'COMPLETE.json',dict(runs=len(metrics),predictions=len(preds),primary=LOCK['primary'],validation_replay_warnings=warning,bootstrap_note='95% percentile intervals over paired test queries, fixed three support seeds; no multiplicity correction; exploratory comparisons not confirmatory.'))
    archive=root/'final_results.zip'; temp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and 'runs' not in p.relative_to(out).parts: z.write(p,'final/'+str(p.relative_to(out)))
        for p in (root/'splits').glob('*'):
            if p.is_file(): z.write(p,'splits/'+p.name)
        z.write(FROZEN_PATH(),'final/locked_config_original.json')
    temp.replace(archive); print(summary.to_string(index=False),flush=True); print('Saved',archive,flush=True); return out

def FROZEN_PATH():
    from .final_evaluation import FROZEN
    return FROZEN/'locked_config.json'
