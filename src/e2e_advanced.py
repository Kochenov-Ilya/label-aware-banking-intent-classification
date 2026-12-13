"""E23–E25: update every BGE parameter and the same projection/classification head."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .advanced_common import BGE,BGE_REV,prepare,config,Results,release,BLOCKS
from .data import write_json
from .model import ProjectionHead
from .losses import supervised_contrastive_loss,label_alignment_loss
from .train import seed_everything
from .run_contrastive import atomic_csv


def balanced_batches(y,classes_per_batch,seed):
    """Use each support example exactly once per epoch, with >=2 per present class."""
    rng=np.random.default_rng(seed); groups={}
    for c in np.unique(y):
        ids=rng.permutation(np.flatnonzero(y==c)); n=len(ids)
        if n<2: raise ValueError('Need at least two examples/class')
        # For odd K use one triple and then pairs; e.g. 5 -> 3+2.
        cuts=[3] if n%2 else []
        cuts += [2]*((n-sum(cuts))//2)
        groups[int(c)]=np.split(ids,np.cumsum(cuts)[:-1])
    batches=[]
    for i in range(max(map(len,groups.values()))):
        cs=rng.permutation([c for c,g in groups.items() if i<len(g)])
        # Do not let a tail batch have only one class if avoidable.
        chunks=np.array_split(cs,max(1,int(np.ceil(len(cs)/classes_per_batch))))
        for chunk in chunks:
            ids=np.concatenate([groups[int(c)][i] for c in chunk]); batches.append(rng.permutation(ids))
    rng.shuffle(batches)
    return batches


class EndToEnd(nn.Module):
    def __init__(self,body,classes,hidden=128,dropout=.1,temperature=.07):
        super().__init__(); self.body=body
        self.head=ProjectionHead(body.config.hidden_size,classes,hidden,dropout,temperature)
    def encode(self,inputs):
        # BGE model card uses CLS pooling and L2-normalized embeddings.
        return self.head.encode(self.body(**inputs).last_hidden_state[:,0].float())
    def forward(self,inputs):
        z=self.encode(inputs)
        return self.head.classify(z),z


def objective(logits,z,y,d,exp,temperature=.07,lambda_supcon=.25,lambda_label=.5):
    ce=F.cross_entropy(logits.float(),y)
    sup=supervised_contrastive_loss(z.float(),y,temperature) if exp=='E25' else ce.new_zeros(())
    lab=label_alignment_loss(z.float(),d.float(),y,temperature) if exp in ('E24','E25') else ce.new_zeros(())
    return ce+lambda_supcon*sup+lambda_label*lab,ce,sup,lab


def tokenize(tok,texts,device,max_length):
    return tok(list(texts),padding=True,truncation=True,max_length=max_length,return_tensors='pt').to(device)


@torch.inference_mode()
def predict(model,tok,texts,device,max_length=128,batch=64):
    model.eval(); preds=[]
    for start in range(0,len(texts),batch):
        logits,_=model(tokenize(tok,texts[start:start+batch],device,max_length))
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return np.asarray(preds)


def fit_one(model,tok,texts,y,desc,exp,seed,device,settings):
    epochs=settings['epochs']; temp=settings['temperature']; ml=settings['max_length']
    batches=[balanced_batches(y,settings['classes_per_batch'],seed+ep*1009) for ep in range(epochs)]
    opt=torch.optim.AdamW([{'params':model.body.parameters(),'lr':settings['body_lr']},
                           {'params':model.head.parameters(),'lr':settings['head_lr']}],weight_decay=.01)
    total=sum(map(len,batches)); warm=max(1,int(total*.1))
    from transformers import get_linear_schedule_with_warmup
    sched=get_linear_schedule_with_warmup(opt,warm,total)
    mixed=device.type=='cuda'; dtype=torch.bfloat16 if mixed and torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=mixed and dtype==torch.float16)
    desc_input=tokenize(tok,desc,device,ml) if exp!='E23' else None
    history=[]
    for ep,groups in enumerate(batches,1):
        model.train(); accum=[]; skipped=0
        for idx in groups:
            x=tokenize(tok,[texts[i] for i in idx],device,ml); yy=torch.as_tensor(y[idx],dtype=torch.long,device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=mixed):
                logits,z=model(x)
                d=model.encode(desc_input) if desc_input is not None else None
            # Contrastive logits and losses in FP32, not fp16.
            loss,ce,sup,lab=objective(logits,z,yy,d,exp,temp,settings['lambda_supcon'],settings['lambda_label'])
            if not torch.isfinite(loss): raise FloatingPointError(f'{exp}: nonfinite loss')
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not scaler.is_enabled())
            old_scale=scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale()>=old_scale: sched.step()
            else: skipped+=1
            accum.append([float(v.detach()) for v in (loss,ce,sup,lab)])
        r=dict(epoch=ep,steps=len(groups),skipped_amp_steps=skipped,**dict(zip(('loss','ce','supcon','label_loss'),np.mean(accum,axis=0).tolist())))
        history.append(r); print(f'{exp} epoch {ep}/{epochs} loss={r["loss"]:.4f} skipped={skipped}',flush=True)
    return history


def save_half(model,path):
    # Compact checkpoint, evaluate the exact stored weights reloaded as fp32.
    state={k:(v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k,v in model.state_dict().items()}
    tmp=path.with_suffix('.tmp'); torch.save(state,tmp); tmp.replace(path)
    model.load_state_dict(state)


def run(root,device,shots,seeds,epochs,classes_per_batch,gradient_checkpointing):
    if device.type!='cuda': raise RuntimeError('E23–E25 require a GPU in this notebook. Select T4/L4/A100.')
    from transformers import AutoModel,AutoTokenizer
    train,m,names,desc,ev=prepare(root)
    params=dict(encoder=BGE,revision=BGE_REV,shots=list(shots),seeds=list(seeds),epochs=epochs,classes_per_batch=classes_per_batch,
                body_lr=2e-5,head_lr=1e-3,temperature=.07,lambda_supcon=.25,lambda_label=.5,hidden=128,dropout=.1,max_length=128,
                gradient_checkpointing=gradient_checkpointing,device=str(device),precision='bf16' if torch.cuda.is_bf16_supported() else 'fp16_amp',checkpoint_dtype='float16',eval_dtype='float32',pooling='CLS',warmup_fraction=.1,weight_decay=.01)
    out,settings=config(root,'e2e',m,desc,params); res=Results(out,ev,names,BGE); ck=out/'checkpoints'; ck.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(BGE,revision=BGE_REV)
    for k in shots:
        for s in seeds:
            idx=m['train'][str(s)][str(k)]; df=train.iloc[idx]; texts=df.text.tolist(); y=df.label.to_numpy()
            for exp in BLOCKS['e2e']:
                path=ck/(res.key(exp,k,s)+'.pt'); history_path=path.with_suffix('.csv'); meta_path=path.with_suffix('.json')
                if res.completed(exp,k,s):
                    if not path.exists(): raise FileNotFoundError(f'Checkpoint missing: {path}')
                    continue
                seed_everything(s); body=AutoModel.from_pretrained(BGE,revision=BGE_REV)
                if gradient_checkpointing: body.gradient_checkpointing_enable()
                model=EndToEnd(body,len(names),settings['hidden'],settings['dropout'],settings['temperature']).to(device)
                if path.exists():
                    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); seconds=float(__import__('json').loads(meta_path.read_text())['fit_seconds']) if meta_path.exists() else 0.
                else:
                    t=time.perf_counter(); h=fit_one(model,tok,texts,y,desc,exp,s,device,settings); torch.cuda.synchronize(); seconds=time.perf_counter()-t
                    atomic_csv(pd.DataFrame(h),history_path); write_json(meta_path,{'fit_seconds':seconds}); save_half(model,path)
                pred=predict(model,tok,ev.text.tolist(),device,settings['max_length'],batch=32)
                res.record(exp,k,s,pred,seconds,str(path.relative_to(out))); del model,body; release()
    res.finish(BLOCKS['e2e'],shots,seeds); return out
