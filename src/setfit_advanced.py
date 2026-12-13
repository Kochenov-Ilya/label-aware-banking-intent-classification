"""E04: official SetFit library, same BGE initialization and support splits."""
import tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
from .advanced_common import BGE,BGE_REV,prepare,config,Results,release,BLOCKS
from .train import seed_everything
from .data import write_json


def run(root,device,shots,seeds,iterations,batch_size):
    if device.type!='cuda': raise RuntimeError('E04 GPU recommended/required by runner. Select T4 or L4.')
    from datasets import Dataset
    from setfit import SetFitModel,Trainer,TrainingArguments
    train,m,names,desc,ev=prepare(root)
    out,settings=config(root,'setfit',m,desc,dict(encoder=BGE,revision=BGE_REV,shots=list(shots),seeds=list(seeds),
         num_iterations=iterations,batch_size=batch_size,num_epochs=1,body_learning_rate=2e-5,normalize_embeddings=True,max_length=128,device=str(device),head='SetFit default sklearn LogisticRegression',use_amp=True))
    res=Results(out,ev,names,BGE); ck=out/'checkpoints'; ck.mkdir(exist_ok=True)
    for k in shots:
        for s in seeds:
            exp='E04'; path=ck/res.key(exp,k,s); meta=path/'fit_metadata.json'
            if res.completed(exp,k,s):
                if not meta.exists(): raise FileNotFoundError(f'Checkpoint missing: {path}')
                continue
            seed_everything(s)
            if meta.exists():
                model=SetFitModel.from_pretrained(str(path),device=str(device)); seconds=__import__('json').loads(meta.read_text())['fit_seconds']
            else:
                ids=m['train'][str(s)][str(k)]; df=train.iloc[ids]
                ds=Dataset.from_dict({'text':df.text.tolist(),'label':df.label.astype(int).tolist()})
                model=SetFitModel.from_pretrained(BGE,revision=BGE_REV,device=str(device),normalize_embeddings=True)
                model.model_body.max_seq_length=128
                t=time.perf_counter()
                with tempfile.TemporaryDirectory(prefix='banking77_setfit_') as tmp:
                    args=TrainingArguments(output_dir=tmp,batch_size=batch_size,num_epochs=1,num_iterations=iterations,body_learning_rate=2e-5,max_length=128,seed=s,use_amp=True,report_to='none',save_strategy='no',logging_steps=50)
                    trainer=Trainer(model=model,args=args,train_dataset=ds)
                    trainer.train(); torch.cuda.synchronize(); seconds=time.perf_counter()-t
                    # Save locally first; publish complete checkpoint to Drive.
                    local=Path(tmp)/'final'; model.save_pretrained(str(local)); del trainer
                    if path.exists(): shutil.rmtree(path)
                    shutil.copytree(local,path); write_json(meta,{'fit_seconds':seconds})
            pred=model.predict(ev.text.tolist(),batch_size=batch_size,use_labels=False)
            if isinstance(pred,torch.Tensor): pred=pred.cpu().numpy()
            res.record(exp,k,s,np.asarray(pred,dtype=int),seconds,str(path.relative_to(out))); del model; release()
    res.finish(BLOCKS['setfit'],shots,seeds); return out
