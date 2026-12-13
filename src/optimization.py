"""E10–E15: frozen-encoder tuning and label-aware ablations."""
from dataclasses import replace
import math
import numpy as np
import torch
from torch.nn import functional as F
from .train import TrainConfig, make_model, seed_everything
from .losses import supervised_contrastive_loss
from .prototypes import prototype_scores

METHODS = {'E10':'Tuned CE + Label Loss', 'E11':'Tuned CE + SupCon + Label Loss',
           'E12':'E11 + Label-aware Initialization', 'E13':'E11 + Multiple Label Descriptions',
           'E14':'E11 + Hard Negative Label Loss', 'E15':'Semantic Score Fusion'}


def candidates(family, count=12):
    """Fixed, deterministic random search, including the original configuration."""
    base = TrainConfig(lambda_supcon=0.0 if family == 'E10' else 0.5)
    rng = np.random.default_rng(20261211)
    out = [base, replace(base, epochs=20), replace(base, epochs=40, dropout=.2),
           replace(base, lambda_label=1., lambda_supcon=0. if family=='E10' else .1)]
    while len(out) < count:
        c = replace(base, epochs=int(rng.choice([20,40,60,100])),
                    lr=float(rng.choice([.0001,.0003,.001])), hidden=int(rng.choice([64,128,256])),
                    dropout=float(rng.choice([.1,.2,.3])), temperature=float(rng.choice([.03,.07,.1])),
                    lambda_label=float(rng.choice([.25,.5,1.,2.])),
                    lambda_supcon=0. if family=='E10' else float(rng.choice([.1,.25,.5,1.])))
        if c not in out:
            out.append(c)
    return out[:count]


def encode_labels(model, labels):
    # labels [C, V, D]. Average normalized projections, then normalize again.
    c,v,d = labels.shape
    return F.normalize(model.encode(labels.reshape(c*v,d)).reshape(c,v,d).mean(1), dim=-1)


def hard_label_mask(labels, k=5):
    # Similarity of frozen label descriptions, independent of validation/test.
    z = F.normalize(labels.mean(1), dim=-1)
    sim = z @ z.T
    sim.fill_diagonal_(float('-inf'))
    idx = sim.topk(min(k,len(z)-1), dim=1).indices
    mask = torch.zeros_like(sim, dtype=torch.bool)
    return mask.scatter_(1,idx,True)


def label_loss(z, descriptions, y, temperature, hard=None, weight=2.):
    logits = z @ descriptions.T / temperature
    if hard is not None:
        # Denominator upweighting: positive logit is never modified.
        logits = logits + hard[y].to(logits.dtype) * math.log(weight)
    return F.cross_entropy(logits,y)


def fit(x,y,labels,experiment,seed,cfg):
    seed_everything(seed)
    model=make_model(x.shape[1],len(labels),cfg,x.device)
    if experiment=='E12':
        with torch.no_grad():
            # Keep the initial row norms comparable to the random classifier.
            norms=model.class_weights.norm(dim=1,keepdim=True)
            model.class_weights.copy_(F.normalize(labels.mean(1),dim=-1)*norms)
    hard=hard_label_mask(labels) if experiment=='E14' else None
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    history=[]
    for epoch in range(cfg.epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        logits,z=model(x)
        ce=F.cross_entropy(logits,y)
        sup=supervised_contrastive_loss(z,y,cfg.temperature) if cfg.lambda_supcon else z.new_zeros(())
        lab=label_loss(z,encode_labels(model,labels),y,cfg.temperature,hard)
        loss=ce+cfg.lambda_supcon*sup+cfg.lambda_label*lab
        if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        history.append(dict(epoch=epoch+1,loss=loss.item(),ce=ce.item(),supcon=sup.item(),label_loss=lab.item()))
    return model.eval(),history


@torch.inference_mode()
def scores(model,x,y,labels,ev):
    z=model.encode(ev)
    classifier=model.classify(z)
    proto=prototype_scores(model.encode(x),y,encode_labels(model,labels),z,alpha=1.)/model.temperature
    return classifier.cpu().numpy(),proto.cpu().numpy()


def probabilities(logits):
    logits=np.asarray(logits,dtype=np.float64)
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


def fusion_weights():
    # Convex combinations, step .25, includes all pure components.
    return [(i/4,j/4,(4-i-j)/4) for i in range(5) for j in range(5-i)]
