import random
from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch.nn import functional as F
from .model import ProjectionHead
from .losses import supervised_contrastive_loss, label_alignment_loss


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 60
    lr: float = 0.001
    weight_decay: float = 0.01
    hidden: int = 128
    dropout: float = 0.1
    temperature: float = 0.07
    lambda_supcon: float = 0.5
    lambda_label: float = 0.5
    alpha: float = 0.7


FLAGS = {'E05': (False, False), 'E06': (True, False),
         'E07': (False, True), 'E08': (True, True)}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def tensor(x, device, labels=False):
    return torch.as_tensor(x, dtype=torch.long if labels else torch.float32, device=device)


def make_model(dimension, classes, cfg, device):
    return ProjectionHead(dimension, classes, cfg.hidden, cfg.dropout, cfg.temperature).to(device)


def fit_head(x, y, descriptions, experiment, seed, cfg, device):
    seed_everything(seed)
    x, y, descriptions = tensor(x, device), tensor(y, device, True), tensor(descriptions, device)
    if not torch.equal(torch.unique(y), torch.arange(len(descriptions), device=device)):
        raise ValueError('Every class must occur in the support set')
    model = make_model(x.shape[1], len(descriptions), cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_supcon, use_label = FLAGS[experiment]
    history = []
    # Full batch: only 385/770 samples, all same-class positives available.
    # Same optimizer steps, architecture and support examples in all ablations.
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits, z = model(x)
        ce = F.cross_entropy(logits, y)
        sup = supervised_contrastive_loss(z, y, cfg.temperature) if use_supcon else z.new_zeros(())
        lab = label_alignment_loss(z, model.encode(descriptions), y, cfg.temperature) if use_label else z.new_zeros(())
        loss = ce + cfg.lambda_supcon * sup + cfg.lambda_label * lab
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss: {experiment}, epoch {epoch}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        history.append(dict(epoch=epoch, loss=loss.item(), ce=ce.item(), supcon=sup.item(), label_loss=lab.item()))
    model.eval()
    return model, history
