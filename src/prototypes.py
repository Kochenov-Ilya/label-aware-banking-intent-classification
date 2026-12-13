import torch
from torch.nn import functional as F


def prototype_scores(train_z, train_y, label_z, eval_z, alpha=0.7):
    """Normalized class mean mixed with the normalized label description."""
    classes = len(label_z)
    means = torch.stack([train_z[train_y == c].mean(dim=0) for c in range(classes)])
    means = F.normalize(means, dim=-1)
    labels = F.normalize(label_z, dim=-1)
    mixed = F.normalize(alpha * means + (1 - alpha) * labels, dim=-1)
    return F.normalize(eval_z, dim=-1) @ mixed.T
