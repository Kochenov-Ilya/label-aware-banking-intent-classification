import torch
from torch.nn import functional as F


def supervised_contrastive_loss(z, y, temperature=0.07):
    """SupCon with all same-class non-self examples as positives."""
    logits = F.normalize(z, dim=-1) @ F.normalize(z, dim=-1).T / temperature
    diagonal = torch.eye(len(y), dtype=torch.bool, device=y.device)
    positives = (y[:, None] == y[None, :]) & ~diagonal
    counts = positives.sum(dim=1)
    valid = counts > 0
    if not valid.any():
        return z.sum() * 0.0
    logits = logits.masked_fill(diagonal, float('-inf'))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    # masked_fill rather than multiplication: 0 * -inf gives NaN.
    positive_sum = log_prob.masked_fill(~positives, 0.0).sum(dim=1)
    return -(positive_sum[valid] / counts[valid]).mean()


def label_alignment_loss(z, d, y, temperature=0.07):
    return F.cross_entropy(F.normalize(z, dim=-1) @ F.normalize(d, dim=-1).T / temperature, y)
