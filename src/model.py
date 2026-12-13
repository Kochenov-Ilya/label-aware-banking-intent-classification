import torch
from torch import nn
from torch.nn import functional as F


class ProjectionHead(nn.Module):
    """Shared residual projection for frozen query and label embeddings."""
    def __init__(self, dimension, classes, hidden=128, dropout=0.1, temperature=0.07):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, hidden),
                                        nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dimension))
        # Start with identity geometry; same initialization in E05–E08.
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)
        self.class_weights = nn.Parameter(torch.empty(classes, dimension))
        nn.init.normal_(self.class_weights, std=0.02)
        self.temperature = temperature

    def encode(self, x):
        x = F.normalize(x, dim=-1)
        return F.normalize(x + 0.1 * self.projection(x), dim=-1)

    def classify(self, z):
        return z @ F.normalize(self.class_weights, dim=-1).T / self.temperature

    def forward(self, x):
        z = self.encode(x)
        return self.classify(z), z
