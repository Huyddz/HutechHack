import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFace(nn.Module):
    """Sub-center ArcFace head with K sub-centers per class."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        k_sub: int = 3,
        s: float = 30.0,
        m: float = 0.4,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.k_sub = k_sub
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes * k_sub, in_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = F.normalize(emb, p=2, dim=1)
        w = F.normalize(self.weight, p=2, dim=1)

        cosine_all = torch.matmul(x, w.t()).view(-1, self.num_classes, self.k_sub)
        cosine = cosine_all.max(dim=2).values.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(dtype=cosine.dtype)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits = logits * self.s
        return F.cross_entropy(logits, labels)
