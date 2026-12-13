from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.stage1_encoders.arcface_loss import SubCenterArcFace


class _TextDataset(Dataset):
    def __init__(self, titles: list[str], labels: np.ndarray | None):
        self.titles = titles
        self.labels = labels

    def __len__(self) -> int:
        return len(self.titles)

    def __getitem__(self, idx: int):
        if self.labels is None:
            return self.titles[idx]
        return self.titles[idx], int(self.labels[idx])


class TextEncoder(nn.Module):
    def __init__(self, backbone_name: str = "intfloat/multilingual-e5-base", emb_dim: int = 512):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden = self.backbone.config.hidden_size
        self.proj = nn.Linear(hidden, emb_dim) if hidden != emb_dim else nn.Identity()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(self.proj(pooled), p=2, dim=1)


def extract_text_oof_embeddings(
    df: pd.DataFrame,
    backbone_name: str = "intfloat/multilingual-e5-base",
    emb_dim: int = 512,
    k_sub: int = 3,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-4,
    max_length: int = 64,
    output_path: str | Path | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Train 5-fold Sub-center ArcFace text encoders and return L2-normalized OOF embeddings."""
    from transformers import AutoTokenizer

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    all_titles = df["title"].fillna("").astype(str).tolist()
    oof_emb = np.zeros((len(df), emb_dim), dtype=np.float32)

    def _collate(batch):
        if isinstance(batch[0], tuple):
            texts, labels = zip(*batch)
            enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            return enc, torch.tensor(labels, dtype=torch.long)
        return tokenizer(list(batch), padding=True, truncation=True, max_length=max_length, return_tensors="pt")

    for fold in sorted(df["fold"].unique()):
        train_mask = (df["fold"] != fold).to_numpy()
        val_mask = (df["fold"] == fold).to_numpy()
        train_labels, _ = pd.factorize(df.loc[train_mask, "label_group"])

        model = TextEncoder(backbone_name, emb_dim=emb_dim).to(dev)
        head = SubCenterArcFace(emb_dim, int(train_labels.max() + 1), k_sub=k_sub).to(dev)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=lr)

        train_ds = _TextDataset([t for t, m in zip(all_titles, train_mask) if m], train_labels)
        val_ds = _TextDataset([t for t, m in zip(all_titles, val_mask) if m], None)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)

        model.train()
        head.train()
        for _ in range(epochs):
            for enc, y in train_loader:
                optimizer.zero_grad()
                emb = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
                loss = head(emb, y.to(dev))
                loss.backward()
                optimizer.step()

        model.eval()
        val_vecs = []
        with torch.no_grad():
            for enc in val_loader:
                val_vecs.append(model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev)).cpu().numpy())
        oof_emb[val_mask] = np.vstack(val_vecs).astype(np.float32)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, oof_emb)
    return oof_emb
