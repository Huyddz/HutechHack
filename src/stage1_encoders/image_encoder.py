from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.stage1_encoders.arcface_loss import SubCenterArcFace


class _ImageDataset(Dataset):
    def __init__(self, image_paths: list[Path], labels: np.ndarray | None, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        tensor = self.transform(img)
        if self.labels is None:
            return tensor
        return tensor, int(self.labels[idx])


class ImageEncoder(nn.Module):
    def __init__(self, backbone_name: str = "convnext_small.fb_in22k_ft_in1k", emb_dim: int = 512, pretrained: bool = True):
        super().__init__()
        import timm

        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        in_features = self.backbone.num_features
        self.proj = nn.Linear(in_features, emb_dim) if in_features != emb_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.backbone(x)), p=2, dim=1)


def extract_image_oof_embeddings(
    df: pd.DataFrame,
    images_dir: str | Path,
    backbone_name: str = "convnext_small.fb_in22k_ft_in1k",
    emb_dim: int = 512,
    k_sub: int = 3,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-4,
    output_path: str | Path | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Train 5-fold Sub-center ArcFace image encoders and return L2-normalized OOF embeddings."""
    import timm

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    images_dir = Path(images_dir)
    all_paths = [images_dir / name for name in df["image"].tolist()]
    oof_emb = np.zeros((len(df), emb_dim), dtype=np.float32)

    for fold in sorted(df["fold"].unique()):
        train_mask = (df["fold"] != fold).to_numpy()
        val_mask = (df["fold"] == fold).to_numpy()
        train_labels, _ = pd.factorize(df.loc[train_mask, "label_group"])

        model = ImageEncoder(backbone_name, emb_dim=emb_dim, pretrained=True).to(dev)
        data_cfg = timm.data.resolve_model_data_config(model.backbone)
        train_tf = timm.data.create_transform(**data_cfg, is_training=True)
        val_tf = timm.data.create_transform(**data_cfg, is_training=False)

        head = SubCenterArcFace(emb_dim, int(train_labels.max() + 1), k_sub=k_sub).to(dev)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=lr)

        train_ds = _ImageDataset([p for p, m in zip(all_paths, train_mask) if m], train_labels, train_tf)
        val_ds = _ImageDataset([p for p, m in zip(all_paths, val_mask) if m], None, val_tf)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

        model.train()
        head.train()
        for _ in range(epochs):
            for imgs, y in train_loader:
                imgs, y = imgs.to(dev), y.to(dev)
                optimizer.zero_grad()
                loss = head(model(imgs), y)
                loss.backward()
                optimizer.step()

        model.eval()
        val_vecs = []
        with torch.no_grad():
            for imgs in val_loader:
                val_vecs.append(model(imgs.to(dev)).cpu().numpy())
        oof_emb[val_mask] = np.vstack(val_vecs).astype(np.float32)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, oof_emb)
    return oof_emb
