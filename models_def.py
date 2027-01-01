"""Shared model definitions & thin re-export of canonical Stage 0 parser/guards."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from transformers import AutoConfig, AutoModel

from src.stage0_data.attr_extractor import (
    PARSER_SCHEMA_VERSION,
    PRODUCT_TYPE_PATTERNS,
    TIERS,
    UNIT_CONVERSION as UNIT_MAP,
    build_unit_query_variants,
    clean_bytes_literal as decode_bytes_literal,
    compare_num_sets,
    compare_product_type,
    compare_str_sets,
    evaluate_pair_decision,
    extract_attributes as parse_attributes_dict,
    extract_brands,
    extract_product_type,
    is_identity_sufficient,
    normalize_search_text,
    query_token_stats,
)


def is_hf_siglip(model_name: str) -> bool:
    return "siglip" in model_name.lower() and "/" in model_name


def get_img_transform(model_name: str, img_size: int, norm_mean=None, norm_std=None):
    if norm_mean is None or norm_std is None:
        if is_hf_siglip(model_name):
            norm_mean, norm_std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        else:
            norm_mean, norm_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])


class ShopeeImageNet(nn.Module):
    def __init__(self, model_name: str, emb_dim: int, pretrained: bool = False):
        super().__init__()
        self.is_hf_siglip = is_hf_siglip(model_name)
        if self.is_hf_siglip:
            base = AutoModel.from_pretrained(model_name) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(model_name))
            self.vision = base.vision_model
            in_features = self.vision.config.hidden_size
        else:
            self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
            in_features = self.backbone.num_features
        self.neck = nn.Sequential(
            nn.Linear(in_features, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.vision(pixel_values=x).pooler_output if self.is_hf_siglip else self.backbone(x)
        return F.normalize(self.neck(feats), dim=1)


class ShopeeTextNet(nn.Module):
    def __init__(self, model_name: str, emb_dim: int, pretrained: bool = False):
        super().__init__()
        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        hidden = self.encoder.config.hidden_size
        self.neck = nn.Sequential(
            nn.Linear(hidden, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    @torch.no_grad()
    def extract(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(out.size()).float()
        pooled = torch.sum(out * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        return F.normalize(self.neck(pooled), dim=1)
