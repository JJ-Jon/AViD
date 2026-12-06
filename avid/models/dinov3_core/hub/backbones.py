# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""Minimal DINOv3 ViT-L/16 constructor required by AViD."""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from urllib.parse import urlparse

from ..models.vision_transformer import DinoVisionTransformer
from .utils import _DINOV3_BASE_URL, _safe_load_state_dict_from_url


class Weights(Enum):
    LVD1689M = "LVD1689M"
    SAT493M = "SAT493M"


_WEIGHT_FILES = {
    Weights.LVD1689M: "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    Weights.SAT493M: "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
}


def _is_url(value: str) -> bool:
    return urlparse(value).scheme in {"https", "http", "file"}


def _weight_url(weights: Weights | str) -> str:
    if isinstance(weights, Weights):
        filename = _WEIGHT_FILES[weights]
        return f"{_DINOV3_BASE_URL}/dinov3_vitl16/{filename}"
    value = str(weights)
    if _is_url(value):
        return value
    return Path(value).expanduser().resolve().as_uri()


def _uses_sat_norm(weights: Weights | str) -> bool:
    if weights == Weights.SAT493M:
        return True
    if weights == Weights.LVD1689M:
        return False
    matches = re.findall(r"-([0-9a-fA-F]{8})\.pth(?:$|[?#])", str(weights))
    if len(matches) != 1:
        raise ValueError(
            "The ViT-L/16 checkpoint must retain its official eight-character "
            f"hash suffix: {weights}"
        )
    return matches[0].lower() == "eadcf0ff"


def dinov3_vitl16(
    *,
    pretrained: bool = True,
    weights: Weights | str = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    """Build the DINOv3 ViT-L/16 backbone used by DINOv3-Txt."""
    untie_global_and_local_cls_norm = _uses_sat_norm(weights) if pretrained else False
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=1024,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-5,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        untie_global_and_local_cls_norm=untie_global_and_local_cls_norm,
        **kwargs,
    )
    if pretrained:
        state = _safe_load_state_dict_from_url(
            _weight_url(weights),
            map_location="cpu",
            check_hash=check_hash,
        )
        model.load_state_dict(state, strict=True)
    else:
        model.init_weights()
    return model


__all__ = ["Weights", "dinov3_vitl16"]
