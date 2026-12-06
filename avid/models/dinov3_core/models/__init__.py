"""Minimal backbone exports required by the AViD DINOv3-Txt wrapper.

The upstream package exposes training, ConvNeXt, checkpoint and distributed
components here. AViD only needs the ViT constructor, so keeping this module
small avoids importing unavailable optional components.
"""

from .vision_transformer import (
    DinoVisionTransformer,
    init_weights_vit,
    vit_base,
    vit_large,
    vit_small,
)

__all__ = [
    "DinoVisionTransformer",
    "init_weights_vit",
    "vit_base",
    "vit_large",
    "vit_small",
]
