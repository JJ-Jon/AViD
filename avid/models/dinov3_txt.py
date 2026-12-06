"""DINOv3-Txt integration used by the adaptation and diagnostic pipelines."""

from __future__ import annotations

import pickle
from pathlib import Path
from urllib.parse import urlparse

import torch
import torch.nn.functional as F
from torch import nn

from .dinov3_core.eval.text.dinotxt_model import DINOTxt, DINOTxtConfig
from .dinov3_core.eval.text.text_transformer import TextTransformer
from .dinov3_core.eval.text.tokenizer import get_tokenizer
from .dinov3_core.hub import backbones


def _autocast(device: torch.device):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        enabled=device.type == "cuda",
    )


class DINOv3TxtTeacher(nn.Module):
    """DINOv3 ViT-L/16 plus the task-independent text interface.

    The backbone and text transformer are frozen; only ``vision_head`` is
    trainable.
    """

    def __init__(self, classnames: list[str], device: torch.device,
                 text_weights: str | None = None,
                 backbone_weights: str | None = None,
                 bpe_path: str | None = None,
                 prompt_template: str = "a photo of a {}.",
                 allow_random: bool = False):
        super().__init__()
        self.device = device
        self.prompt_template = prompt_template
        if allow_random and backbone_weights and not text_weights:
            raise ValueError(
                "allow_random without DINOv3-Txt weights cannot be combined "
                "with pretrained backbone weights"
            )
        for label, path in (
            ("DINOv3 backbone", backbone_weights),
            ("DINOv3-Txt", text_weights),
        ):
            if path and not urlparse(str(path)).scheme and not Path(path).is_file():
                raise FileNotFoundError(f"{label} checkpoint not found: {path}")
        pretrained_backbone = bool(backbone_weights) or not allow_random
        vision_backbone = backbones.dinov3_vitl16(
            pretrained=pretrained_backbone,
            weights=backbone_weights if backbone_weights else backbones.Weights.LVD1689M,
        )
        model_config = DINOTxtConfig(
            embed_dim=2048,
            vision_model_freeze_backbone=True,
            vision_model_train_img_size=224,
            vision_model_use_class_token=True,
            vision_model_use_patch_tokens=True,
            vision_model_num_head_blocks=2,
            vision_model_head_blocks_drop_path=0.3,
            vision_model_use_linear_projection=False,
            vision_model_patch_tokens_pooler_type="mean",
            vision_model_patch_token_layer=1,
            text_model_freeze_backbone=False,
            text_model_num_head_blocks=0,
            text_model_head_blocks_is_causal=False,
            text_model_head_blocks_drop_prob=0.0,
            text_model_tokens_pooler_type="argmax",
            text_model_use_linear_projection=True,
            init_logit_scale=4.0,
            init_logit_bias=None,
            freeze_logit_scale=False,
        )
        text_backbone = TextTransformer(
            context_length=77,
            vocab_size=49408,
            dim=1280,
            num_heads=20,
            num_layers=24,
            ffn_ratio=4,
            is_causal=True,
            ls_init_value=None,
            dropout_prob=0.0,
        )
        self.model = DINOTxt(
            model_config=model_config,
            vision_backbone=vision_backbone,
            text_backbone=text_backbone,
        ).to(device)
        if text_weights:
            try:
                state = torch.load(text_weights, map_location=device, weights_only=True)
            except (TypeError, RuntimeError, pickle.UnpicklingError):
                state = torch.load(text_weights, map_location=device, weights_only=False)
            self.load_message = self.model.load_state_dict(state, strict=False)
        elif allow_random:
            self.model.init_weights()
            self.load_message = None
        elif not allow_random:
            raise ValueError("text_weights is required unless allow_random is enabled")

        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.vision_head = self.model.visual_model.head
        for parameter in self.vision_head.parameters():
            parameter.requires_grad = True

        tokenizer_path = bpe_path or str(
            Path(__file__).resolve().parents[1]
            / "assets"
            / "bpe_simple_vocab_16e6.txt.gz"
        )
        tokenizer = get_tokenizer(bpe_path_or_url=tokenizer_path)
        self.tokenizer = tokenizer
        names = [name.replace("_", " ").lower() for name in classnames]
        tokens = tokenizer.tokenize([prompt_template.format(name) for name in names]).to(device)
        self.classname_tokens = tokens
        with torch.no_grad():
            self.text_features = self.model.encode_text(tokens, normalize=True)
        self.logit_scale = self.model.logit_scale
        self.text_model = self.model.text_model
        self.classnames = list(classnames)
        self.eval()

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, None]:
        with torch.no_grad(), _autocast(self.device):
            features = self.model.encode_image(image, normalize=True)
            logits = self.model.logit_scale.exp() * features @ self.text_features.t()
        return logits, None

    def train_logits(self, image: torch.Tensor) -> torch.Tensor:
        """Recompute current text-aligned logits with VisionHead gradients."""
        with torch.no_grad():
            class_token, patch_tokens, register_tokens = (
                self.model.visual_model.get_backbone_features(image)
            )
            tokens = torch.cat([
                class_token.unsqueeze(1), register_tokens, patch_tokens,
            ], dim=1)
        image_tokens = self.vision_head(tokens)
        class_output = image_tokens[:, 0]
        patch_output = image_tokens[
            :, self.model.visual_model.num_register_tokens + 1 :
        ]
        features = [class_output]
        if self.model.visual_model.use_patch_tokens:
            features.append(patch_output.mean(dim=1))
        features = F.normalize(torch.cat(features, dim=-1), dim=-1)
        return self.model.logit_scale.exp() * features @ self.text_features.t()

    def trainable_image_logits(self, image: torch.Tensor) -> torch.Tensor:
        """Compute image-text logits while preserving gradients through vision."""
        features = self.model.encode_image(image, normalize=True)
        return self.model.logit_scale.exp() * features @ self.text_features.t()

    def forward_frozen(self, image: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Explicit alias used by teacher-side adaptation controls."""
        return self.forward(image)

    @torch.no_grad()
    def backbone_features(self, image: torch.Tensor,
                           feature_type: str = "concat") -> torch.Tensor:
        class_token, patch_tokens, _ = self.model.visual_model.get_backbone_features(image)
        class_feature = F.normalize(class_token.float(), dim=-1)
        patch_feature = F.normalize(patch_tokens.float().mean(dim=1), dim=-1)
        if feature_type == "cls":
            return class_feature
        if feature_type == "patch":
            return patch_feature
        if feature_type == "concat":
            return F.normalize(torch.cat([class_feature, patch_feature], dim=-1), dim=-1)
        raise ValueError(f"Unknown visual feature type: {feature_type}")

    @torch.no_grad()
    def image_features(self, image: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(image, normalize=True)
