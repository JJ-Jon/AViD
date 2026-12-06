# Third-Party Components

AViD includes the subset of the official DINOv3 implementation required to
instantiate the ViT-L/16 backbone and DINOv3-Txt interface. The imported code
covers the vision transformer, VisionHead, text transformer, tokenizer, and
their direct dependencies under `avid/models/dinov3_core/`. Upstream copyright
headers are retained.

These files remain subject to the DINOv3 License Agreement reproduced in
`third_party/DINOV3_LICENSE.md`. The integrated code does not change the terms
for obtaining or using DINOv3 model assets. Backbone and DINOv3-Txt checkpoints
must be downloaded from the official Meta repository after accepting that
license; AViD does not redistribute them.

The tokenizer implementation and BPE vocabulary follow the OpenAI CLIP
tokenizer distributed under the MIT License. Its license is reproduced in
`third_party/OPENAI_CLIP_LICENSE.md`. Upstream attribution comments are
retained in the corresponding source file.
