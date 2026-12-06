# Unlocking Text-Aligned DINOv3 for Source-Free Domain Adaptation via Agreement-Guided Visual Neighbor Distillation

## 🎉Accepted at AAAI 2027.🎉

This repository contains the official PyTorch implementation of our AAAI 2027 paper, *Unlocking Text-Aligned DINOv3 for Source-Free Domain Adaptation via Agreement-Guided Visual Neighbor Distillation* (**AViD**).

**Jiajian Zeng† · Weiwei Xiang† · Guangyi Xiao\* · Junyi Li · Hao Chen**<br>
College of Computer Science and Electronic Engineering, Hunan University<br>
† Equal contribution · \* Corresponding author

<p align="center">
  <img src="assets/framework.png" alt="AViD Framework" width="95%">
</p>

## 📁 Project Structure

```text
AViD/
├── configs/                  # Benchmark YAML configs (Office-31, Office-Home, VisDA-C, DomainNet-126)
├── avid/                     # Core AViD package
│   ├── adaptation/           # Trainer, visual memory bank, and gradient-agreement gate
│   ├── data/                 # Dataset loader and image-list resolution
│   ├── diagnostics/          # Agreement-gate selector statistics
│   ├── evaluation/           # Evaluation metrics and feature extraction
│   ├── losses/               # Consensus adaptation and neighbor distillation losses
│   ├── models/               # Source student wrappers and DINOv3 / DINOv3-Txt interface
│   └── utils/                # Config, logging, optimization, and reproducibility utilities
├── scripts/                  # Training entry points
│   ├── train.py              # Main entry point for adaptation training
│   └── train_domainnet.py    # Entry point configured for DomainNet-126
├── data/                     # Relative image lists and class-name files
├── docs/                     # Third-party license notices
├── third_party/              # Upstream DINOv3 and CLIP license texts
└── tests/                    # Lightweight unit tests
```

## Installation

Create a Python 3.12 environment (for example, via Conda):

```bash
conda create -n avid python=3.12 -y
conda activate avid
```

Install a PyTorch + torchvision build matching your local CUDA version following the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining dependencies and register the local `avid` package:

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

All main results in the paper were obtained with **Python 3.12.3**, **PyTorch 2.8.0 (CUDA 12.8)**, and **torchvision 0.23.0**.

## Dataset and Pre-trained Model Setup

Dataset images, pre-trained source models, and official DINOv3 weights are not distributed with this repository. Please prepare them locally before running AViD.

### Datasets

Download Office-31, Office-Home, VisDA-C, and DomainNet-126 from their official sources and place them under a single dataset root (e.g., `datasets/`):

```text
datasets/
├── office31/
├── office-home/
├── visda/
└── mini_DomainNet/
```

The list files under `data/` (`office31/`, `office-home/`, `visda/`, and `domainnet126/`) store relative image paths:

```text
relative/path/to/image.jpg class_index
```

Because `avid/data/loader.py` joins each entry with `--dataset_root` at runtime, you do not need to rewrite the `*_list.txt` files manually—simply pass `--dataset_root /path/to/datasets`.

### Pre-trained Source Models

For the pre-trained source models used in this repository, we referred to the [source-free-domain-adaptation](https://github.com/tntek/source-free-domain-adaptation) repository. After obtaining the weights, place them under `model/source/` using the following source-domain directories:

| Dataset | Required source-domain directories |
| --- | --- |
| Office-Home | `office-home/{A,C,P,R}/` |
| Office-31 | `office31/{A,D,W}/` |
| VisDA-C | `visda/T/` |
| DomainNet-126 | `domainnet126/{C,P,R,S}/` |

> **Note:** If you download the source checkpoints from `tntek/source-free-domain-adaptation`, rename `office/` to `office31/` and `VISDA-C/` to `visda/` under `model/source/` so the directory names match the configs.

For Office-Home, Office-31, and VisDA-C, each source-domain directory should contain the three component checkpoints:

```text
source_F.pt
source_B.pt
source_C.pt
```

For DomainNet-126, each source-domain directory (`C/`, `P/`, `R/`, `S/`) should contain its corresponding checkpoint (`best_clipart_2020.pth`, `best_painting_2020.pth`, `best_real_2020.pth`, `best_sketch_2020.pth`).

### Official DINOv3 & DINOv3-Txt Weights

Download the official DINOv3 ViT-L/16 backbone and DINOv3-Txt weights from the [Meta DINOv3 repository](https://github.com/facebookresearch/dinov3) after accepting its license:

| Component | Filename |
| --- | --- |
| DINOv3 ViT-L/16 backbone | `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` |
| DINOv3-Txt interface | `dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth` |

## Running Experiments

Run all commands below from the repository root.

### Benchmark Configs and Domain Indices

| Config | Domains (`--s` / `--t`) |
| --- | --- |
| `configs/office31_dinov3.yaml` | `0`: Amazon, `1`: DSLR, `2`: Webcam |
| `configs/office_home_dinov3.yaml` | `0`: Art, `1`: Clipart, `2`: Product, `3`: Real-World |
| `configs/visda_dinov3.yaml` | `0`: Train (synthetic), `1`: Validation (real) |
| `configs/domainnet126_dinov3.yaml` | `0`: Clipart, `1`: Painting, `2`: Real, `3`: Sketch |

### Adaptation Training

As an example, to run **Office-31 A → D** (`--s 0 --t 1`, seed `2020`):

```bash
python scripts/train.py \
  --config configs/office31_dinov3.yaml --s 0 --t 1 --seed 2020 \
  --data_root data --dataset_root /path/to/datasets \
  --source_root model/source \
  --dinov3_backbone_weights /path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  --dinov3_weights /path/to/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth
```

- **Other benchmarks**: switch `--config` according to the table above (for DomainNet-126, use `scripts/train_domainnet.py`) and set `--s` / `--t` for the desired source–target pair.
- **Seeds**: main three-seed results in the paper use seeds `2020`, `2026`, and `2027`.
- **Quick sanity check**: append `--dry_run --smoke_samples 128` to verify the pipeline in one optimization step before launching a full run.

### Outputs and Logs

- **Training logs**: saved to `runs/<mode>/<dataset>/<task>/seed<seed>_<timestamp>/training.log` (or `--output_dir`).
- **Checkpoints**: pass `--save_checkpoint` to save `final_model.pt` in the run directory (or set `--checkpoint_output`).

## Citation

If this codebase or paper helps your work, please cite:

```bibtex
@inproceedings{zeng2027avid,
  title     = {Unlocking Text-Aligned DINOv3 for Source-Free Domain Adaptation via Agreement-Guided Visual Neighbor Distillation},
  author    = {Zeng, Jiajian and Xiang, Weiwei and Xiao, Guangyi and Li, Junyi and Chen, Hao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Contact

If you have any questions or run into issues, feel free to open an issue or reach out to [Jiajian Zeng](mailto:realjonjj@hnu.edu.cn).

## License

Original AViD code is released under the [MIT License](LICENSE). Bundled DINOv3 files remain governed by the DINOv3 License Agreement (`third_party/DINOV3_LICENSE.md`), and CLIP tokenizer attribution is noted in `third_party/OPENAI_CLIP_LICENSE.md` (see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)).
