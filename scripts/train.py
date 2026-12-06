#!/usr/bin/env python3
"""Train AViD or one of its controlled variants."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from avid.adaptation.trainer import AdaptationTrainer
from avid.adaptation.gates import AVAILABLE_MODES
from avid.data.loader import build_loaders, limit_loaders
from avid.models.dinov3_txt import DINOv3TxtTeacher
from avid.utils.config import load_config
from avid.utils.logging import create_logger
from avid.utils.reproducibility import set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AViD source-free adaptation")
    parser.add_argument("-c", "--config", default="configs/visda_dinov3.yaml")
    parser.add_argument("--gpu_id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--s", type=int, default=None)
    parser.add_argument("--t", type=int, default=None)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--dataset_root", default=None)
    parser.add_argument("--source_root", default=None)
    parser.add_argument("--output_root", default="runs")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--dinov3_weights", default=None)
    parser.add_argument("--dinov3_backbone_weights", default=None)
    parser.add_argument("--bpe_path", default=None)
    parser.add_argument("--ablation", choices=AVAILABLE_MODES, default=None)
    parser.add_argument("--lambda_kd", type=float, default=None)
    parser.add_argument("--lambda_vh", type=float, default=None)
    parser.add_argument("--vh_lr_mult", type=float, default=None)
    parser.add_argument("--vh_conf_threshold", type=float, default=None)
    parser.add_argument("--knn_k", type=int, default=None)
    parser.add_argument("--feat_type", choices=["cls", "patch", "concat"], default=None)
    parser.add_argument("--max_epoch", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--bank_num_workers", type=int, default=None)
    parser.add_argument("--feature_archive", default=None)
    parser.add_argument("--checkpoint_output", default=None)
    parser.add_argument("--save_checkpoint", action="store_true")
    parser.add_argument("--selector_stats", action="store_true")
    parser.add_argument("--allow_random", action="store_true",
                        help="Build randomly initialized DINOv3 modules for smoke tests")
    parser.add_argument("--dry_run", action="store_true",
                        help="Validate setup and execute a short training run")
    parser.add_argument(
        "--smoke_samples", type=int, default=256,
        help="Samples per loader for dry-run only; use 0 for a full dry-run",
    )
    return parser


def _task(cfg) -> str:
    source = str(cfg.dset_domains[int(cfg.s)])
    target = str(cfg.dset_domains[int(cfg.t)])
    return f"{source[0].upper()}2{target[0].upper()}"


def prepare_runtime(cli, ablation_override: str | None = None):
    cfg = load_config(cli.config, cli)
    cfg.s = 0 if cfg.get("s") is None else int(cfg.s)
    cfg.t = 1 if cfg.get("t") is None else int(cfg.t)
    cfg.seed = int(cfg.get("seed", 2020) if cfg.get("seed") is not None else 2020)
    cfg.task = _task(cfg)
    cfg.ablation = ablation_override or cfg.get("ablation") or "full"
    cfg.data_root = cfg.get("data_root") or "data"
    cfg.dataset_root = cfg.get("dataset_root") or "dataset"
    cfg.source_root = cfg.get("source_root") or cfg.get("src_pretrained_path", "model/source")
    cfg.lambda_kd = 1.0 if cfg.get("lambda_kd") is None else cfg.lambda_kd
    cfg.lambda_vh = 0.1 if cfg.get("lambda_vh") is None else cfg.lambda_vh
    cfg.vh_lr_mult = 0.1 if cfg.get("vh_lr_mult") is None else cfg.vh_lr_mult
    cfg.vh_conf_threshold = 0.8 if cfg.get("vh_conf_threshold") is None else cfg.vh_conf_threshold
    cfg.knn_k = 20 if cfg.get("knn_k") is None else cfg.knn_k
    cfg.feat_type = cfg.get("feat_type") or "concat"
    cfg.prompt_template = cfg.get("prompt_template") or "a photo of a {}."
    cfg.num_workers = int(cfg.get("num_workers", 0) if cfg.get("num_workers") is not None else 0)
    cfg.bank_num_workers = int(
        cfg.get("bank_num_workers", 2)
        if cfg.get("bank_num_workers") is not None else 2
    )
    cfg.batch_size = int(cfg.get("batch_size", 64))
    if cli.dry_run and cli.max_steps is None:
        cfg.max_steps = 1
    if cli.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cli.gpu_id)
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(cli.output_dir) if cli.output_dir else (
        Path(cli.output_root) / cfg.ablation / str(cfg.dset_name) /
        cfg.task / f"seed{cfg.seed}_{timestamp}"
    )
    logger = create_logger(output_dir)
    logger.info("AViD configuration: %s", dict(cfg))
    logger.info("Device: %s", device)

    loaders = build_loaders(
        cfg,
        cfg.data_root,
        cfg.s,
        cfg.t,
        dataset_root=cfg.dataset_root,
    )
    if cli.dry_run and cli.smoke_samples > 0:
        loaders = limit_loaders(loaders, cli.smoke_samples)
        logger.info("Dry-run loader limit: %d samples per split", cli.smoke_samples)
    class_file = Path(cfg.data_root) / cfg.dset_name / "classname.txt"
    classnames = [line.strip() for line in class_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(classnames) != int(cfg.class_num):
        raise ValueError(
            f"Expected {cfg.class_num} class names, found {len(classnames)} in {class_file}"
        )
    cfg.classnames = classnames
    teacher = DINOv3TxtTeacher(
        classnames=classnames,
        device=device,
        text_weights=cli.dinov3_weights,
        backbone_weights=cli.dinov3_backbone_weights,
        bpe_path=cli.bpe_path,
        prompt_template=cfg.prompt_template,
        allow_random=bool(cli.allow_random),
    )
    return cfg, loaders, teacher, device, output_dir, logger


def main(argv=None) -> float:
    parser = build_parser()
    cli = parser.parse_args(argv)
    cfg, loaders, teacher, device, output_dir, logger = prepare_runtime(cli)
    trainer = AdaptationTrainer(
        cfg, loaders, teacher, device, output_dir, logger,
        mode=cfg.ablation,
        selector_stats=bool(cli.selector_stats),
    )
    if cli.dry_run:
        logger.info("Dry run requested; setup is valid and a short run will follow.")
    return trainer.run()


if __name__ == "__main__":
    main()
