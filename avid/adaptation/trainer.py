"""Unified AViD adaptation loop for all four benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from avid.diagnostics.selector import (
    AGREEMENT_FIELDS,
    EPOCH_FIELDS,
    QUADRANT_FIELDS,
    SelectorEpochStats,
    append_tsv,
)
from avid.evaluation.features import (
    clone_state_dict,
    extract_student_features,
    extract_teacher_features,
    save_feature_archive,
)
from avid.evaluation.metrics import balanced_accuracy
from avid.losses.consensus import consensus_loss
from avid.losses.neighbor import neighbor_kl, update_cosine_gate
from avid.models.domainnet import DomainNetStudent
from avid.models.student import load_three_part_student
from avid.utils.optimization import build_param_groups, lr_scheduler, op_copy
from avid.utils.reproducibility import preserve_rng_state

from .bank import VisualBank
from .gates import AVAILABLE_MODES, reduce_loss, select_gate


def _amp(device: torch.device):
    return autocast(device_type=device.type, enabled=device.type == "cuda")


class _ThreePartStudent(nn.Module):
    def __init__(self, feature, bottleneck, classifier):
        super().__init__()
        self.feature = feature
        self.bottleneck = bottleneck
        self.classifier = classifier

    def forward(self, images):
        return self.classifier(self.bottleneck(self.feature(images)))

    def feature_vector(self, images):
        return self.bottleneck(self.feature(images))


class AdaptationTrainer:
    def __init__(
        self,
        cfg,
        loaders,
        teacher,
        device: torch.device,
        output_dir: str | Path,
        logger,
        mode: str = "full",
        selector_stats: bool = False,
    ):
        self.cfg = cfg
        self.loaders = loaders
        self.teacher = teacher
        self.device = device
        self.output_dir = Path(output_dir)
        self.logger = logger
        self.mode = mode
        if self.mode not in AVAILABLE_MODES:
            raise ValueError(f"Unknown adaptation mode: {self.mode}")
        self.selector_stats_enabled = selector_stats or self.mode == "selector_diagnostic"
        self.is_domainnet = str(cfg.dset_name).lower() in {
            "domainnet126",
            "domainnet-126",
        }

    def _source_dir(self) -> Path:
        root = Path(
            self.cfg.get(
                "source_root",
                self.cfg.get("src_pretrained_path", "model/source"),
            )
        )
        if not root.is_absolute():
            root = Path.cwd() / root
        domain = str(self.cfg.dset_domains[int(self.cfg.s)])
        return root / self.cfg.dset_name / domain[0].upper()

    def _build_student(self) -> nn.Module:
        if self.is_domainnet:
            source_domain = str(self.cfg.dset_domains[int(self.cfg.s)])
            checkpoint = self._source_dir() / f"best_{source_domain}_2020.pth"
            self.logger.info("Loading DomainNet source model: %s", checkpoint)
            return DomainNetStudent(
                arch=self.cfg.target_arch,
                checkpoint_path=str(checkpoint),
                num_classes=int(self.cfg.class_num),
                bottleneck_dim=int(self.cfg.get("domainnet_bottleneck_dim", 256)),
            ).to(self.device)
        feature, bottleneck, classifier = load_three_part_student(
            self.cfg,
            str(self._source_dir()),
            self.device,
        )
        return _ThreePartStudent(feature, bottleneck, classifier).to(self.device)

    def _make_optimizer(self, student: nn.Module):
        vh_enabled = self.mode not in {"no_vh", "source_only"}
        for parameter in self.teacher.vision_head.parameters():
            parameter.requires_grad = vh_enabled
        if self.is_domainnet:
            groups = [{
                "params": [p for p in student.parameters() if p.requires_grad],
                "lr": float(self.cfg.target_lr),
                "name": "student",
            }]
        else:
            groups = build_param_groups(
                self.cfg,
                student.feature,
                student.bottleneck,
                student.classifier,
            )
        if vh_enabled:
            groups.append({
                "params": [
                    p for p in self.teacher.vision_head.parameters()
                    if p.requires_grad
                ],
                "lr": float(self.cfg.target_lr)
                * float(self.cfg.get("vh_lr_mult", 0.1)),
                "name": "vision_head",
            })
        return op_copy(optim.SGD(groups))

    def _effective_weights(self) -> tuple[float, float, float, float, float]:
        align = 0.0 if self.mode in {"no_align", "source_only"} else float(self.cfg.lambda1)
        pseudo = 0.0 if self.mode in {"no_pl", "source_only"} else float(self.cfg.lambda2)
        diversity = 0.0 if self.mode in {"no_div", "source_only"} else float(self.cfg.lambda3)
        kd = float(self.cfg.get("lambda_kd", 1.0))
        if self.mode in {"no_kd", "source_only"}:
            kd = 0.0
        vh = (
            0.0
            if self.mode in {"no_vh", "source_only"}
            else float(self.cfg.get("lambda_vh", 0.1))
        )
        return align, pseudo, diversity, kd, vh

    @torch.no_grad()
    def evaluate(
        self,
        student: nn.Module,
        epoch: int,
        loss_value: float,
    ) -> float:
        was_training = student.training
        student.eval()
        self.teacher.eval()
        predictions, teacher_predictions, fused_predictions, labels = [], [], [], []
        for batch in self.loaders["test"]:
            images = batch[0][0].to(self.device, non_blocking=True)
            target = torch.as_tensor(batch[1]).long()
            with _amp(self.device):
                student_logits = student(images)
                teacher_logits, _ = self.teacher(images)
            predictions.append(student_logits.float().argmax(1).cpu())
            teacher_predictions.append(teacher_logits.float().argmax(1).cpu())
            fused_predictions.append(
                (student_logits.float() + teacher_logits.float()).argmax(1).cpu()
            )
            labels.append(target.cpu())
        predictions = torch.cat(predictions)
        teacher_predictions = torch.cat(teacher_predictions)
        fused_predictions = torch.cat(fused_predictions)
        labels = torch.cat(labels)
        overall = float(predictions.eq(labels).float().mean().item() * 100.0)
        teacher_acc = float(
            teacher_predictions.eq(labels).float().mean().item() * 100.0
        )
        fused_overall = float(
            fused_predictions.eq(labels).float().mean().item() * 100.0
        )
        is_visda = str(self.cfg.dset_name).lower() == "visda"
        if is_visda:
            score, per_class = balanced_accuracy(
                predictions,
                labels,
                int(self.cfg.class_num),
            )
            fused_score, _ = balanced_accuracy(
                fused_predictions,
                labels,
                int(self.cfg.class_num),
            )
            metric_name = "MCA"
        else:
            score = overall
            fused_score = fused_overall
            _, per_class = balanced_accuracy(
                predictions,
                labels,
                int(self.cfg.class_num),
            )
            metric_name = "Acc"
        self.logger.info(
            "Task: %s, Epoch [%02d/%02d] | Student: %.2f%% (%s) | "
            "Teacher: %.2f%% | Fused: %.2f%% | Loss: %.5f",
            self.cfg.task,
            epoch,
            int(self.cfg.max_epoch),
            score,
            metric_name,
            teacher_acc,
            fused_score,
            loss_value,
        )
        if is_visda:
            self.logger.info(
                "Student per-class: %s",
                [round(value, 2) for value in per_class],
            )
        student.train(was_training)
        return score

    def _prepare_bank(self) -> tuple[DataLoader, VisualBank]:
        loader = DataLoader(
            self.loaders["target"].dataset,
            batch_size=int(self.cfg.batch_size) * 2,
            shuffle=False,
            num_workers=int(self.cfg.get("bank_num_workers", 2)),
            drop_last=False,
            pin_memory=bool(self.cfg.get("pin_memory", False)),
        )
        bank = VisualBank.build(
            self.teacher,
            loader,
            int(self.cfg.class_num),
            str(self.cfg.get("feat_type", "concat")),
            self.device,
            self.logger,
        )
        return loader, bank

    def _setup_selector_files(self):
        if not self.selector_stats_enabled:
            return None
        directory = self.output_dir / "selector_stats"
        directory.mkdir(parents=True, exist_ok=False)
        return {
            "epoch": directory / "epoch_stats.tsv",
            "quadrant": directory / "quadrant_stats.tsv",
            "agreement": directory / "agreement_stats.tsv",
            "summary": directory / "summary.json",
        }

    def _capture_state(self, student: nn.Module) -> dict:
        return {
            "student": clone_state_dict(student),
            "vision_head": clone_state_dict(self.teacher.vision_head),
        }

    def _save_checkpoint(
        self,
        student: nn.Module,
        final_acc: float,
        final_epoch: int,
    ) -> Path:
        configured = self.cfg.get("checkpoint_output")
        path = Path(configured) if configured else self.output_dir / "final_model.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self._capture_state(student)
        torch.save({
            **state,
            "final_acc": float(final_acc),
            "final_epoch": int(final_epoch),
            "config": dict(self.cfg),
        }, path)
        self.logger.info("Saved final checkpoint: %s", path.resolve())
        return path

    def _save_features(
        self,
        student: nn.Module,
        source_state: dict[str, torch.Tensor],
        initial_features: dict,
        final_acc: float,
        final_epoch: int,
    ) -> Path:
        final_state = self._capture_state(student)
        adapted_student, labels, indices = extract_student_features(
            student,
            self.loaders["test"],
            self.device,
        )
        adapted_teacher, teacher_labels, teacher_indices = extract_teacher_features(
            self.teacher,
            self.loaders["test"],
            self.device,
        )
        student.load_state_dict(source_state)
        source_student, source_labels, source_indices = extract_student_features(
            student,
            self.loaders["test"],
            self.device,
        )
        if not (
            torch.equal(initial_features["labels"], labels)
            and torch.equal(initial_features["indices"], indices)
            and torch.equal(teacher_labels, labels)
            and torch.equal(teacher_indices, indices)
            and torch.equal(source_labels, labels)
            and torch.equal(source_indices, indices)
        ):
            raise RuntimeError("t-SNE feature arrays are not sample-aligned")
        path = save_feature_archive(
            self.cfg.feature_archive,
            {
                "source_student_features": source_student,
                "dinotxt_features": initial_features["teacher"],
                "avid_student_features": adapted_student,
                "avid_dinotxt_features": adapted_teacher,
                "labels": labels,
                "indices": indices,
                "classnames": np.asarray(self.cfg.classnames),
                "final_acc": np.asarray(final_acc, dtype=np.float32),
                "final_epoch": np.asarray(final_epoch, dtype=np.int32),
            },
        )
        student.load_state_dict(final_state["student"])
        self.teacher.vision_head.load_state_dict(final_state["vision_head"])
        self.logger.info("Saved aligned t-SNE features: %s", path.resolve())
        return path

    def run(self) -> float:
        align_w, pl_w, div_w, kd_w, vh_w = self._effective_weights()
        self.logger.info(
            "Mode=%s | weights align=%.4f pl=%.4f div=%.4f kd=%.4f vh=%.4f",
            self.mode,
            align_w,
            pl_w,
            div_w,
            kd_w,
            vh_w,
        )
        student = self._build_student()
        optimizer = self._make_optimizer(student)
        scaler = GradScaler("cuda", enabled=self.device.type == "cuda")
        steps_per_epoch = len(self.loaders["target"])
        if steps_per_epoch <= 0:
            raise RuntimeError("Target loader has no complete batches")
        schedule_steps = int(self.cfg.max_epoch) * steps_per_epoch
        total_steps = schedule_steps
        if self.cfg.get("max_steps") is not None:
            total_steps = min(schedule_steps, int(self.cfg.max_steps))
        if total_steps <= 0:
            raise ValueError("max_steps must be positive")

        feature_archive = self.cfg.get("feature_archive")
        save_checkpoint = bool(self.cfg.get("save_checkpoint", False))
        initial_features = None
        source_state = clone_state_dict(student) if feature_archive else None
        final_score = self.evaluate(student, 0, 0.0)
        final_epoch = 0
        if feature_archive:
            # Feature archiving is a reporting side effect.  Its extra loader
            # iterator must not change the subsequent training RNG stream.
            with preserve_rng_state():
                teacher_features, labels, indices = extract_teacher_features(
                    self.teacher,
                    self.loaders["test"],
                    self.device,
                )
            initial_features = {
                "teacher": teacher_features,
                "labels": labels,
                "indices": indices,
            }
        if self.mode == "source_only":
            if feature_archive:
                source_features, source_labels, source_indices = extract_student_features(
                    student,
                    self.loaders["test"],
                    self.device,
                )
                if not (
                    torch.equal(source_labels, initial_features["labels"])
                    and torch.equal(source_indices, initial_features["indices"])
                ):
                    raise RuntimeError("Source and DINOv3-Txt samples are not aligned")
                save_feature_archive(
                    feature_archive,
                    {
                        "source_student_features": source_features,
                        "dinotxt_features": initial_features["teacher"],
                        "labels": initial_features["labels"],
                        "indices": initial_features["indices"],
                        "classnames": np.asarray(self.cfg.classnames),
                        "final_acc": np.asarray(final_score, dtype=np.float32),
                        "final_epoch": np.asarray(final_epoch, dtype=np.int32),
                    },
                )
            if save_checkpoint:
                self._save_checkpoint(student, final_score, final_epoch)
            self.logger.info(
                "Task: %s Finished | Final Acc: %.2f%%",
                self.cfg.task,
                final_score,
            )
            return final_score

        # Build the bank consistently across ablations (even when lambda_kd == 0)
        # so that data-loader RNG state stays aligned across runs.
        _, bank = self._prepare_bank()
        selector_files = self._setup_selector_files()
        epoch_rows = []
        iterator = iter(self.loaders["target"])
        selector_epoch = None
        last_stats = None
        ce = nn.CrossEntropyLoss()

        for step in range(total_steps):
            if step % steps_per_epoch == 0:
                iterator = iter(self.loaders["target"])
                selector_epoch = SelectorEpochStats() if selector_files else None
                epoch = step // steps_per_epoch + 1

            (images, _), labels, indices = next(iterator)
            images = images.to(self.device, non_blocking=True)
            labels = torch.as_tensor(labels, device=self.device).long()
            lr_scheduler(optimizer, step, schedule_steps)
            optimizer.zero_grad(set_to_none=True)
            with _amp(self.device):
                student_logits = student(images)
            teacher_logits, _ = self.teacher(images)

            with torch.no_grad():
                positions = torch.tensor(
                    [
                        bank.index_to_position[int(index)]
                        for index in indices.tolist()
                    ],
                    device=self.device,
                )
                query = bank.features[positions]
                visual_distribution = bank.distribution(
                    query,
                    indices,
                    int(self.cfg.class_num),
                    int(self.cfg.get("knn_k", 20)),
                )

            with _amp(self.device):
                main_loss, details = consensus_loss(
                    student_logits,
                    teacher_logits,
                    align_w,
                    pl_w,
                    div_w,
                )
                kd_vector = neighbor_kl(student_logits, visual_distribution)
                student_probability = details["student_prob"]
                kd_update = student_probability.detach() - visual_distribution
                main_update = torch.autograd.grad(
                    main_loss,
                    student_logits,
                    retain_graph=True,
                    create_graph=False,
                )[0].detach()
                cosine, agreement = update_cosine_gate(main_update, kd_update)
                gate = select_gate(self.mode, agreement)
                kd_loss, denominator = reduce_loss(kd_vector, gate)
                total_loss = main_loss + kd_w * kd_loss

                if vh_w > 0:
                    confidence, pseudo = details["fused_logits"].softmax(1).max(1)
                    keep = confidence > float(
                        self.cfg.get("vh_conf_threshold", 0.8)
                    )
                    if int(keep.sum().item()) > 1:
                        vh_logits = self.teacher.train_logits(images[keep])
                        total_loss = total_loss + vh_w * ce(vh_logits, pseudo[keep])

            if selector_epoch is not None:
                selector_epoch.update(
                    cosine,
                    gate,
                    agreement,
                    kd_vector,
                    main_update,
                    kd_update,
                    float(denominator.detach().item()),
                    kd_w,
                    kd_loss,
                    details["fused_logits"],
                    visual_distribution,
                    student_logits,
                    labels,
                )
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                last_stats = (
                    float(gate.mean().item()),
                    float(agreement.mean().item()),
                    float(cosine.mean().item()),
                    float(visual_distribution.max(dim=1).values.mean().item()),
                    float(teacher_logits.softmax(dim=1).max(dim=1).values.mean().item()),
                    float(student_logits.softmax(dim=1).max(dim=1).values.mean().item()),
                )

            if (step + 1) % steps_per_epoch == 0 or step + 1 == total_steps:
                epoch = step // steps_per_epoch + 1
                score = self.evaluate(
                    student,
                    epoch,
                    float(total_loss.detach().item()),
                )
                final_score = score
                final_epoch = epoch
                if last_stats is not None:
                    self.logger.info(
                        "Gate stats | active=%.4f agreement=%.4f cosine=%.4f "
                        "neighbor_conf=%.4f teacher_conf=%.4f student_conf=%.4f",
                        *last_stats,
                    )
                if selector_epoch is not None:
                    epoch_row, quadrant_rows = selector_epoch.rows(self.cfg, epoch)
                    epoch_rows.append(epoch_row)
                    append_tsv(selector_files["epoch"], EPOCH_FIELDS, epoch_row)
                    append_tsv(
                        selector_files["quadrant"],
                        QUADRANT_FIELDS,
                        quadrant_rows,
                    )
                    append_tsv(
                        selector_files["agreement"],
                        AGREEMENT_FIELDS,
                        selector_epoch.agreement_rows(self.cfg, epoch),
                    )
                    self.logger.info(
                        "Selector stats | retention=%.2f%% precision=%.4f "
                        "helpful_recall=%.4f harmful_rejection=%.4f auc=%.4f",
                        epoch_row["retention_pct"],
                        epoch_row["selector_precision"],
                        epoch_row["helpful_recall"],
                        epoch_row["harmful_rejection"],
                        epoch_row["helpful_vs_harmful_auc"],
                    )

        if selector_files:
            selector_files["summary"].write_text(
                json.dumps({
                    "dataset": self.cfg.dset_name,
                    "task": self.cfg.task,
                    "seed": self.cfg.seed,
                    "mode": self.mode,
                    "prompt": "a photo of a {}.",
                    "lambda_kd": kd_w,
                    "normalization": "batch_size",
                    "schedule": "none",
                    "epoch_stats": epoch_rows,
                }, indent=2)
                + "\n",
                encoding="utf-8",
            )
            self.logger.info(
                "Saved selector summary: %s",
                selector_files["summary"].resolve(),
            )
        if save_checkpoint:
            self._save_checkpoint(student, final_score, final_epoch)
        if feature_archive:
            self._save_features(
                student,
                source_state,
                initial_features,
                final_score,
                final_epoch,
            )
        self.logger.info(
            "Task: %s Finished | Final Acc: %.2f%%",
            self.cfg.task,
            final_score,
        )
        return final_score
