"""
Train EfficientNet-B0 on the leakage-free processed MedBin dataset
(ml_training/processed_dataset/{train,valid,test}) and save the best
validation checkpoint and model metadata under backend/models/.

Supports:
  - mode='baseline': standard unweighted head + upper-block baseline on clean features.
  - mode='improved': two-stage accuracy-focused training:
      Stage 1: Multi-view augmented feature caching through features[:7] + fast
               training of deep blocks features[7:] + classifier with smoothed
               class-balanced weights and label smoothing.
      Stage 2: Live pixel-level fine-tuning across features[5:] + classifier
               with differential learning rates, CosineAnnealingLR, gradient
               clipping, and early stopping on validation loss.
"""

import argparse
import ctypes
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import ImageFolder

from ml_training.calibration.temperature_scaling import compute_brier_score, compute_ece
from ml_training.dataset_loader import compute_class_weights, create_dataloaders
from ml_training.evaluation.metrics import compute_closed_set_metrics
from ml_training.model import build_efficientnet_b0
from ml_training.preprocessing.transforms import get_eval_transforms


def _collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def _save_training_curves(history: list[dict], out_path: Path, title_suffix: str) -> None:
    epochs = list(range(1, len(history) + 1))
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train Loss", marker="o", linewidth=1.8)
    axes[0].plot(epochs, val_loss, label="Valid Loss", marker="s", linewidth=1.8)
    axes[0].set_title(f"EfficientNet-B0 Loss Curve ({title_suffix})")
    axes[0].set_xlabel("Step / Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epochs, train_acc, label="Train Accuracy", marker="o", linewidth=1.8)
    axes[1].plot(epochs, val_acc, label="Valid Accuracy", marker="s", linewidth=1.8)
    axes[1].set_title(f"EfficientNet-B0 Accuracy Curve ({title_suffix})")
    axes[1].set_xlabel("Step / Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _extract_stem_features(
    stem: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_views: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    stem.eval()
    feats_list = []
    labels_list = []
    with torch.no_grad():
        for view_idx in range(num_views):
            t0 = time.time()
            view_feats = []
            view_labels = []
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                out = stem(images).cpu()
                view_feats.append(out)
                view_labels.append(labels)
            feats_list.append(torch.cat(view_feats, dim=0))
            labels_list.append(torch.cat(view_labels, dim=0))
            print(
                f"  Extracted stem view {view_idx + 1}/{num_views} "
                f"({len(labels_list[-1])} samples in {time.time() - t0:.1f}s)"
            )
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


def _set_low_power_cpu_mode(max_threads: int) -> None:
    """Cap PyTorch CPU threads and lower Windows process priority to keep CPU load cool."""
    torch.set_num_threads(max(1, max_threads))
    if os.name == "nt":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def train_efficientnet_model(args) -> dict:
    if not torch.cuda.is_available():
        _set_low_power_cpu_mode(args.cpu_threads)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = create_dataloaders(
        config_path=args.config,
        batch_size=args.batch_size,
        input_size=args.input_size,
    )
    class_names = data["class_names"]
    class_to_waste = data["class_to_waste_group"]
    train_ds = data["datasets"]["train"]
    valid_ds = data["datasets"]["valid"]
    train_loader = data["loaders"]["train"]
    valid_loader = data["loaders"]["valid"]

    # Deterministic clean train loader for Stage 1 clean feature pass
    clean_train_ds = ImageFolder(
        str(Path(data["config"]["processed_dataset_path"]) / "train"),
        transform=get_eval_transforms(args.input_size),
    )
    clean_train_loader = DataLoader(
        clean_train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    effective_batch_size = args.batch_size
    if use_amp:
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if total_vram_gb <= 4.5 and effective_batch_size > 24:
            effective_batch_size = 24
            print(
                f"Detected {total_vram_gb:.2f} GB GPU VRAM: capping live batch_size to "
                f"{effective_batch_size} with AMP to prevent CUDA OOM.",
                flush=True,
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=effective_batch_size,
                shuffle=True,
                num_workers=train_loader.num_workers,
                pin_memory=True,
            )
            valid_loader = DataLoader(
                valid_ds,
                batch_size=effective_batch_size,
                shuffle=False,
                num_workers=valid_loader.num_workers,
                pin_memory=True,
            )

    print(
        f"Training mode={args.mode} | device={device} | threads={torch.get_num_threads()} | "
        f"classes={len(class_names)} | train={len(train_ds)} | valid={len(valid_ds)} | "
        f"batch_size={effective_batch_size}",
        flush=True,
    )

    model = build_efficientnet_b0(
        num_classes=len(class_names),
        dropout_p=args.dropout_p,
        pretrained=not args.no_pretrained and not args.resume,
    ).to(device)

    resumed_bundle = None
    if args.resume:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resumed_bundle = torch.load(resume_path, map_location=device, weights_only=False)
        if resumed_bundle.get("class_names") != class_names:
            raise ValueError("Resume checkpoint class_names do not match dataset_config.json.")
        model.load_state_dict(resumed_bundle["state_dict"])
        print(f"Resumed weights from checkpoint: {resume_path}", flush=True)

    if args.mode == "baseline":
        criterion = nn.CrossEntropyLoss()
        label_smoothing_eval = nn.CrossEntropyLoss()
        num_aug_views = 0
        stage1_epochs = args.stage1_epochs
        stage2_epochs = 0
        head_lr = 1e-3
        upper_lr = 3e-4
    else:
        class_weights = compute_class_weights(train_ds, device, power=0.5)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        label_smoothing_eval = nn.CrossEntropyLoss()
        num_aug_views = args.aug_views
        stage1_epochs = args.stage1_epochs
        stage2_epochs = args.epochs
        head_lr = args.head_lr
        upper_lr = args.backbone_lr

    # =========================================================================
    # STAGE 1: Train deep semantic blocks features[7:] + avgpool + classifier
    # =========================================================================
    if resumed_bundle is not None:
        stage1_epochs = 0
        history = list(resumed_bundle.get("training_history", []))
        resumed_val = resumed_bundle.get("validation_metrics", {})
        best_val_loss = float(resumed_val.get("best_val_loss", float("inf")))
        best_val_acc = float(resumed_val.get("val_accuracy", 0.0))
        best_step = int(resumed_val.get("best_step", len(history)))
        best_state = {k: v.cpu() for k, v in model.state_dict().items()}
    else:
        cache_path = Path(data["config"]["processed_dataset_path"]) / (
            f"_stem_cache_{args.mode}_aug{num_aug_views}_s{args.input_size}.pt"
        )
        if cache_path.is_file() and not args.no_cache:
            print(f"Stage 1: Loading cached features[:7] from {cache_path}...", flush=True)
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            train_feats = cached["train_feats"]
            train_targets = cached["train_targets"]
            val_feats = cached["val_feats"]
            val_targets = cached["val_targets"]
        else:
            print("Stage 1: Extracting frozen features[:7] representations...", flush=True)
            stem = model.features[:7]
            clean_feats, clean_labels = _extract_stem_features(stem, clean_train_loader, device, num_views=1)
            if num_aug_views > 0:
                aug_feats, aug_labels = _extract_stem_features(
                    stem, train_loader, device, num_views=num_aug_views
                )
                train_feats = torch.cat([clean_feats, aug_feats], dim=0)
                train_targets = torch.cat([clean_labels, aug_labels], dim=0)
            else:
                train_feats = clean_feats
                train_targets = clean_labels

            val_feats, val_targets = _extract_stem_features(stem, valid_loader, device, num_views=1)
            torch.save(
                {
                    "train_feats": train_feats,
                    "train_targets": train_targets,
                    "val_feats": val_feats,
                    "val_targets": val_targets,
                },
                cache_path,
            )

        feat_train_loader = DataLoader(
            TensorDataset(train_feats, train_targets),
            batch_size=args.stage1_batch_size,
            shuffle=True,
        )
        feat_val_loader = DataLoader(
            TensorDataset(val_feats, val_targets),
            batch_size=args.stage1_batch_size,
            shuffle=False,
        )

        top_head = nn.Sequential(
            model.features[7:],
            model.avgpool,
            nn.Flatten(1),
            model.classifier,
        ).to(device)

        opt_s1 = torch.optim.AdamW(
            [
                {"params": model.features[7:].parameters(), "lr": upper_lr},
                {"params": model.classifier.parameters(), "lr": head_lr},
            ],
            weight_decay=args.weight_decay,
        )
        sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=max(stage1_epochs, 1))

        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_step = 0
        best_state = None
        patience_counter = 0
        history = []

        for epoch in range(1, stage1_epochs + 1):
            t0 = time.time()
            top_head.train()
            tr_loss = 0.0
            tr_correct = 0

            for f_batch, y_batch in feat_train_loader:
                f_batch = f_batch.to(device)
                y_batch = y_batch.to(device)
                opt_s1.zero_grad(set_to_none=True)
                logits = top_head(f_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(top_head.parameters(), max_norm=1.0)
                opt_s1.step()

                tr_loss += loss.item() * f_batch.size(0)
                tr_correct += (logits.argmax(dim=1) == y_batch).sum().item()

            sched_s1.step()
            tr_loss /= max(len(train_feats), 1)
            tr_acc = tr_correct / max(len(train_feats), 1)

            top_head.eval()
            v_loss = 0.0
            v_correct = 0
            with torch.no_grad():
                for f_batch, y_batch in feat_val_loader:
                    f_batch = f_batch.to(device)
                    y_batch = y_batch.to(device)
                    logits = top_head(f_batch)
                    loss = label_smoothing_eval(logits, y_batch)
                    v_loss += loss.item() * f_batch.size(0)
                    v_correct += (logits.argmax(dim=1) == y_batch).sum().item()

            v_loss /= max(len(val_feats), 1)
            v_acc = v_correct / max(len(val_feats), 1)
            elapsed = time.time() - t0

            history.append(
                {
                    "stage": 1,
                    "epoch": epoch,
                    "train_loss": round(float(tr_loss), 5),
                    "train_acc": round(float(tr_acc), 5),
                    "val_loss": round(float(v_loss), 5),
                    "val_acc": round(float(v_acc), 5),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"[Stage 1] Epoch {epoch:02d}/{stage1_epochs} ({elapsed:.1f}s) | "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={v_loss:.4f} val_acc={v_acc:.4f}"
            )

            if v_acc > best_val_acc or (v_acc == best_val_acc and v_loss < best_val_loss):
                best_val_loss = v_loss
                best_val_acc = v_acc
                best_step = len(history)
                patience_counter = 0
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"[Stage 1] Early stopping at epoch {epoch}.", flush=True)
                    break

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # =========================================================================
    # STAGE 2: Live pixel-level fine-tuning across features[5:] + classifier
    # =========================================================================
    if stage2_epochs > 0:
        print(
            f"Stage 2: Live pixel fine-tuning across features[{args.unfreeze_from}:] + classifier..."
        )
        for idx, block in enumerate(model.features):
            req_grad = idx >= args.unfreeze_from
            for param in block.parameters():
                param.requires_grad = req_grad

        trainable_backbone = [
            p for p in model.features[args.unfreeze_from :].parameters() if p.requires_grad
        ]
        opt_s2 = torch.optim.AdamW(
            [
                {"params": trainable_backbone, "lr": args.stage2_backbone_lr},
                {"params": model.classifier.parameters(), "lr": args.stage2_head_lr},
            ],
            weight_decay=args.weight_decay,
        )
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s2, T_max=max(stage2_epochs, 1)
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        patience_counter = 0

        for epoch in range(1, stage2_epochs + 1):
            t0 = time.time()
            # Keep frozen early BatchNorm blocks in eval mode
            model.train()
            for idx in range(args.unfreeze_from):
                model.features[idx].eval()

            tr_loss = 0.0
            tr_correct = 0
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                opt_s2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_s2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt_s2)
                scaler.update()

                tr_loss += loss.item() * images.size(0)
                tr_correct += (logits.argmax(dim=1) == labels).sum().item()

            sched_s2.step()
            tr_loss /= max(len(train_ds), 1)
            tr_acc = tr_correct / max(len(train_ds), 1)

            model.eval()
            v_loss = 0.0
            v_correct = 0
            with torch.no_grad():
                for images, labels in valid_loader:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    logits = model(images)
                    loss = label_smoothing_eval(logits, labels)
                    v_loss += loss.item() * images.size(0)
                    v_correct += (logits.argmax(dim=1) == labels).sum().item()

            v_loss /= max(len(valid_ds), 1)
            v_acc = v_correct / max(len(valid_ds), 1)
            elapsed = time.time() - t0

            history.append(
                {
                    "stage": 2,
                    "epoch": epoch,
                    "train_loss": round(float(tr_loss), 5),
                    "train_acc": round(float(tr_acc), 5),
                    "val_loss": round(float(v_loss), 5),
                    "val_acc": round(float(v_acc), 5),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"[Stage 2] Epoch {epoch:02d}/{stage2_epochs} ({elapsed:.1f}s) | "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={v_loss:.4f} val_acc={v_acc:.4f}"
            )

            if v_acc > best_val_acc or (v_acc == best_val_acc and v_loss < best_val_loss):
                best_val_loss = v_loss
                best_val_acc = v_acc
                best_step = len(history)
                patience_counter = 0
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= 3:
                    print(f"[Stage 2] Early stopping at epoch {epoch}.", flush=True)
                    break

    if best_state is None:
        raise RuntimeError("Training completed without saving a valid checkpoint.")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_logits, val_labels = _collect_predictions(model, valid_loader, device)
    val_probs = F.softmax(val_logits, dim=1).numpy()
    val_labels_np = val_labels.numpy()

    closed_val = compute_closed_set_metrics(val_labels_np, val_probs, class_names)
    val_summary = {
        "best_step": best_step,
        "best_val_loss": float(best_val_loss),
        "val_accuracy": closed_val["accuracy"],
        "val_balanced_accuracy": closed_val["balanced_accuracy"],
        "val_macro_f1": closed_val["macro_f1"],
        "val_macro_precision": closed_val["macro_precision"],
        "val_macro_recall": closed_val["macro_recall"],
        "val_ece_uncalibrated": compute_ece(val_probs, val_labels_np),
        "val_brier_uncalibrated": compute_brier_score(val_probs, val_labels_np),
    }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / args.checkpoint_name

    trained_at = datetime.now(timezone.utc).isoformat()
    model_version = f"efficientnet_b0_{args.mode}_v1"

    bundle = {
        "architecture": "EfficientNet-B0",
        "model_version": model_version,
        "mode": args.mode,
        "trained_at": trained_at,
        "input_size": args.input_size,
        "normalization": data["normalization"],
        "dropout_p": args.dropout_p,
        "mc_passes": args.mc_passes,
        "class_names": class_names,
        "class_to_waste_group": class_to_waste,
        "validation_metrics": val_summary,
        "training_history": history,
        "calibration": None,
        "ood_params": None,
        "state_dict": best_state,
    }
    torch.save(bundle, checkpoint_path)

    if args.checkpoint_name == "efficientnet_b0_medbin.pth":
        config_json = {k: v for k, v in bundle.items() if k != "state_dict"}
        (output_dir / "model_config.json").write_text(
            json.dumps(config_json, indent=2), encoding="utf-8"
        )

    reports_dir = Path(args.reports_dir).resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"training_history_{args.mode}.json").write_text(
        json.dumps({"validation_metrics": val_summary, "history": history}, indent=2),
        encoding="utf-8",
    )
    _save_training_curves(
        history,
        reports_dir / f"training_curves_{args.mode}.png",
        title_suffix=args.mode,
    )

    print(f"Saved checkpoint: {checkpoint_path}")
    print("Validation summary:", json.dumps(val_summary, indent=2))
    return val_summary


def main():
    parser = argparse.ArgumentParser(description="Train SAFE-SORT EfficientNet-B0 classifier.")
    parser.add_argument("--config", default="ml_training/dataset_config.json")
    parser.add_argument("--output-dir", default="backend/models")
    parser.add_argument("--reports-dir", default="ml_training/reports")
    parser.add_argument("--checkpoint-name", default="efficientnet_b0_medbin.pth")
    parser.add_argument("--mode", choices=["baseline", "improved"], default="improved")
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=2, help="Stage 2 live fine-tuning epochs.")
    parser.add_argument("--aug-views", type=int, default=1, help="Augmented feature views for Stage 1.")
    parser.add_argument("--stage1-batch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=4, help="Max CPU threads to keep CPU load low.")
    parser.add_argument("--no-cache", action="store_true", help="Disable Stage 1 feature cache.")
    parser.add_argument("--resume", default=None, help="Path to an existing checkpoint to resume Stage 2 fine-tuning.")
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--dropout-p", type=float, default=0.35)
    parser.add_argument("--backbone-lr", type=float, default=2.5e-4)
    parser.add_argument("--head-lr", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--unfreeze-from", type=int, default=6)
    parser.add_argument("--stage2-backbone-lr", type=float, default=6e-5)
    parser.add_argument("--stage2-head-lr", type=float, default=1.5e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--mc-passes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    train_efficientnet_model(args)


if __name__ == "__main__":
    main()
