#!/usr/bin/env python3
"""Train a radar-to-LiDAR occupancy model with a configurable radar FOV mask.

Radar PCDs must already be transformed into the LiDAR/grid coordinate frame.
The supplied radar-to-grid transform is used to express the FOV in that frame.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_radar_enhancer import (
    GridSpec,
    VoxelNet,
    make_sample,
    pair_scans,
    read_transform,
    read_pcd,
    voxelize_radar,
    write_pcd,
)


def make_fov_mask(spec: GridSpec, radar_to_grid: np.ndarray,
                  max_range: float, horizontal_fov: float,
                  vertical_fov: float) -> np.ndarray:
    """Return a grid-center mask using range and angles in the radar frame."""
    iz, iy, ix = np.indices(spec.shape, dtype=np.float32)
    grid_xyz = np.column_stack((
        (spec.x_min + (ix.ravel() + 0.5) * spec.resolution),
        (spec.y_min + (iy.ravel() + 0.5) * spec.resolution),
        (spec.z_min + (iz.ravel() + 0.5) * spec.resolution),
    ))
    # Row-vector form of inverse(p_grid = R @ p_radar + t).
    radar_xyz = (grid_xyz - radar_to_grid[:3, 3]) @ radar_to_grid[:3, :3]
    planar = np.hypot(radar_xyz[:, 0], radar_xyz[:, 1])
    distance = np.hypot(planar, radar_xyz[:, 2])
    azimuth = np.degrees(np.arctan2(radar_xyz[:, 1], radar_xyz[:, 0]))
    elevation = np.degrees(np.arctan2(radar_xyz[:, 2], planar))
    mask = ((distance <= max_range) &
            (np.abs(azimuth) <= horizontal_fov / 2.0) &
            (np.abs(elevation) <= vertical_fov / 2.0))
    return mask.reshape(spec.shape)


def collect_sequence_pairs(
    dataset_root: Path,
    train_sequences: list[str],
    val_sequences: list[str],
    max_delta_ms: float,
):
    """Pair radar/LiDAR scans independently within each sequence."""

    if not train_sequences or not val_sequences:
        raise ValueError(
            "Specify at least one training and one validation sequence."
        )

    overlap = set(train_sequences) & set(val_sequences)
    if overlap:
        raise ValueError(
            f"Training and validation sequences overlap: {overlap}"
        )

    def collect(names, split_name):
        pairs = []

        for sequence in names:
            sequence_dir = dataset_root / sequence
            lidar_dir = sequence_dir / "lidar"
            radar_dir = sequence_dir / "radar"

            if not lidar_dir.is_dir() or not radar_dir.is_dir():
                raise ValueError(
                    f"Missing lidar/ or radar/ directory in {sequence_dir}"
                )

            sequence_pairs = pair_scans(
                lidar_dir,
                radar_dir,
                max_delta_ms,
            )

            print(
                f"{split_name}: {sequence}: "
                f"{len(sequence_pairs)} matched pairs"
            )

            pairs.extend(sequence_pairs)

        if not pairs:
            raise ValueError(f"No matched pairs for {split_name}.")

        return pairs

    train_pairs = collect(train_sequences, "Training")
    val_pairs = collect(val_sequences, "Validation")

    return train_pairs, val_pairs


def masked_occupancy_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    dice_weight: float = 0.2,
) -> torch.Tensor:

    valid_logits = logits[:, :, mask]
    valid_target = target[:, :, mask]

    positives = valid_target.sum().clamp(min=1.0)
    negatives = valid_target.numel() - positives

    pos_weight = (negatives / positives * 0.08).clamp(1.0, 30.0)

    bce = F.binary_cross_entropy_with_logits(
        valid_logits,
        valid_target,
        pos_weight=pos_weight,
    )

    probabilities = torch.sigmoid(valid_logits)

    intersection = (probabilities * valid_target).sum()

    dice = (
        2.0 * intersection + 1.0
    ) / (
        probabilities.sum() + valid_target.sum() + 1.0
    )

    dice_loss = 1.0 - dice

    return bce + dice_weight * dice_loss


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    spec: GridSpec,
    fov: dict,
    radar_to_grid: np.ndarray,
    epoch: int,
    optimizer=None,
    scheduler=None,
    best_val_iou=None,
    shuffle_generator=None,
    threshold=0.55,
):
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "student": model.state_dict(),
        "grid": asdict(spec),
        "fov": fov,
        "radar_to_grid": radar_to_grid.tolist(),
        "epoch": epoch,
        "best_val_iou": best_val_iou,
        "threshold": threshold,
        "torch_rng_state": torch.get_rng_state(),
    }

    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()

    if shuffle_generator is not None:
        payload["shuffle_rng_state"] = shuffle_generator.get_state()

    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    temporary = path.with_suffix(path.suffix + ".tmp")

    torch.save(payload, temporary)
    temporary.replace(path)


def refine_points(xyz: np.ndarray, probability: np.ndarray, mask: np.ndarray,
                  spec: GridSpec, min_probability: float,
                  max_move_m: float) -> np.ndarray:
    """Keep points near likely occupied voxels and snap them to their centers."""
    if len(xyz) == 0:
        return xyz
    radius = int(np.ceil(max_move_m / spec.resolution))
    zdim, ydim, xdim = spec.shape
    kept = []
    for point in xyz:
        ix = int(np.floor((point[0] - spec.x_min) / spec.resolution))
        iy = int(np.floor((point[1] - spec.y_min) / spec.resolution))
        iz = int(np.floor((point[2] - spec.z_min) / spec.resolution))
        if not (0 <= ix < xdim and 0 <= iy < ydim and 0 <= iz < zdim):
            continue
        x0, x1 = max(0, ix-radius), min(xdim, ix+radius+1)
        y0, y1 = max(0, iy-radius), min(ydim, iy+radius+1)
        z0, z1 = max(0, iz-radius), min(zdim, iz+radius+1)
        local_mask = mask[z0:z1, y0:y1, x0:x1]
        local_prob = probability[z0:z1, y0:y1, x0:x1]
        candidates = np.argwhere(local_mask & (local_prob >= min_probability))
        if len(candidates) == 0:
            continue
        candidates += np.array([z0, y0, x0])
        centers = np.column_stack((
            spec.x_min + (candidates[:, 2] + 0.5) * spec.resolution,
            spec.y_min + (candidates[:, 1] + 0.5) * spec.resolution,
            spec.z_min + (candidates[:, 0] + 0.5) * spec.resolution,
        ))
        distances = np.linalg.norm(centers - point, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= max_move_m:
            kept.append(centers[nearest])
    return np.asarray(kept, dtype=np.float32).reshape(-1, 3)


@torch.no_grad()
def enhance_directory(model, radar_dir: Path, output_dir: Path, spec: GridSpec,
                      mask: np.ndarray, device: torch.device, threshold: float,
                      max_points: int, refine_existing: bool,
                      refine_threshold: float, max_move_m: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    paths = sorted(radar_dir.glob("*.pcd"), key=lambda p: float(p.stem))
    if not paths:
        raise ValueError(f"No PCD files found in {radar_dir}")
    for i, path in enumerate(paths, 1):
        fields = read_pcd(path)
        radar_grid, radar_xyz = voxelize_radar(fields, None, spec)
        x = torch.from_numpy(radar_grid[None]).to(device)
        logits, _ = model(x)
        probs = torch.sigmoid(logits[0, 0]).cpu().numpy()
        probs[~mask] = 0.0
        iz, iy, ix = np.where((probs >= threshold) & mask)
        predicted_xyz = np.column_stack((
            spec.x_min + (ix + 0.5) * spec.resolution,
            spec.y_min + (iy + 0.5) * spec.resolution,
            spec.z_min + (iz + 0.5) * spec.resolution,
        )).astype(np.float32)
        predicted_conf = probs[iz, iy, ix].astype(np.float32)
        if max_points and len(predicted_xyz) > max_points:
            keep = np.argpartition(predicted_conf, -max_points)[-max_points:]
            predicted_xyz, predicted_conf = predicted_xyz[keep], predicted_conf[keep]
        measured = radar_xyz
        if refine_existing:
            measured = refine_points(radar_xyz, probs, mask, spec,
                                     refine_threshold, max_move_m)
        combined = np.vstack((measured, predicted_xyz))
        confidence = np.concatenate((np.ones(len(measured), np.float32), predicted_conf))
        write_pcd(output_dir / path.name, combined, confidence)
        print(f"[{i}/{len(paths)}] {path.name}: {len(measured)} measured/refined + "
              f"{len(predicted_xyz)} generated", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    
    parser.add_argument("--lidar-dir", type=Path,
                        help="LiDAR PCDs for single-sequence training")
    parser.add_argument("--radar-dir", type=Path,
                        help="Radar PCDs for inference or single-sequence training")

    parser.add_argument("--dataset-root", type=Path, default=None,
                        help="Root directory containing the recording sequences")

    parser.add_argument("--train-sequences", nargs="+", default=None,
                        help="Sequence folder names used for training")

    parser.add_argument("--val-sequences", nargs="+", default=None,
                        help="Sequence folder names used for validation")

    parser.add_argument("--radar-to-grid-transform", type=Path,
                        help="Radar-native to LiDAR transform, used to orient the FOV")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/radar_fov.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/radar_fov_enhanced"))
    parser.add_argument("--inference-only", action="store_true",
                        help="Load the latest checkpoint and enhance scans")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--max-delta-ms", type=float, default=80.0)
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument("--fov-max-range-m", type=float,
                        help="Maximum radar range; required when training")
    parser.add_argument("--fov-horizontal-deg", type=float,
                        help="Full horizontal FOV angle; required when training")
    parser.add_argument("--fov-vertical-deg", type=float,
                        help="Full vertical FOV angle; required when training")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--max-predicted-points", type=int, default=30000)
    parser.add_argument("--refine-existing", action="store_true",
                        help="Optionally remove unsupported measured points and snap nearby ones")
    parser.add_argument("--refine-threshold", type=float, default=0.35)
    parser.add_argument("--max-move-m", type=float, default=0.75)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--last-checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dice-weight", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--scheduler-patience", type=int, default=3)
    parser.add_argument("--min-improvement", type=float, default=1e-4)

    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Disable training sample shuffling",
    )

    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Do not generate enhanced point clouds after training",
    )
    args = parser.parse_args()
    
    if args.inference_only:
        if args.radar_dir is None:
            parser.error("--inference-only requires --radar-dir")

    else:
        if args.radar_to_grid_transform is None:
            parser.error("Training requires --radar-to-grid-transform")

        if any(v is None for v in (
            args.fov_max_range_m,
            args.fov_horizontal_deg,
            args.fov_vertical_deg,
        )):
            parser.error("Training requires all three --fov-* settings")

        if args.dataset_root is not None:
            if args.lidar_dir is not None:
                parser.error("Do not combine --dataset-root with --lidar-dir")

            if not args.train_sequences or not args.val_sequences:
                parser.error(
                    "--dataset-root requires --train-sequences "
                    "and --val-sequences"
                )

            if args.radar_dir is None and not args.skip_inference:
                parser.error(
                    "Provide --radar-dir for post-training inference "
                    "or use --skip-inference"
                )

        else:
            if args.lidar_dir is None or args.radar_dir is None:
                parser.error(
                    "Single-sequence training requires --lidar-dir "
                    "and --radar-dir"
                )

            if args.train_sequences or args.val_sequences:
                parser.error(
                    "--train-sequences/--val-sequences require --dataset-root"
                )

    if args.epochs < 1 or args.learning_rate <= 0 or args.resolution <= 0:
        parser.error("epochs, learning rate, and resolution must be positive")
    if not 0 < args.validation_fraction < 0.5 or args.max_delta_ms < 0:
        parser.error("invalid validation fraction or max-delta-ms")
    if not 0 < args.threshold < 1 or not 0 < args.refine_threshold < 1:
        parser.error("probability thresholds must be in (0,1)")
    if args.max_predicted_points < 0 or args.max_move_m < 0:
        parser.error("point limits must be nonnegative")
    if not args.inference_only and (args.fov_max_range_m <= 0 or
                                    not 0 < args.fov_horizontal_deg <= 360 or
                                    not 0 < args.fov_vertical_deg <= 180):
        parser.error("invalid FOV settings")

    if args.weight_decay < 0 or args.dice_weight < 0:
        parser.error("weight decay and dice weight must be nonnegative")

    if args.grad_clip <= 0:
        parser.error("gradient clipping threshold must be positive")

    if args.patience < 0 or args.scheduler_patience < 0:
        parser.error("patience values must be nonnegative")

    if args.resume is not None and args.inference_only:
        parser.error("--resume cannot be combined with --inference-only")
    return args


def main():
    args = parse_args()

    # ---------------------------------------------------------
    # Reproducibility
    # ---------------------------------------------------------

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)

    # ---------------------------------------------------------
    # Inference-only mode
    # ---------------------------------------------------------

    if args.inference_only:

        checkpoint = torch.load(args.checkpoint, map_location=device)

        spec = GridSpec(**checkpoint["grid"])
        fov = checkpoint["fov"]

        radar_to_grid = np.asarray(
            checkpoint["radar_to_grid"],
            dtype=np.float64,
        )

        model = VoxelNet(3).to(device)
        model.load_state_dict(checkpoint["student"])

        print(
            f"Loaded checkpoint epoch {checkpoint['epoch']} "
            f"from {args.checkpoint}"
        )

    # ---------------------------------------------------------
    # Training mode
    # ---------------------------------------------------------

    else:

        transform = read_transform(args.radar_to_grid_transform)

        spec = GridSpec(resolution=args.resolution)

        fov = {
            "max_range_m": args.fov_max_range_m,
            "horizontal_deg": args.fov_horizontal_deg,
            "vertical_deg": args.fov_vertical_deg,
        }

        radar_to_grid = transform

        # -----------------------------------------------------
        # Dataset preparation
        # -----------------------------------------------------

                
        if args.dataset_root is not None:

            # Sequence-level training/validation split.
            train_pairs, val_pairs = collect_sequence_pairs(
                args.dataset_root,
                args.train_sequences,
                args.val_sequences,
                args.max_delta_ms,
            )

            print(
                f"Total: {len(train_pairs) + len(val_pairs)} matched pairs "
                f"({len(train_pairs)} train, {len(val_pairs)} validation)"
            )

        else:

            # Original single-sequence mode.
            pairs = pair_scans(
                args.lidar_dir,
                args.radar_dir,
                args.max_delta_ms,
            )

            if len(pairs) < 3:
                raise ValueError(
                    "Not enough matched scans for training and validation"
                )

            split = int(len(pairs) * (1.0 - args.validation_fraction))
            split = min(max(split, 1), len(pairs) - 1)

            train_pairs = pairs[:split]
            val_pairs = pairs[split:]

            print(
                f"Matched {len(pairs)} pairs "
                f"({len(train_pairs)} train, {len(val_pairs)} validation)"
            )


        if len(pairs) < 3:
            raise ValueError("Not enough matched scans for training and validation")

        # Keep chronological split to reduce temporal leakage.
        split = int(len(pairs) * (1.0 - args.validation_fraction))
        split = min(max(split, 1), len(pairs) - 1)

        train_pairs = pairs[:split]
        val_pairs = pairs[split:]

        print(
            f"Matched {len(pairs)} pairs "
            f"({len(train_pairs)} train, {len(val_pairs)} validation)"
        )

        # -----------------------------------------------------
        # FOV mask
        # -----------------------------------------------------

        mask = make_fov_mask(
            spec,
            radar_to_grid,
            fov["max_range_m"],
            fov["horizontal_deg"],
            fov["vertical_deg"],
        )

        mask_tensor = torch.from_numpy(mask).to(device)

        print(
            f"FOV mask includes {mask.mean():.1%} of the grid"
        )

        # -----------------------------------------------------
        # Model and optimizer
        # -----------------------------------------------------

        model = VoxelNet(3).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=args.scheduler_patience,
            min_lr=1e-6,
        )

        # Separate generator for reproducible sample shuffling.
        shuffle_generator = torch.Generator()
        shuffle_generator.manual_seed(args.seed)

        best_val_iou = -float("inf")
        epochs_without_improvement = 0
        start_epoch = 1

        last_checkpoint = args.last_checkpoint

        if last_checkpoint is None:
            last_checkpoint = args.checkpoint.with_name(
                args.checkpoint.stem + "_last" + args.checkpoint.suffix
            )

        # -----------------------------------------------------
        # Resume training if requested
        # -----------------------------------------------------

        if args.resume is not None:

            state = torch.load(args.resume, map_location=device)

            if state.get("grid") != asdict(spec):
                raise ValueError("Grid configuration differs from resume checkpoint")

            if state.get("fov") != fov:
                raise ValueError("FOV configuration differs from resume checkpoint")

            if not np.allclose(
                np.asarray(state["radar_to_grid"]),
                radar_to_grid,
            ):
                raise ValueError("Radar transform differs from resume checkpoint")

            model.load_state_dict(state["student"])

            if "optimizer_state_dict" in state:
                optimizer.load_state_dict(state["optimizer_state_dict"])

            if "scheduler_state_dict" in state:
                scheduler.load_state_dict(state["scheduler_state_dict"])

            if "shuffle_rng_state" in state:
                shuffle_generator.set_state(
                    state["shuffle_rng_state"].cpu()
                )

            if "torch_rng_state" in state:
                torch.set_rng_state(state["torch_rng_state"].cpu())

            if torch.cuda.is_available() and "cuda_rng_state" in state:
                torch.cuda.set_rng_state_all(state["cuda_rng_state"])

            start_epoch = state["epoch"] + 1

            best_val_iou = state.get(
                "best_val_iou",
                -float("inf"),
            )

            print(
                f"Resuming from epoch {state['epoch']} "
                f"(best validation IoU: {best_val_iou:.4f})"
            )

        # -----------------------------------------------------
        # Training
        # -----------------------------------------------------

        print(f"Training on {device}")

        interval = max(1, len(train_pairs) // 20)

        for epoch in range(start_epoch, args.epochs + 1):

            model.train()

            losses = []
            recent_losses = []

            started = time.monotonic()

            # Shuffle training pairs independently every epoch.
            if args.no_shuffle:
                order = list(range(len(train_pairs)))
            else:
                order = torch.randperm(
                    len(train_pairs),
                    generator=shuffle_generator,
                ).tolist()

            for step, idx in enumerate(order, 1):

                pair = train_pairs[idx]

                radar, target, _ = make_sample(
                    pair,
                    None,
                    spec,
                    device,
                )

                optimizer.zero_grad(set_to_none=True)

                logits, _ = model(radar)

                loss = masked_occupancy_loss(
                    logits,
                    target,
                    mask_tensor,
                    dice_weight=args.dice_weight,
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss at epoch {epoch}, step {step}"
                    )

                loss.backward()

                # Prevent excessively large gradients.
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.grad_clip,
                )

                optimizer.step()

                loss_value = float(loss.detach().item())

                losses.append(loss_value)
                recent_losses.append(loss_value)

                if len(recent_losses) > 50:
                    recent_losses.pop(0)

                if step % interval == 0 or step == len(order):

                    elapsed = time.monotonic() - started

                    eta = (
                        elapsed / step
                    ) * (
                        len(order) - step
                    )

                    print(
                        f"Train {epoch}/{args.epochs}: "
                        f"{step}/{len(order)}, "
                        f"loss={np.mean(recent_losses):.5f}, "
                        f"ETA {eta:.0f}s",
                        flush=True,
                    )

            train_loss = float(np.mean(losses))

            # -------------------------------------------------
            # Validation
            # -------------------------------------------------

            model.eval()

            val_losses = []
            scan_ious = []

            total_intersection = 0
            total_union = 0
            total_tp = 0
            total_fp = 0
            total_fn = 0

            with torch.no_grad():

                for pair in val_pairs:

                    radar, target, _ = make_sample(
                        pair,
                        None,
                        spec,
                        device,
                    )

                    logits, _ = model(radar)

                    val_loss = masked_occupancy_loss(
                        logits,
                        target,
                        mask_tensor,
                        dice_weight=args.dice_weight,
                    )

                    val_losses.append(float(val_loss.item()))

                    predicted = (
                        torch.sigmoid(logits[0, 0]) >= args.threshold
                    ) & mask_tensor

                    truth = (
                        target[0, 0] >= 0.5
                    ) & mask_tensor

                    intersection = int(
                        (predicted & truth).sum().item()
                    )

                    union = int(
                        (predicted | truth).sum().item()
                    )

                    tp = intersection
                    fp = int((predicted & ~truth).sum().item())
                    fn = int((~predicted & truth).sum().item())

                    scan_ious.append(
                        intersection / max(union, 1)
                    )

                    total_intersection += intersection
                    total_union += union

                    total_tp += tp
                    total_fp += fp
                    total_fn += fn

            val_loss = float(np.mean(val_losses))

            # Mean IoU gives each scan equal importance.
            val_iou = float(np.mean(scan_ious))

            # Global IoU aggregates all occupied voxels.
            global_iou = (
                total_intersection / max(total_union, 1)
            )

            precision = total_tp / max(total_tp + total_fp, 1)
            recall = total_tp / max(total_tp + total_fn, 1)

            # -------------------------------------------------
            # Learning-rate scheduling
            # -------------------------------------------------

            scheduler.step(val_iou)

            current_lr = optimizer.param_groups[0]["lr"]

            # -------------------------------------------------
            # Save best model
            # -------------------------------------------------

            improved = (
                val_iou > best_val_iou + args.min_improvement
            )

            if improved:

                best_val_iou = val_iou
                epochs_without_improvement = 0

                save_checkpoint(
                    args.checkpoint,
                    model,
                    spec,
                    fov,
                    radar_to_grid,
                    epoch,
                    optimizer,
                    scheduler,
                    best_val_iou,
                    shuffle_generator,
                    args.threshold,
                )

                print(
                    f"New best model saved "
                    f"(validation IoU: {best_val_iou:.4f})"
                )

            else:

                epochs_without_improvement += 1

            # Always save the latest model for resuming.
            save_checkpoint(
                last_checkpoint,
                model,
                spec,
                fov,
                radar_to_grid,
                epoch,
                optimizer,
                scheduler,
                best_val_iou,
                shuffle_generator,
                args.threshold,
            )

            print(
                f"Epoch {epoch}/{args.epochs}: "
                f"train_loss={train_loss:.5f}, "
                f"val_loss={val_loss:.5f}, "
                f"val_IoU={val_iou:.4f}, "
                f"global_IoU={global_iou:.4f}, "
                f"precision={precision:.4f}, "
                f"recall={recall:.4f}, "
                f"lr={current_lr:.2e}",
                flush=True,
            )

            # -------------------------------------------------
            # Early stopping
            # -------------------------------------------------

            if (
                args.patience > 0
                and epochs_without_improvement >= args.patience
            ):

                print(
                    f"Early stopping after {args.patience} "
                    f"epochs without validation improvement."
                )

                break

        print(f"Best validation IoU: {best_val_iou:.4f}")
        print(f"Best checkpoint: {args.checkpoint}")
        print(f"Latest checkpoint: {last_checkpoint}")

        if args.skip_inference or args.radar_dir is None:
            return

        # Important: use the best model, not the last training epoch.
        best_state = torch.load(
            args.checkpoint,
            map_location=device,
        )

        model.load_state_dict(best_state["student"])

        spec = GridSpec(**best_state["grid"])
        fov = best_state["fov"]

        radar_to_grid = np.asarray(
            best_state["radar_to_grid"],
            dtype=np.float64,
        )

    # ---------------------------------------------------------
    # Inference / point cloud generation
    # ---------------------------------------------------------

    mask = make_fov_mask(
        spec,
        radar_to_grid,
        fov["max_range_m"],
        fov["horizontal_deg"],
        fov["vertical_deg"],
    )

    enhance_directory(
        model,
        args.radar_dir,
        args.output_dir,
        spec,
        mask,
        device,
        args.threshold,
        args.max_predicted_points,
        args.refine_existing,
        args.refine_threshold,
        args.max_move_m,
    )

    print(f"Enhanced PCDs: {args.output_dir}")


if __name__ == "__main__":

    try:
        main()

    except (OSError, RuntimeError, ValueError, KeyError) as exc:

        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
