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


def masked_occupancy_loss(logits: torch.Tensor, target: torch.Tensor,
                          mask: torch.Tensor) -> torch.Tensor:
    valid_logits = logits[:, :, mask]
    valid_target = target[:, :, mask]
    positives = valid_target.sum().clamp(min=1.0)
    negatives = valid_target.numel() - positives
    pos_weight = (negatives / positives * 0.08).clamp(1.0, 30.0)
    return F.binary_cross_entropy_with_logits(valid_logits, valid_target,
                                               pos_weight=pos_weight)


def save_checkpoint(path: Path, model: torch.nn.Module, spec: GridSpec,
                    fov: dict, radar_to_grid: np.ndarray, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "student": model.state_dict(),
        "grid": asdict(spec),
        "fov": fov,
        "radar_to_grid": radar_to_grid.tolist(),
        "epoch": epoch,
    }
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
    parser.add_argument("--lidar-dir", type=Path, help="Paired LiDAR PCDs for training")
    parser.add_argument("--radar-dir", type=Path, required=True,
                        help="Radar PCDs already transformed into the LiDAR frame")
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
    args = parser.parse_args()
    if not args.inference_only:
        if args.lidar_dir is None or args.radar_to_grid_transform is None:
            parser.error("training requires --lidar-dir and --radar-to-grid-transform")
        if any(v is None for v in (args.fov_max_range_m, args.fov_horizontal_deg,
                                   args.fov_vertical_deg)):
            parser.error("training requires all three --fov-* settings")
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
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if args.inference_only:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        spec = GridSpec(**checkpoint["grid"])
        fov = checkpoint["fov"]
        radar_to_grid = np.asarray(checkpoint["radar_to_grid"], dtype=np.float64)
        model = VoxelNet(3).to(device)
        model.load_state_dict(checkpoint["student"])
        print(f"Loaded checkpoint epoch {checkpoint['epoch']} from {args.checkpoint}")
    else:
        transform = read_transform(args.radar_to_grid_transform)
        spec = GridSpec(resolution=args.resolution)
        fov = {"max_range_m": args.fov_max_range_m,
               "horizontal_deg": args.fov_horizontal_deg,
               "vertical_deg": args.fov_vertical_deg}
        radar_to_grid = transform
        pairs = pair_scans(args.lidar_dir, args.radar_dir, args.max_delta_ms)
        split = max(2, int(len(pairs) * (1.0 - args.validation_fraction)))
        train_pairs, val_pairs = pairs[:split], pairs[split:]
        if not val_pairs:
            raise ValueError("Not enough matched scans for a validation split")
        mask = make_fov_mask(spec, radar_to_grid, fov["max_range_m"],
                             fov["horizontal_deg"], fov["vertical_deg"])
        mask_tensor = torch.from_numpy(mask).to(device)
        model = VoxelNet(3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        interval = max(1, len(train_pairs) // 20)
        print(f"Matched {len(pairs)} pairs ({len(train_pairs)} train, {len(val_pairs)} validation)")
        print(f"FOV mask includes {mask.mean():.1%} of the grid; training on {device}")
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            started = time.monotonic()
            for step, pair in enumerate(train_pairs, 1):
                radar, target, _ = make_sample(pair, None, spec, device)
                logits, _ = model(radar)
                loss = masked_occupancy_loss(logits, target, mask_tensor)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
                if step % interval == 0 or step == len(train_pairs):
                    eta = (time.monotonic() - started) / step * (len(train_pairs) - step)
                    print(f"Train {epoch}/{args.epochs}: {step}/{len(train_pairs)}, "
                          f"loss={np.mean(losses):.5f}, ETA {eta:.0f}s", flush=True)
            model.eval()
            val_losses, ious = [], []
            with torch.no_grad():
                for pair in val_pairs:
                    radar, target, _ = make_sample(pair, None, spec, device)
                    logits, _ = model(radar)
                    val_losses.append(float(masked_occupancy_loss(logits, target, mask_tensor)))
                    predicted = (torch.sigmoid(logits[0, 0]) >= args.threshold) & mask_tensor
                    truth = (target[0, 0] >= 0.5) & mask_tensor
                    union = (predicted | truth).sum().clamp(min=1)
                    ious.append(float((predicted & truth).sum() / union))
            save_checkpoint(args.checkpoint, model, spec, fov, radar_to_grid, epoch)
            print(f"Epoch {epoch}/{args.epochs}: train_loss={np.mean(losses):.5f}, "
                  f"val_loss={np.mean(val_losses):.5f}, val_IoU={np.mean(ious):.4f}", flush=True)

    mask = make_fov_mask(spec, radar_to_grid, fov["max_range_m"],
                         fov["horizontal_deg"], fov["vertical_deg"])
    enhance_directory(model, args.radar_dir, args.output_dir, spec, mask, device,
                      args.threshold, args.max_predicted_points,
                      args.refine_existing, args.refine_threshold, args.max_move_m)
    print(f"Enhanced PCDs: {args.output_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
