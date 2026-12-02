#!/usr/bin/env python3
"""Train a LiDAR-supervised 4D-radar point-cloud enhancement model.

The LiDAR branch is a denoising teacher. A radar-only student learns LiDAR
voxel occupancy plus multi-scale teacher features. At inference, predicted
occupied voxel centers are written as an enhanced PCD alongside the original
radar returns. This is a research baseline: it predicts likely geometry, not
physically measured radar returns.

Dependencies (install into the same Python environment):
    python -m pip install numpy torch pypcd4

Example using the already transformed radar PCDs in this repository:
    python train_radar_enhancer.py \
        --lidar-dir data/lidar --radar-dir data/radar/pcl_transformed \
        --checkpoint outputs/radar_student.pt --output-dir outputs/enhanced \
        --epochs 30

For raw /radar_pcl2 PCDs in the Oculii frame, pass
    --transform data/transformations/T_PandarXT-32_oculii.txt
Do not pass that transform for pcl_transformed files.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pypcd4 import PointCloud


@dataclass
class GridSpec:
    # Coordinates are in the PandarXT-32 / LiDAR frame, metres.
    x_min: float = -5.0
    x_max: float = 60.0
    y_min: float = -30.0
    y_max: float = 30.0
    z_min: float = -3.0
    z_max: float = 5.0
    resolution: float = 0.5

    @property
    def nx(self):
        return int(math.ceil((self.x_max - self.x_min) / self.resolution))

    @property
    def ny(self):
        return int(math.ceil((self.y_max - self.y_min) / self.resolution))

    @property
    def nz(self):
        return int(math.ceil((self.z_max - self.z_min) / self.resolution))

    @property
    def shape(self):
        # Conv3d spatial order is Z,Y,X.
        return self.nz, self.ny, self.nx


def read_pcd(path: Path) -> dict[str, np.ndarray]:
    cloud = PointCloud.from_path(path)
    data = cloud.pc_data
    names = set(data.dtype.names or ())
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError(f"{path} has no x/y/z fields")
    return {name: np.asarray(data[name], dtype=np.float32) for name in names}


def xyz_from(fields: dict[str, np.ndarray]) -> np.ndarray:
    xyz = np.column_stack((fields["x"], fields["y"], fields["z"])).astype(np.float32)
    return xyz[np.all(np.isfinite(xyz), axis=1)]


def read_transform(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    try:
        matrix = np.loadtxt(path, dtype=np.float64)
    except ValueError:
        matrix = np.loadtxt(path, dtype=np.float64, delimiter=",")
    if matrix.shape == (3, 4):
        matrix = np.vstack((matrix, [0, 0, 0, 1]))
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"Expected a finite 4x4 radar-to-LiDAR transform in {path}")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"Invalid homogeneous last row in {path}")
    return matrix.astype(np.float32)


def apply_transform(xyz: np.ndarray, transform: np.ndarray | None) -> np.ndarray:
    if transform is None or len(xyz) == 0:
        return xyz
    return xyz @ transform[:3, :3].T + transform[:3, 3]


def timestamps(directory: Path) -> list[tuple[float, Path]]:
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    scans = []
    for path in directory.glob("*.pcd"):
        try:
            stamp = float(path.stem)
        except ValueError:
            continue
        if math.isfinite(stamp):
            scans.append((stamp, path))
    scans.sort(key=lambda item: item[0])
    if not scans:
        raise ValueError(f"No timestamp-named PCD files in {directory}")
    return scans


def pair_scans(lidar_dir: Path, radar_dir: Path, max_delta_ms: float):
    lidars, radars = timestamps(lidar_dir), timestamps(radar_dir)
    radar_times = [t for t, _ in radars]
    pairs = []
    for lidar_time, lidar_path in lidars:
        i = int(np.searchsorted(radar_times, lidar_time))
        candidates = [j for j in (i - 1, i) if 0 <= j < len(radars)]
        j = min(candidates, key=lambda k: abs(radar_times[k] - lidar_time))
        delta_ms = abs(radar_times[j] - lidar_time) * 1000
        if delta_ms <= max_delta_ms:
            pairs.append((lidar_path, radars[j][1], delta_ms))
    if len(pairs) < 4:
        raise ValueError(
            f"Only {len(pairs)} matched pairs within {max_delta_ms:g} ms; "
            "check timestamps or increase --max-delta-ms."
        )
    return pairs


def voxel_indices(xyz: np.ndarray, spec: GridSpec):
    if len(xyz) == 0:
        return np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64)
    ix = np.floor((xyz[:, 0] - spec.x_min) / spec.resolution).astype(np.int64)
    iy = np.floor((xyz[:, 1] - spec.y_min) / spec.resolution).astype(np.int64)
    iz = np.floor((xyz[:, 2] - spec.z_min) / spec.resolution).astype(np.int64)
    valid = ((ix >= 0) & (ix < spec.nx) & (iy >= 0) & (iy < spec.ny) &
             (iz >= 0) & (iz < spec.nz))
    # Flat indices use Z,Y,X ordering.
    flat = (iz[valid] * spec.ny + iy[valid]) * spec.nx + ix[valid]
    return np.column_stack((iz[valid], iy[valid], ix[valid])), flat


def voxelize_lidar(xyz: np.ndarray, spec: GridSpec) -> np.ndarray:
    _, flat = voxel_indices(xyz, spec)
    grid = np.zeros(int(np.prod(spec.shape)), dtype=np.float32)
    if len(flat):
        grid[np.unique(flat)] = 1.0
    return grid.reshape(spec.shape)


def voxelize_radar(fields: dict[str, np.ndarray], transform: np.ndarray | None,
                   spec: GridSpec) -> tuple[np.ndarray, np.ndarray]:
    xyz_all = np.column_stack((fields["x"], fields["y"], fields["z"])).astype(np.float32)
    valid_xyz = np.all(np.isfinite(xyz_all), axis=1)
    xyz = apply_transform(xyz_all[valid_xyz], transform)
    idx, flat = voxel_indices(xyz, spec)
    features = np.zeros((3, int(np.prod(spec.shape))), dtype=np.float32)
    if len(flat):
        counts = np.bincount(flat, minlength=features.shape[1]).astype(np.float32)
        features[0] = np.log1p(np.minimum(counts, 64)) / np.log(65.0)
        for channel, field, scale in ((1, "Doppler", 15.0), (2, "Power", 30.0)):
            values = fields.get(field)
            if values is None:
                continue
            # Match voxel_indices: flat excludes transformed points outside the grid.
            in_grid = ((xyz[:, 0] >= spec.x_min) &
                       (xyz[:, 0] < spec.x_min + spec.nx * spec.resolution) &
                       (xyz[:, 1] >= spec.y_min) &
                       (xyz[:, 1] < spec.y_min + spec.ny * spec.resolution) &
                       (xyz[:, 2] >= spec.z_min) &
                       (xyz[:, 2] < spec.z_min + spec.nz * spec.resolution))
            values = values[valid_xyz][in_grid]
            finite = np.isfinite(values)
            sums = np.bincount(flat[finite], weights=values[finite],
                               minlength=features.shape[1]).astype(np.float32)
            denom = np.bincount(flat[finite], minlength=features.shape[1]).astype(np.float32)
            means = sums / np.maximum(denom, 1.0)
            features[channel] = np.tanh(means / scale)
    return features.reshape((3,) + spec.shape), xyz


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = 4 if out_channels % 4 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class VoxelNet(nn.Module):
    """Compact 3D U-Net returning occupancy logits and distillation features."""
    def __init__(self, in_channels: int):
        super().__init__()
        self.enc0 = ConvBlock(in_channels, 16)
        self.down1 = nn.Conv3d(16, 24, 3, stride=2, padding=1)
        self.enc1 = ConvBlock(24, 24)
        self.down2 = nn.Conv3d(24, 32, 3, stride=2, padding=1)
        self.mid = ConvBlock(32, 32)
        self.dec1 = ConvBlock(32 + 24, 24)
        self.dec0 = ConvBlock(24 + 16, 16)
        self.head = nn.Conv3d(16, 1, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.down1(e0))
        mid = self.mid(self.down2(e1))
        d1 = self.dec1(torch.cat((F.interpolate(mid, size=e1.shape[2:], mode="trilinear",
                                                  align_corners=False), e1), dim=1))
        d0 = self.dec0(torch.cat((F.interpolate(d1, size=e0.shape[2:], mode="trilinear",
                                                  align_corners=False), e0), dim=1))
        return self.head(d0), (e0, e1, mid)


def occupancy_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    positives = target.sum().clamp(min=1.0)
    negatives = target.numel() - positives
    pos_weight = (negatives / positives * 0.08).clamp(1.0, 30.0)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def make_sample(pair, transform, spec, device):
    lidar_path, radar_path, _ = pair
    lidar_xyz = xyz_from(read_pcd(lidar_path))
    radar_fields = read_pcd(radar_path)
    radar_grid, radar_xyz = voxelize_radar(radar_fields, transform, spec)
    target = voxelize_lidar(lidar_xyz, spec)
    x = torch.from_numpy(radar_grid[None]).to(device)
    y = torch.from_numpy(target[None, None]).to(device)
    return x, y, radar_xyz


def distillation_loss(student_features, teacher_features, target):
    total = target.new_tensor(0.0)
    for student, teacher in zip(student_features, teacher_features):
        # Focus feature matching on cells containing LiDAR geometry.
        mask = F.adaptive_max_pool3d(target, student.shape[2:])
        s = F.normalize(student, dim=1, eps=1e-6)
        t = F.normalize(teacher.detach(), dim=1, eps=1e-6)
        error = (s - t).pow(2).mean(dim=1, keepdim=True)
        total = total + (error * mask).sum() / mask.sum().clamp(min=1.0)
    return total / len(student_features)


def save_checkpoint(path: Path, student, teacher, spec, epoch: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"student": student.state_dict(), "teacher": teacher.state_dict(),
                  "grid": asdict(spec), "epoch": epoch, "input_channels":
                  ["log_count", "mean_doppler", "mean_power"]}
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def write_pcd(path: Path, xyz: np.ndarray, confidence: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n")
        f.write("FIELDS x y z confidence\nSIZE 4 4 4 4\nTYPE F F F F\n")
        f.write("COUNT 1 1 1 1\n")
        f.write(f"WIDTH {len(xyz)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {len(xyz)}\nDATA ascii\n")
        if len(xyz):
            values = np.column_stack((xyz.astype(np.float32), confidence.astype(np.float32)))
            np.savetxt(f, values, fmt="%.5f")


@torch.no_grad()
def enhance_directory(student, radar_dir, output_dir, transform, spec, device,
                      threshold: float, max_points: int):
    student.eval()
    paths = sorted(radar_dir.glob("*.pcd"), key=lambda p: float(p.stem))
    for i, path in enumerate(paths, 1):
        fields = read_pcd(path)
        radar_grid, radar_xyz = voxelize_radar(fields, transform, spec)
        x = torch.from_numpy(radar_grid[None]).to(device)
        logits, _ = student(x)
        probs = torch.sigmoid(logits[0, 0]).cpu().numpy()
        iz, iy, ix = np.where(probs >= threshold)
        predicted_xyz = np.column_stack((
            spec.x_min + (ix + 0.5) * spec.resolution,
            spec.y_min + (iy + 0.5) * spec.resolution,
            spec.z_min + (iz + 0.5) * spec.resolution,
        )).astype(np.float32)
        predicted_conf = probs[iz, iy, ix].astype(np.float32)
        if max_points and len(predicted_xyz) > max_points:
            keep = np.argpartition(predicted_conf, -max_points)[-max_points:]
            predicted_xyz, predicted_conf = predicted_xyz[keep], predicted_conf[keep]
        # Preserve measured returns and append model-predicted occupied voxels.
        combined_xyz = np.vstack((radar_xyz, predicted_xyz))
        combined_conf = np.concatenate((np.ones(len(radar_xyz), np.float32), predicted_conf))
        write_pcd(output_dir / path.name, combined_xyz, combined_conf)
        print(f"[{i}/{len(paths)}] {path.name}: {len(radar_xyz)} measured + "
              f"{len(predicted_xyz)} predicted")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lidar-dir", type=Path, help="LiDAR scans used for training")
    p.add_argument("--radar-dir", type=Path, required=True)
    p.add_argument("--transform", type=Path,
                   help="Optional 4x4 radar-to-LiDAR matrix; omit for already transformed radar PCDs")
    p.add_argument("--checkpoint", type=Path, default=Path("outputs/radar_student.pt"))
    p.add_argument("--inference-only", action="store_true",
                   help="Load the latest checkpoint and enhance radar scans without training")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/enhanced_radar"))
    p.add_argument("--epochs", type=int, default=30, help="Student training epochs")
    p.add_argument("--teacher-epochs", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--max-delta-ms", type=float, default=50.0)
    p.add_argument("--resolution", type=float, default=0.5, help="3D voxel size in metres")
    p.add_argument("--threshold", type=float, default=0.55, help="Occupancy probability threshold")
    p.add_argument("--max-predicted-points", type=int, default=30000)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if not args.inference_only and args.lidar_dir is None:
        p.error("--lidar-dir is required unless --inference-only is used")
    if args.epochs < 1 or args.teacher_epochs < 1 or args.learning_rate <= 0:
        p.error("epochs, teacher-epochs, and learning-rate must be positive")
    if args.resolution <= 0 or args.max_delta_ms < 0:
        p.error("resolution must be positive and max-delta-ms nonnegative")
    if not 0 < args.validation_fraction < 0.5:
        p.error("validation-fraction must be between 0 and 0.5")
    if not 0 < args.threshold < 1 or args.max_predicted_points < 0:
        p.error("threshold must be in (0,1) and max-predicted-points nonnegative")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    spec = GridSpec(resolution=args.resolution)
    transform = read_transform(args.transform)
    if args.inference_only:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        spec = GridSpec(**checkpoint["grid"])
        student = VoxelNet(3).to(device)
        student.load_state_dict(checkpoint["student"])
        epoch = checkpoint.get("epoch", "unknown")
        print(f"Loaded checkpoint from student epoch {epoch}: {args.checkpoint}")
        print(f"Enhancing radar scans from {args.radar_dir} into {args.output_dir}")
        enhance_directory(student, args.radar_dir, args.output_dir, transform, spec,
                          device, args.threshold, args.max_predicted_points)
        print(f"Enhanced PCDs: {args.output_dir}")
        return

    spec = GridSpec(resolution=args.resolution)
    pairs = pair_scans(args.lidar_dir, args.radar_dir, args.max_delta_ms)
    # Chronological holdout reduces leakage between near-adjacent scans.
    split = max(2, int(len(pairs) * (1.0 - args.validation_fraction)))
    train_pairs, val_pairs = pairs[:split], pairs[split:]
    if not val_pairs:
        raise ValueError("Not enough matched frames for a validation split")
    print(f"Matched {len(pairs)} pairs ({len(train_pairs)} train, {len(val_pairs)} validation)")
    print(f"Grid Z/Y/X={spec.shape}, voxel={spec.resolution:g} m, device={device}")
    print("Training a LiDAR denoising teacher, then a radar-only student.")

    teacher = VoxelNet(1).to(device)
    student = VoxelNet(3).to(device)
    teacher_opt = torch.optim.AdamW(teacher.parameters(), lr=args.learning_rate)
    progress_interval = max(1, len(train_pairs) // 20)
    for epoch in range(1, args.teacher_epochs + 1):
        teacher.train()
        losses = []
        epoch_start = time.monotonic()
        for step, pair in enumerate(train_pairs, 1):
            _, target, _ = make_sample(pair, transform, spec, device)
            corrupted = target * (torch.rand_like(target) > 0.2)
            logits, _ = teacher(corrupted)
            loss = occupancy_loss(logits, target)
            teacher_opt.zero_grad(set_to_none=True)
            loss.backward()
            teacher_opt.step()
            losses.append(float(loss.detach()))
            if step % progress_interval == 0 or step == len(train_pairs):
                elapsed = time.monotonic() - epoch_start
                eta = elapsed / step * (len(train_pairs) - step)
                print(f"Teacher {epoch}/{args.teacher_epochs}: frame {step}/{len(train_pairs)}, "
                      f"loss={np.mean(losses):.5f}, epoch ETA {eta:.0f}s", flush=True)
        print(f"Teacher epoch {epoch}/{args.teacher_epochs} complete: loss={np.mean(losses):.5f}")

    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student_opt = torch.optim.AdamW(student.parameters(), lr=args.learning_rate)
    for epoch in range(1, args.epochs + 1):
        student.train()
        losses, occ_losses, kd_losses = [], [], []
        epoch_start = time.monotonic()
        for step, pair in enumerate(train_pairs, 1):
            radar, target, _ = make_sample(pair, transform, spec, device)
            with torch.no_grad():
                _, teacher_features = teacher(target)
            logits, student_features = student(radar)
            occ = occupancy_loss(logits, target)
            kd = distillation_loss(student_features, teacher_features, target)
            loss = occ + 0.05 * kd
            student_opt.zero_grad(set_to_none=True)
            loss.backward()
            student_opt.step()
            losses.append(float(loss.detach()))
            occ_losses.append(float(occ.detach()))
            kd_losses.append(float(kd.detach()))
            if step % progress_interval == 0 or step == len(train_pairs):
                elapsed = time.monotonic() - epoch_start
                eta = elapsed / step * (len(train_pairs) - step)
                print(f"Student {epoch}/{args.epochs}: frame {step}/{len(train_pairs)}, "
                      f"loss={np.mean(losses):.5f}, epoch ETA {eta:.0f}s", flush=True)

        student.eval()
        val_losses, ious = [], []
        val_start = time.monotonic()
        with torch.no_grad():
            for step, pair in enumerate(val_pairs, 1):
                radar, target, _ = make_sample(pair, transform, spec, device)
                logits, _ = student(radar)
                val_losses.append(float(occupancy_loss(logits, target)))
                predicted = torch.sigmoid(logits) >= args.threshold
                truth = target >= 0.5
                intersection = (predicted & truth).sum().float()
                union = (predicted | truth).sum().float().clamp(min=1)
                ious.append(float(intersection / union))
                if step % max(1, len(val_pairs) // 10) == 0 or step == len(val_pairs):
                    print(f"Validation {epoch}/{args.epochs}: frame {step}/{len(val_pairs)}, "
                          f"loss={np.mean(val_losses):.5f}, elapsed {time.monotonic() - val_start:.0f}s", flush=True)
        save_checkpoint(args.checkpoint, student, teacher, spec, epoch)
        print(f"Student epoch {epoch}/{args.epochs}: loss={np.mean(losses):.5f} "
              f"(occ={np.mean(occ_losses):.5f}, kd={np.mean(kd_losses):.5f}), "
              f"val_loss={np.mean(val_losses):.5f}, val_IoU={np.mean(ious):.4f}")

    enhance_directory(student, args.radar_dir, args.output_dir, transform, spec,
                      device, args.threshold, args.max_predicted_points)
    print(f"Checkpoint: {args.checkpoint}\nEnhanced PCDs: {args.output_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
