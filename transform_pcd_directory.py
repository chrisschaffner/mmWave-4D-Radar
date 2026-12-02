#!/usr/bin/env python3
"""Batch-transform PCD point clouds into a target coordinate frame.

Requires: python -m pip install numpy pypcd4

Supports ASCII, binary, and binary_compressed PCDs via pypcd4. Preserves
non-geometric per-point fields (e.g. Doppler, SNR, intensity, timestamps),
rotates normals when present, and updates the PCD VIEWPOINT metadata.

The supplied transform T maps SOURCE-frame coordinates into TARGET-frame
coordinates: p_target = R @ p_source + t. Do not transform files twice.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from pypcd4 import Encoding, PointCloud


def load_transform(path: Path, invert: bool = False) -> np.ndarray:
    try:
        matrix = np.loadtxt(path, dtype=np.float64)
    except ValueError:
        matrix = np.loadtxt(path, dtype=np.float64, delimiter=",")

    if matrix.shape == (3, 4):
        matrix = np.vstack([matrix, [0.0, 0.0, 0.0, 1.0]])
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("Expected a finite 4x4 or 3x4 transformation matrix.")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("Last matrix row must be [0, 0, 0, 1].")
    R = matrix[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or not np.isclose(
        np.linalg.det(R), 1.0, atol=1e-3
    ):
        raise ValueError("Upper-left 3x3 block must be a proper rotation matrix.")
    return np.linalg.inv(matrix) if invert else matrix


def rotation_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to normalized (w, x, y, z)."""
    # Robustly recover a quaternion using the largest diagonal branch.
    trace = float(np.trace(R))
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        q = np.array([0.25 * s,
                      (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s,
                      (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) * 2
            q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25*s,
                          (R[0, 1] + R[1, 0]) / s,
                          (R[0, 2] + R[2, 0]) / s])
        elif i == 1:
            s = np.sqrt(max(0.0, 1 + R[1, 1] - R[0, 0] - R[2, 2])) * 2
            q = np.array([(R[0, 2] - R[2, 0]) / s,
                          (R[0, 1] + R[1, 0]) / s, 0.25*s,
                          (R[1, 2] + R[2, 1]) / s])
        else:
            s = np.sqrt(max(0.0, 1 + R[2, 2] - R[0, 0] - R[1, 1])) * 2
            q = np.array([(R[1, 0] - R[0, 1]) / s,
                          (R[0, 2] + R[2, 0]) / s,
                          (R[1, 2] + R[2, 1]) / s, 0.25*s])
    return q / np.linalg.norm(q)


def quaternion_multiply_wxyz(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Hamilton product: q rotates first, p rotates second, output q*p."""
    w, x, y, z = q
    a, b, c, d = p
    return np.array([w*a-x*b-y*c-z*d,
                     w*b+x*a+y*d-z*c,
                     w*c-x*d+y*a+z*b,
                     w*d+x*c-y*b+z*a])


def transform_cloud(source: Path, target: Path, T: np.ndarray, encoding: Encoding) -> int:
    pc = PointCloud.from_path(source)
    fields = set(pc.pc_data.dtype.names or ())
    if not {"x", "y", "z"}.issubset(fields):
        raise ValueError(f"Missing x, y or z fields (found: {sorted(fields)})")

    # Binary PCD arrays may be read-only, so make an independent writable copy.
    pc.pc_data = pc.pc_data.copy()
    data = pc.pc_data
    valid = np.isfinite(data["x"]) & np.isfinite(data["y"]) & np.isfinite(data["z"])
    if np.any(valid):
        xyz = np.column_stack([data["x"][valid], data["y"][valid], data["z"][valid]])
        xyz_new = xyz @ T[:3, :3].T + T[:3, 3]
        for i, field in enumerate(("x", "y", "z")):
            data[field][valid] = xyz_new[:, i]

    if {"normal_x", "normal_y", "normal_z"}.issubset(fields):
        n = np.column_stack([data["normal_x"], data["normal_y"], data["normal_z"]])
        mask = np.all(np.isfinite(n), axis=1)
        n_new = n[mask] @ T[:3, :3].T
        for i, field in enumerate(("normal_x", "normal_y", "normal_z")):
            data[field][mask] = n_new[:, i]

    # VIEWPOINT is (tx,ty,tz,qw,qx,qy,qz) in the PCD standard.
    viewpoint = np.asarray(pc.metadata.viewpoint, dtype=np.float64)
    pos = T[:3, :3] @ viewpoint[:3] + T[:3, 3]
    q_rotation = rotation_to_quat_wxyz(T[:3, :3])
    q_original = viewpoint[3:]
    q_new = quaternion_multiply_wxyz(q_rotation, q_original)
    q_new /= np.linalg.norm(q_new)
    pc.metadata = pc.metadata.derive(viewpoint=tuple([*pos, *q_new]))

    target.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so interruptions do not create partial PCDs.
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".pcd", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        pc.save(tmp_path, encoding=encoding)
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return int(np.count_nonzero(valid))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing input PCD files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Separate directory for transformed PCDs")
    parser.add_argument("--transform", type=Path, required=True, help="Text file holding a 4x4 source-to-target transform")
    parser.add_argument("--inverse", action="store_true", help="Invert the supplied transform before applying")
    parser.add_argument("--recursive", action="store_true", help="Include subdirectories and preserve their layout")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing files in the output directory")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be processed without writing")
    parser.add_argument("--encoding", choices=("binary_compressed", "binary", "ascii"),
                        default="binary_compressed", help="Output PCD encoding (default: binary_compressed)")
    args = parser.parse_args()

    src_dir = args.input_dir.expanduser().resolve()
    dst_dir = args.output_dir.expanduser().resolve()
    if not src_dir.is_dir():
        parser.error(f"Input directory does not exist: {src_dir}")
    if src_dir == dst_dir:
        parser.error("Input and output directories must be different to protect the originals")
    if args.recursive and dst_dir.is_relative_to(src_dir):
        parser.error("With --recursive, output directory must not be inside input directory")
    T = load_transform(args.transform.expanduser(), invert=args.inverse)
    files = sorted(p for p in (src_dir.rglob("*") if args.recursive else src_dir.iterdir())
                   if p.is_file() and p.suffix.lower() == ".pcd")
    if not files:
        print("No .pcd files found.")
        return 1

    print(f"Files: {len(files)}\nInput: {src_dir}\nOutput: {dst_dir}")
    print("Applying transform (source -> target):\n", np.array2string(T, precision=6))
    succeeded = skipped = failed = 0
    for i, source in enumerate(files, start=1):
        target = dst_dir / source.relative_to(src_dir)
        if target.exists() and not args.overwrite:
            print(f"[{i}/{len(files)}] SKIP existing: {target}")
            skipped += 1
            continue
        if args.dry_run:
            print(f"[{i}/{len(files)}] WOULD TRANSFORM {source} -> {target}")
            continue
        try:
            count = transform_cloud(source, target, T, Encoding(args.encoding))
            print(f"[{i}/{len(files)}] OK {source.name} -> {target} ({count} finite XYZ points)")
            succeeded += 1
        except Exception as exc:
            failed += 1
            print(f"[{i}/{len(files)}] ERROR {source}: {exc}", file=sys.stderr)
    print(f"Finished: {succeeded} transformed, {skipped} skipped, {failed} errors")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
