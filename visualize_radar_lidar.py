#!/usr/bin/env python3
"""Visualize LiDAR and radar .pcd clouds in a common LiDAR coordinate frame.

Dependencies (Python 3.11 recommended):
    python -m pip install numpy open3d pyyaml

Supported calibration inputs (choose exactly one):
  1) --T-lidar-radar T_lidar_radar.txt
     A 4x4 (or 3x4) homogeneous matrix mapping RADAR points into LIDAR.
  2) --T-radar-lidar T_radar_lidar.txt
     The reverse matrix; the script inverts it.
  3) --T-body-lidar T_body_lidar.txt --T-body-radar T_body_radar.txt
     Both matrices map sensor coordinates into the same BODY frame.
  4) --snail-indoor-calib calib_config.yaml
     Reads the official SNAIL-Radar-Indoor dataset calibration YAML directly.
  5) --identity
     Explicitly assume that both point clouds are already in the same frame.

Supported matrix formats: .txt, .csv, .npy, .json, .yaml, .yml.
JSON/YAML can hold a 4x4 array, {'matrix': [[...], ...]}, or
{'R': [nine row-major rotation elements], 'T': [tx, ty, tz]}.

Examples:
    python visualize_radar_lidar.py \
        --lidar lidar.pcd --radar radar.pcd \
        --T-lidar-radar T_lidar_radar.txt

    python visualize_radar_lidar.py \
        --lidar lidar.pcd --radar radar.pcd \
        --snail-indoor-calib calib_config.yaml \
        --lidar-voxel 0.05 --save-dir ./aligned

    python visualize_radar_lidar.py \
        --lidar lidar.pcd --radar radar_1.pcd radar_2.pcd \
        --T-body-lidar T_body_lidar.npy \
        --T-body-radar T_body_radar.npy

All clouds must correspond to the same time / pose to overlay correctly.
The extrinsic transform does NOT compensate for sensor motion or time offsets.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np


RADAR_COLORS = [
    (1.00, 0.29, 0.19),  # red-orange
    (1.00, 0.67, 0.12),  # amber
    (0.16, 0.85, 0.83),  # cyan
    (0.77, 0.51, 1.00),  # purple
    (0.53, 0.95, 0.35),  # lime
]


def matrix_from_object(value: object) -> np.ndarray:
    """Extract a homogeneous transform from a simple file structure."""
    if isinstance(value, dict):
        if "R" in value and "T" in value:
            R = np.asarray(value["R"], dtype=float).reshape((3, 3))
            t = np.asarray(value["T"], dtype=float).reshape(3)
            result = np.eye(4)
            result[:3, :3] = R
            result[:3, 3] = t
            return validate_transform(result)
        for key in ("matrix", "transform", "T_lidar_radar", "T_radar_lidar", "data"):
            if key in value:
                return matrix_from_object(value[key])
        raise ValueError(
            "Calibration mapping must contain 'matrix', 'transform', or 'R' and 'T'."
        )

    values = np.asarray(value, dtype=float)
    if values.shape == (4, 4):
        matrix = values
    elif values.shape == (3, 4):
        matrix = np.vstack([values, [0, 0, 0, 1]])
    elif values.size == 16:
        matrix = values.reshape(4, 4)
    elif values.size == 12:
        matrix = np.vstack([values.reshape(3, 4), [0, 0, 0, 1]])
    else:
        raise ValueError(f"Expected a 4x4 or 3x4 matrix, got shape {values.shape}.")
    return validate_transform(matrix)


def validate_transform(T: np.ndarray) -> np.ndarray:
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("Transform must be a finite 4x4 matrix.")
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous last row; expected [0, 0, 0, 1].")
    R = T[:3, :3]
    det = np.linalg.det(R)
    if det <= 0 or not np.allclose(R.T @ R, np.eye(3), atol=0.05):
        raise ValueError("Rotation matrix is not a plausible proper rotation.")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3):
        print("[warning] Rotation matrix is not perfectly orthogonal; check calibration.")
    return T.astype(float, copy=True)


def read_matrix(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".npy":
        value = np.load(path, allow_pickle=False)
    elif ext == ".json":
        value = json.loads(path.read_text())
    elif ext in (".yaml", ".yml"):
        import yaml
        value = yaml.safe_load(path.read_text())
    elif ext in (".txt", ".csv"):
        try:
            value = np.loadtxt(path, delimiter="," if ext == ".csv" else None)
        except ValueError:
            # Allow matrices delimited by commas even in .txt files.
            value = np.loadtxt(path, delimiter=",")
    else:
        raise ValueError(f"Unsupported calibration extension: {ext}")
    return matrix_from_object(value)


def read_snail_indoor_calibration(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """SNAIL-Radar-Indoor config/calib_config.yaml.

    Their published convention is:
      p_body = R_sensor_to_body @ p_sensor + T_sensor_to_body
    """
    import yaml
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    common = cfg.get("common", {})
    try:
        lidar = common["lidar_extrinsics"][0]
        radar = common["radar_extrinsics"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            "Not a SNAIL-Radar-Indoor calibration YAML: expected "
            "common.lidar_extrinsics[0] and common.radar_extrinsics[0]."
        ) from exc
    return matrix_from_object(lidar), matrix_from_object(radar)



def choose_transform(args: argparse.Namespace) -> np.ndarray:
    single_modes = [
        args.T_lidar_radar is not None,
        args.T_radar_lidar is not None,
        args.snail_indoor_calib is not None,
        args.identity,
    ]

    body_mode = (
        args.T_body_lidar is not None
        or args.T_body_radar is not None
    )

    n_modes = sum(single_modes) + int(body_mode)

    # No transformation provided -> identity
    if n_modes == 0:
        print("[info] No calibration supplied: using identity transform.")
        return np.eye(4)

    # Prevent conflicting calibration modes
    if n_modes > 1:
        raise ValueError(
            "Select at most one calibration mode: "
            "--T-lidar-radar, --T-radar-lidar, "
            "--snail-indoor-calib, --identity, or "
            "both --T-body-lidar and --T-body-radar."
        )

    # Determine transformation
    if args.T_lidar_radar is not None:
        T = read_matrix(args.T_lidar_radar)

    elif args.T_radar_lidar is not None:
        T = np.linalg.inv(read_matrix(args.T_radar_lidar))

    elif args.snail_indoor_calib is not None:
        T_B_L, T_B_R = read_snail_indoor_calibration(
            args.snail_indoor_calib
        )
        T = np.linalg.inv(T_B_L) @ T_B_R

    elif body_mode:
        if args.T_body_lidar is None or args.T_body_radar is None:
            raise ValueError(
                "Both body calibration matrices must be supplied."
            )

        T_B_L = read_matrix(args.T_body_lidar)
        T_B_R = read_matrix(args.T_body_radar)
        T = np.linalg.inv(T_B_L) @ T_B_R

    else:
        T = np.eye(4)

    return validate_transform(T)



def load_point_cloud(path: Path):
    import open3d as o3d

    if not path.is_file():
        raise FileNotFoundError(f"PCD file not found: {path}")
    cloud = o3d.io.read_point_cloud(
        str(path), remove_nan_points=True, remove_infinite_points=True
    )
    if cloud.is_empty():
        raise ValueError(
            f"No XYZ points loaded from {path}. Check that it is a valid PCD "
            "with x, y, z fields."
        )
    return cloud


def clip_radar_ranges(cloud, minimum: float, maximum: float | None):
    points = np.asarray(cloud.points)
    ranges = np.linalg.norm(points, axis=1)
    mask = ranges >= minimum
    if maximum is not None:
        mask &= ranges <= maximum
    return cloud.select_by_index(np.flatnonzero(mask).tolist())


def material(point_size: float):
    import open3d as o3d
    result = o3d.visualization.rendering.MaterialRecord()
    result.shader = "defaultUnlit"
    result.point_size = float(point_size)
    return result


def view_clouds(lidar, radars, T_L_R, args):
    import open3d as o3d

    items = [
        {
            "name": "LiDAR (gray)",
            "geometry": lidar,
            "material": material(args.lidar_size),
        }
    ]
    for i, radar in enumerate(radars):
        items.append(
            {
                "name": f"Radar {i + 1} ({args.radar[i].name})",
                "geometry": radar,
                "material": material(args.radar_size),
            }
        )

    if not args.no_axes:
        items.append({
            "name": "LiDAR axes (origin)",
            "geometry": o3d.geometry.TriangleMesh.create_coordinate_frame(
                size=args.axes_size
            ),
        })
        radar_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=args.axes_size
        )
        radar_frame.transform(T_L_R)
        items.append({"name": "Radar axes (in LiDAR frame)", "geometry": radar_frame})

    if args.legacy:
        # Legacy visualizer has simpler controls and one global point size.
        geoms = [x["geometry"] for x in items]
        o3d.visualization.draw_geometries(
            geoms, window_name="Radar / LiDAR alignment", width=1280, height=800
        )
    else:
        # New GUI: named toggleable layers, independent point sizes for radar/LiDAR.
        o3d.visualization.draw(
            items,
            title="Radar / LiDAR alignment (LiDAR frame)",
            width=1280,
            height=800,
            show_ui=True,
            bg_color=(0.06, 0.08, 0.11, 1.0),
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Align radar PCD(s) with a LiDAR PCD and interactively visualize them."
    )
    parser.add_argument("--lidar", type=Path, required=True, help="LiDAR .pcd file")
    parser.add_argument(
        "--radar", type=Path, nargs="+", required=True, help="One or more radar .pcd files"
    )
    parser.add_argument("--T-lidar-radar", type=Path, help="Matrix: p_lidar = T @ p_radar")
    parser.add_argument("--T-radar-lidar", type=Path, help="Reverse matrix, to be inverted")
    parser.add_argument("--T-body-lidar", type=Path, help="Matrix: p_body = T @ p_lidar")
    parser.add_argument("--T-body-radar", type=Path, help="Matrix: p_body = T @ p_radar")
    parser.add_argument(
        "--snail-indoor-calib", type=Path, help="SNAIL-Radar-Indoor calib_config.yaml"
    )
    parser.add_argument("--identity", action="store_true", help="Already same coordinate frame")
    parser.add_argument("--lidar-voxel", type=float, default=0.0, help="LiDAR voxel size in m (0=off)")
    parser.add_argument("--lidar-max-points", type=int, default=0, help="Randomly retain at most N LiDAR points (0=off)")
    parser.add_argument("--radar-min-range", type=float, default=0.0, help="Discard radar points closer than this many metres")
    parser.add_argument("--radar-max-range", type=float, help="Discard radar points farther than this many metres")
    parser.add_argument("--lidar-size", type=float, default=2.0, help="LiDAR point size in GUI")
    parser.add_argument("--radar-size", type=float, default=7.0, help="Radar point size in GUI")
    parser.add_argument("--axes-size", type=float, default=0.5, help="Coordinate axes length in metres")
    parser.add_argument("--no-axes", action="store_true", help="Hide LiDAR and radar coordinate frames")
    parser.add_argument("--legacy", action="store_true", help="Use the classic Open3D viewer")
    parser.add_argument("--save-dir", type=Path, help="Write transformed radar .pcd files here")
    parser.add_argument("--no-show", action="store_true", help="Process/save without opening the GUI")
    args = parser.parse_args(argv)

    if args.lidar_voxel < 0 or args.lidar_max_points < 0:
        parser.error("--lidar-voxel and --lidar-max-points must be nonnegative.")
    if args.radar_min_range < 0 or (args.radar_max_range is not None and args.radar_max_range < args.radar_min_range):
        parser.error("Invalid radar range bounds.")
    if args.radar_size <= 0 or args.lidar_size <= 0 or args.axes_size <= 0:
        parser.error("Display point/axis sizes must be positive.")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        T_L_R = choose_transform(args)
        print("\nT_lidar_radar (maps radar XYZ to LiDAR XYZ):")
        print(np.array2string(T_L_R, precision=6, suppress_small=True))
        print(f"Radar origin in LiDAR frame: {T_L_R[:3, 3].round(4)} m\n")

        import open3d as o3d

        lidar = load_point_cloud(args.lidar)
        lidar_count = len(lidar.points)
        if args.lidar_voxel > 0:
            lidar = lidar.voxel_down_sample(args.lidar_voxel)
        if args.lidar_max_points and len(lidar.points) > args.lidar_max_points:
            rng = np.random.default_rng(0)
            sample = rng.choice(len(lidar.points), size=args.lidar_max_points, replace=False)
            lidar = lidar.select_by_index(sample.tolist())
        lidar.paint_uniform_color((0.75, 0.79, 0.83))
        print(f"LiDAR: {lidar_count:,} points read -> {len(lidar.points):,} displayed")

        if args.save_dir:
            args.save_dir.mkdir(parents=True, exist_ok=True)

        radar_clouds = []
        for i, path in enumerate(args.radar):
            radar = load_point_cloud(path)
            original_count = len(radar.points)
            radar = clip_radar_ranges(radar, args.radar_min_range, args.radar_max_range)
            radar.transform(T_L_R)  # Rigid transform, not frame-by-frame motion compensation.
            radar.paint_uniform_color(RADAR_COLORS[i % len(RADAR_COLORS)])
            print(f"Radar {i + 1}: {original_count:,} points read -> {len(radar.points):,} retained")
            if args.save_dir:
                filename = f"{path.stem}_radar{i + 1}_in_lidar.pcd"
                output_path = args.save_dir / filename
                success = o3d.io.write_point_cloud(str(output_path), radar, write_ascii=False)
                if not success:
                    raise RuntimeError(f"Failed to save {output_path}")
                print(f"  Saved: {output_path}")
            if not radar.is_empty():
                radar_clouds.append(radar)

        if not radar_clouds:
            print("[warning] No radar points remain after filtering.")
        if not args.no_show:
            view_clouds(lidar, radar_clouds, T_L_R, args)
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
