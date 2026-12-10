#!/usr/bin/env python3
"""Build a 3D scene map using sequential scan-to-submap ICP.

Supports timestamp-named or sequentially-named .pcd and .ply files (e.g.,
1700000000.5.pcd, 1.ply, cloud1.ply).

By default, assumes every cloud is in one consistent local *sensor* coordinate
convention: ICP estimates its pose relative to the first scan, then fuses
aligned scans. With --world-frame, assumes scans are already pre-aligned in
the global world coordinate frame and refines residual drift against a sliding
local submap.

Outputs:
  global_map.pcd      Voxel-downsampled accumulated point cloud
  trajectory.tum      Timestamp tx ty tz qx qy qz qw (successful scans)
  trajectory.csv      Every scan, its pose, ICP scores, and success flag
  poses.npz           All 4x4 transforms, timestamps, quality, success flags

Example (local sensor-frame radar):
  python build_radar_icp_map.py \
    --radar-dir starlake_tower/radar/enhanced_fov \
    --output-dir outputs/starlake_radar_icp \
    --voxel 0.5 --map-voxel 0.35 --visualize

Example (world-frame iPhone RTAB-Map PLY scans):
  python build_radar_icp_map.py \
    --radar-dir inputs/fw2 \
    --output-dir outputs/fw2 \
    --world-frame \
    --coarse-voxel 0.25 --medium-voxel 0.12 --voxel 0.05 --map-voxel 0.03 \
    --coarse-distance 0.5 --medium-distance 0.25 --fine-distance 0.1 \
    --method point-to-plane --min-fitness 0.15 --visualize
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import csv
import math
from pathlib import Path
import re

import numpy as np
import open3d as o3d

SUPPORTED_EXTENSIONS = {".pcd", ".ply"}
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      "--radar-dir",
      type=Path,
      required=True,
      help="Folder with timestamp- or sequentially-named PCD/PLY files",
  )
  parser.add_argument(
      "--output-dir", type=Path, default=Path("outputs/radar_icp_map")
  )
  parser.add_argument(
      "--world-frame",
      action="store_true",
      help=(
          "Input clouds are already pre-aligned in the global world frame"
          " (e.g. RTAB-Map world exports)"
      ),
  )
  parser.add_argument(
      "--voxel",
      type=float,
      default=0.5,
      help="Downsampling voxel size for ICP [m] (default: 0.5)",
  )
  parser.add_argument(
      "--map-voxel",
      type=float,
      default=0.35,
      help="Final mapping downsampling voxel [m] (default: 0.35)",
  )
  parser.add_argument(
      "--coarse-voxel", type=float, default=1.5, help="First ICP stage voxel [m]"
  )
  parser.add_argument(
      "--medium-voxel",
      type=float,
      default=0.8,
      help="Second ICP stage voxel [m]",
  )
  parser.add_argument(
      "--coarse-distance",
      type=float,
      default=3.0,
      help="First ICP stage max correspondence [m]",
  )
  parser.add_argument(
      "--medium-distance",
      type=float,
      default=1.5,
      help="Second ICP stage max correspondence [m]",
  )
  parser.add_argument(
      "--fine-distance",
      type=float,
      default=0.8,
      help="Final ICP stage max correspondence [m]",
  )
  parser.add_argument(
      "--method",
      choices=("point-to-point", "point-to-plane"),
      default="point-to-point",
      help="ICP metric; point-to-point is safer for sparse radar",
  )
  parser.add_argument(
      "--min-fitness",
      type=float,
      default=0.2,
      help="Reject scan if final ICP fitness is below this",
  )
  parser.add_argument(
      "--max-rmse",
      type=float,
      default=0.65,
      help="Reject scan if final ICP inlier RMSE exceeds this [m]",
  )
  parser.add_argument(
      "--max-step-translation",
      type=float,
      default=2.0,
      help="Reject a pose jump exceeding this distance [m]",
  )
  parser.add_argument(
      "--max-step-rotation-deg",
      type=float,
      default=25.0,
      help="Reject a rotation jump exceeding this angle [deg]",
  )
  parser.add_argument(
      "--keyframe-translation",
      type=float,
      default=0.65,
      help="Add a keyframe after this translation [m]",
  )
  parser.add_argument(
      "--keyframe-rotation-deg",
      type=float,
      default=6.0,
      help="Add a keyframe after this rotation [deg]",
  )
  parser.add_argument(
      "--keyframe-max-frames",
      type=int,
      default=15,
      help="Force a keyframe at least every N accepted frames",
  )
  parser.add_argument(
      "--local-window",
      type=int,
      default=12,
      help="Number of recent keyframes in ICP submap",
  )
  parser.add_argument(
      "--map-every",
      type=int,
      default=3,
      help="Fuse one of every N accepted scans into final map (1 = all)",
  )
  parser.add_argument(
      "--min-points",
      type=int,
      default=25,
      help="Reject scans with fewer than this many points after downsampling",
  )
  parser.add_argument(
      "--min-range",
      type=float,
      default=0.0,
      help="Exclude points closer than this radius [m] (ignored in --world-frame)",
  )
  parser.add_argument(
      "--max-range",
      type=float,
      default=0.0,
      help=(
          "Exclude points beyond radius [m], 0 disables (ignored in"
          " --world-frame)"
      ),
  )
  parser.add_argument(
      "--frame-step", type=int, default=1, help="Read every Nth input frame"
  )
  parser.add_argument(
      "--start",
      type=int,
      default=0,
      help="First input index in numeric/timestamp order",
  )
  parser.add_argument(
      "--limit",
      type=int,
      default=0,
      help="Maximum number of input frames (0 means all)",
  )
  parser.add_argument(
      "--log-every",
      type=int,
      default=10,
      help="Print mapping progress every N frames",
  )
  parser.add_argument(
      "--visualize",
      action="store_true",
      help="Display final map and trajectory in an Open3D desktop window",
  )
  parser.add_argument(
        "--no-icp",
        action="store_true",
        help=(
            "Skip ICP registration and directly fuse pre-aligned world-frame"
            " clouds"
        ),
    )
  args = parser.parse_args()

  positive_names = (
      "voxel",
      "map_voxel",
      "coarse_voxel",
      "medium_voxel",
      "coarse_distance",
      "medium_distance",
      "fine_distance",
      "max_rmse",
      "max_step_translation",
      "max_step_rotation_deg",
      "keyframe_translation",
      "keyframe_rotation_deg",
  )
  for name in positive_names:
    if getattr(args, name) <= 0:
      parser.error(f"--{name.replace('_', '-')} must be positive")
  for name in (
      "keyframe_max_frames",
      "local_window",
      "map_every",
      "min_points",
      "frame_step",
      "log_every",
  ):
    if getattr(args, name) < 1:
      parser.error(f"--{name.replace('_', '-')} must be at least 1")
  if (
      args.start < 0
      or args.limit < 0
      or args.min_range < 0
      or args.max_range < 0
  ):
    parser.error("--start, --limit and range limits cannot be negative")
  if args.max_range and args.max_range <= args.min_range:
    parser.error("--max-range must exceed --min-range")
  if not 0 <= args.min_fitness <= 1:
    parser.error("--min-fitness must be in [0,1]")
  return args


def get_scan_paths(
    directory: Path, start: int, step: int, limit: int
) -> list[tuple[str, Path]]:
  if not directory.is_dir():
    raise ValueError(f"Not a directory: {directory}")
  result: list[tuple[float, str, Path]] = []
  for path in directory.iterdir():
    if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
      continue
    matches = NUMBER_RE.findall(path.stem)
    if not matches:
      continue
    stamp = float(matches[-1])
    if np.isfinite(stamp):
      clean_stamp = matches[-1]
      result.append((stamp, clean_stamp, path))

  result.sort(key=lambda entry: (entry[0], entry[2].name))
  sliced = [(clean_stamp, path) for _, clean_stamp, path in result[start::step]]
  if limit:
    sliced = sliced[:limit]
  if not sliced:
    raise ValueError(
        "No numeric/sequential .pcd or .ply files were found in the selected"
        " range"
    )
  return sliced


def cloud_from_xyz(xyz: np.ndarray) -> o3d.geometry.PointCloud:
  cloud = o3d.geometry.PointCloud()
  cloud.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
  return cloud


def load_scan(
    path: Path, min_range: float, max_range: float, voxel: float
) -> o3d.geometry.PointCloud:
  cloud = o3d.io.read_point_cloud(
      str(path), remove_nan_points=True, remove_infinite_points=True
  )
  points = np.asarray(cloud.points)
  if len(points) == 0:
    return cloud
  if min_range > 0 or max_range > 0:
    distances = np.linalg.norm(points, axis=1)
    valid = np.isfinite(distances) & (distances >= min_range)
    if max_range > 0:
      valid &= distances <= max_range
    if not np.all(valid):
      has_colors = cloud.has_colors()
      colors = np.asarray(cloud.colors)[valid] if has_colors else None
      cloud = cloud_from_xyz(points[valid])
      if colors is not None:
        cloud.colors = o3d.utility.Vector3dVector(colors)
  if len(cloud.points) and voxel > 0:
    cloud = cloud.voxel_down_sample(voxel)
  return cloud


def rotation_angle_deg(R: np.ndarray) -> float:
  cosine = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
  return math.degrees(math.acos(cosine))


def pose_change(
    reference: np.ndarray, candidate: np.ndarray
) -> tuple[float, float]:
  relative = np.linalg.inv(reference) @ candidate
  return (
      float(np.linalg.norm(relative[:3, 3])),
      rotation_angle_deg(relative[:3, :3]),
  )


def transformed(
    cloud: o3d.geometry.PointCloud, T: np.ndarray
) -> o3d.geometry.PointCloud:
  return copy.deepcopy(cloud).transform(T)


def union_clouds(
    clouds: list[o3d.geometry.PointCloud], voxel: float
) -> o3d.geometry.PointCloud:
  pts = [np.asarray(c.points) for c in clouds if len(c.points)]
  if not pts:
    return o3d.geometry.PointCloud()
  out = cloud_from_xyz(np.concatenate(pts, axis=0))
  return out.voxel_down_sample(voxel)


def estimate_normals(cloud: o3d.geometry.PointCloud, radius: float) -> None:
  cloud.estimate_normals(
      o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
  )


def register_multiscale(
    source: o3d.geometry.PointCloud,
    targets: list[o3d.geometry.PointCloud],
    cfg: argparse.Namespace,
    initial: np.ndarray,
):
  """Return final registration result; its transform maps scan -> world map."""
  stage_voxels = (cfg.coarse_voxel, cfg.medium_voxel, cfg.voxel)
  stage_distances = (cfg.coarse_distance, cfg.medium_distance, cfg.fine_distance)
  stage_iterations = (45, 35, 40)
  pose = initial.copy()
  result = None

  for voxel, distance, iterations, target in zip(
      stage_voxels, stage_distances, stage_iterations, targets
  ):
    src = source.voxel_down_sample(voxel)
    if (
        len(src.points) < cfg.min_points // 2
        or len(target.points) < cfg.min_points // 2
    ):
      raise ValueError("Too few points at an ICP scale")
    if cfg.method == "point-to-plane":
      if not target.has_normals():
        estimate_normals(target, max(2.5 * voxel, 1.5 * distance))
      estimation = (
          o3d.pipelines.registration.TransformationEstimationPointToPlane()
      )
    else:
      estimation = (
          o3d.pipelines.registration.TransformationEstimationPointToPoint()
      )
    result = o3d.pipelines.registration.registration_icp(
        src,
        target,
        distance,
        pose,
        estimation,
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=iterations
        ),
    )
    pose = np.asarray(result.transformation, dtype=np.float64)
  return result


def quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
  R = np.asarray(rotation, dtype=np.float64)
  q = np.empty(4, dtype=np.float64)  # x, y, z, w
  trace = float(np.trace(R))
  if trace > 0.0:
    scale = math.sqrt(trace + 1.0) * 2.0
    q[:] = [
        (R[2, 1] - R[1, 2]) / scale,
        (R[0, 2] - R[2, 0]) / scale,
        (R[1, 0] - R[0, 1]) / scale,
        0.25 * scale,
    ]
  else:
    i = int(np.argmax(np.diag(R)))
    if i == 0:
      scale = math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
      q[:] = [
          0.25 * scale,
          (R[0, 1] + R[1, 0]) / scale,
          (R[0, 2] + R[2, 0]) / scale,
          (R[2, 1] - R[1, 2]) / scale,
      ]
    elif i == 1:
      scale = math.sqrt(max(0.0, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
      q[:] = [
          (R[0, 1] + R[1, 0]) / scale,
          0.25 * scale,
          (R[1, 2] + R[2, 1]) / scale,
          (R[0, 2] - R[2, 0]) / scale,
      ]
    else:
      scale = math.sqrt(max(0.0, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
      q[:] = [
          (R[0, 2] + R[2, 0]) / scale,
          (R[1, 2] + R[2, 1]) / scale,
          0.25 * scale,
          (R[1, 0] - R[0, 1]) / scale,
      ]
  return q / np.linalg.norm(q)


def write_outputs(
    output_dir: Path,
    records: list[dict],
    map_points: list[np.ndarray],
    map_colors: list[np.ndarray],
    map_voxel: float,
    visualize: bool,
    world_frame: bool,
) -> None:
  output_dir.mkdir(parents=True, exist_ok=True)
  csv_path = output_dir / "trajectory.csv"
  tum_path = output_dir / "trajectory.tum"
  npz_path = output_dir / "poses.npz"
  map_path = output_dir / "global_map.pcd"

  fields = [
      "timestamp",
      "file",
      "accepted",
      "fitness",
      "rmse",
      "status",
      "tx",
      "ty",
      "tz",
      "qx",
      "qy",
      "qz",
      "qw",
  ]
  with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for entry in records:
      writer.writerow({key: entry[key] for key in fields})

  with tum_path.open("w") as handle:
    handle.write("# timestamp tx ty tz qx qy qz qw\n")
    for entry in records:
      if entry["accepted"]:
        handle.write(
            " ".join(
                str(entry[key])
                for key in (
                    "timestamp",
                    "tx",
                    "ty",
                    "tz",
                    "qx",
                    "qy",
                    "qz",
                    "qw",
                )
            )
            + "\n"
        )

  np.savez_compressed(
      npz_path,
      timestamps=np.asarray([float(r["timestamp"]) for r in records]),
      poses=np.stack([r["pose"] for r in records]),
      accepted=np.asarray([r["accepted"] for r in records], dtype=np.bool_),
      fitness=np.asarray([r["fitness"] for r in records]),
      rmse=np.asarray([r["rmse"] for r in records]),
  )

  global_map = cloud_from_xyz(np.concatenate(map_points, axis=0))
  if map_colors and len(map_colors) == len(map_points):
    global_map.colors = o3d.utility.Vector3dVector(
        np.concatenate(map_colors, axis=0)
    )
  global_map = global_map.voxel_down_sample(map_voxel)

  if not o3d.io.write_point_cloud(
      str(map_path), global_map, write_ascii=False, compressed=True
  ):
    raise OSError(f"Failed to write map: {map_path}")
  print(f"\nSaved map: {map_path} ({len(global_map.points):,} points)")
  print(f"Saved poses: {csv_path}, {tum_path}, {npz_path}")
  print(
      f"Accepted {sum(int(r['accepted']) for r in records)}/{len(records)}"
      " scans"
  )

  if visualize:
    if not global_map.has_colors():
      global_map.paint_uniform_color([0.75, 0.80, 0.86])
    geometries = [
        global_map,
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0),
    ]
    if not world_frame:
      successful = np.asarray(
          [r["pose"][:3, 3] for r in records if r["accepted"]]
      )
      if len(successful) > 1:
        trajectory = o3d.geometry.LineSet()
        trajectory.points = o3d.utility.Vector3dVector(successful)
        trajectory.lines = o3d.utility.Vector2iVector(
            np.column_stack(
                (np.arange(len(successful) - 1), np.arange(1, len(successful)))
            )
        )
        trajectory.paint_uniform_color([1.0, 0.25, 0.05])
        geometries.append(trajectory)
    o3d.visualization.draw_geometries(
        geometries, window_name="ICP Global Map"
    )


def main() -> None:
  args = parse_args()
  paths = get_scan_paths(args.radar_dir, args.start, args.frame_step, args.limit)
  print(f"Input: {len(paths)} scans from {args.radar_dir}")
  if args.world_frame:
    print(
        "Mode: world-frame (clouds already globally aligned; refining residual"
        " drift)"
    )
  else:
    print(
        "Mode: local sensor-frame (each scan uses identical sensor axes ->"
        " world submap)"
    )

  keyframes: deque[o3d.geometry.PointCloud] = deque(maxlen=args.local_window)
  local_targets = []
  last_pose = np.eye(4, dtype=np.float64)
  last_keyframe_pose = last_pose.copy()
  since_keyframe = 0
  accepted_count = 0
  records = []
  map_points = []
  map_colors = []

  min_r = 0.0 if args.world_frame else args.min_range
  max_r = 0.0 if args.world_frame else args.max_range

  for index, (timestamp, path) in enumerate(paths):
    scan = load_scan(path, min_r, max_r, args.voxel)
    pose = last_pose.copy()
    fitness = float("nan")
    rmse = float("nan")
    accepted = False
    status = ""

    if len(scan.points) < args.min_points:
          status = f"too few points ({len(scan.points)})"
    elif args.no_icp or not keyframes:
          accepted = True
          pose = np.eye(4, dtype=np.float64)
          status = "world-direct" if args.no_icp else "origin"
          fitness, rmse = 1.0, 0.0
    else:
          try:
            init_pose = last_pose if args.world_frame else last_pose
            result = register_multiscale(scan, local_targets, args, init_pose)
            candidate = np.asarray(result.transformation, dtype=np.float64)
            fitness, rmse = float(result.fitness), float(result.inlier_rmse)
            translation, rotation = pose_change(last_pose, candidate)
            if args.world_frame:
              drift_t, drift_r = pose_change(np.eye(4), candidate)
            else:
              drift_t, drift_r = 0.0, 0.0

            if not np.all(np.isfinite(candidate)):
              status = "invalid transform"
            elif fitness < args.min_fitness:
              status = f"low fitness ({fitness:.3f})"
            elif not np.isfinite(rmse) or rmse > args.max_rmse:
              status = f"high RMSE ({rmse:.3f})"
            elif translation > args.max_step_translation:
              status = f"large translation ({translation:.2f}m)"
            elif rotation > args.max_step_rotation_deg:
              status = f"large rotation ({rotation:.1f}deg)"
            elif args.world_frame and (drift_t > 0.75 or drift_r > 15.0):
              status = f"excessive world drift ({drift_t:.2f}m, {drift_r:.1f}deg)"
            else:
              accepted = True
              pose = candidate
              status = "ok"
          except (RuntimeError, ValueError) as exc:
            status = f"ICP error: {exc}"

    if accepted:
      last_pose = pose.copy()
      accepted_count += 1
      since_keyframe += 1
      aligned = transformed(scan, pose)
      delta_t, delta_r = pose_change(last_keyframe_pose, pose)
      max_kf_gap = 3 if args.world_frame else args.keyframe_max_frames
      needs_keyframe = (
          not keyframes
          or delta_t >= args.keyframe_translation
          or delta_r >= args.keyframe_rotation_deg
          or since_keyframe >= max_kf_gap
      )
      if needs_keyframe:
        keyframes.append(aligned)
        local_map = union_clouds(list(keyframes), args.voxel)
        local_targets = [
            local_map.voxel_down_sample(v)
            for v in (args.coarse_voxel, args.medium_voxel, args.voxel)
        ]
        last_keyframe_pose = pose.copy()
        since_keyframe = 0
      if (accepted_count - 1) % args.map_every == 0:
        map_points.append(np.asarray(aligned.points).copy())
        if aligned.has_colors():
          map_colors.append(np.asarray(aligned.colors).copy())

    qx, qy, qz, qw = quaternion_xyzw(pose[:3, :3])
    records.append(
        dict(
            timestamp=timestamp,
            file=path.name,
            accepted=accepted,
            fitness=fitness,
            rmse=rmse,
            status=status,
            tx=float(pose[0, 3]),
            ty=float(pose[1, 3]),
            tz=float(pose[2, 3]),
            qx=float(qx),
            qy=float(qy),
            qz=float(qz),
            qw=float(qw),
            pose=pose.copy(),
        )
    )
    if (
        index == 0
        or (index + 1) % args.log_every == 0
        or not accepted
        or index + 1 == len(paths)
    ):
      status_word = "OK" if accepted else "SKIP"
      print(
          f"[{index+1:>5}/{len(paths)}] {status_word:4s} "
          f"fitness={fitness:.3f} rmse={rmse:.3f} "
          f"xyz=({pose[0,3]:.2f}, {pose[1,3]:.2f}, {pose[2,3]:.2f}) "
          f"keyframes={len(keyframes)} {status}",
          flush=True,
      )

  if not map_points:
    raise RuntimeError("No scans accepted; there is no map to write")
  write_outputs(
      args.output_dir,
      records,
      map_points,
      map_colors,
      args.map_voxel,
      args.visualize,
      args.world_frame,
  )


if __name__ == "__main__":
  try:
    main()
  except (OSError, RuntimeError, ValueError) as exc:
    raise SystemExit(f"Error: {exc}") from exc