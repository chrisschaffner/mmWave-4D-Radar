#!/usr/bin/env python3
"""Interactive playback of timestamped LiDAR and radar PCD files (Open3D).

Pairs each LiDAR scan to its nearest radar scan by filename timestamp,
optionally applies radar->LiDAR extrinsics, then updates two clouds in one
Open3D window while keeping the camera pose fixed.

Example:
    python play_radar_lidar_sequence.py \
        --lidar-dir data/lidar --radar-dir data/radar/pcl \
        --transform T_PandarXT-32_oculii.txt --max-delta-ms 80

No --transform: both point clouds are displayed in their original frames.
The script does NOT estimate ego-motion, compensate for time offsets, or
transform the clouds into a world frame. --radar-offset-ms shifts timestamps
for *matching only*, not the measured 3D points.

Keys (click the 3D window to focus it):
  SPACE        Play/pause
  D / RIGHT    Next matched pair (pauses)
  A / LEFT     Previous matched pair (pauses)
  = or +       Faster
  -            Slower
  Q or ESC     Close viewer
Mouse drag: rotate; wheel: zoom; Ctrl + drag: pan.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np


@dataclass(frozen=True)
class Pair:
    lidar_path: Path
    radar_path: Path
    lidar_time: float
    radar_time: float       # original radar timestamp
    delta_ms: float        # radar time + optional offset - LiDAR time


def timestamped_pcds(directory: Path) -> list[tuple[float, Path]]:
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    result = []
    skipped = 0
    for path in directory.glob("*.pcd"):
        try:
            ts = float(path.stem)
        except ValueError:
            skipped += 1
            continue
        if not np.isfinite(ts):
            skipped += 1
            continue
        result.append((ts, path))
    result.sort(key=lambda pair: pair[0])
    if not result:
        raise ValueError(
            f"No timestamp-named .pcd files in {directory}. "
            "Filenames must look like 1695213778.120262306.pcd"
        )
    if skipped:
        print(f"[warning] Skipped {skipped} file(s) with nonnumeric names in {directory}")
    return result


def match_pairs(
    lidars: list[tuple[float, Path]],
    radars: list[tuple[float, Path]],
    max_delta_ms: float,
    radar_offset_ms: float,
) -> list[Pair]:
    adjusted_times = [t + radar_offset_ms / 1000.0 for t, _ in radars]
    matches = []
    for t_lidar, lidar_path in lidars:
        i = bisect_left(adjusted_times, t_lidar)
        candidate_indices = (i - 1, i)
        nearest = min(
            (j for j in candidate_indices if 0 <= j < len(radars)),
            key=lambda j: abs(adjusted_times[j] - t_lidar),
        )
        delta_ms = (adjusted_times[nearest] - t_lidar) * 1000.0
        if abs(delta_ms) <= max_delta_ms:
            t_radar, radar_path = radars[nearest]
            matches.append(Pair(lidar_path, radar_path, t_lidar, t_radar, delta_ms))
    return matches


def read_transform(path: Path | None, inverse: bool) -> np.ndarray:
    if path is None:
        if inverse:
            raise ValueError("--inverse requires --transform")
        print("[info] No transform supplied: radar coordinates are unchanged.")
        return np.eye(4)
    if not path.is_file():
        raise ValueError(f"Transformation file does not exist: {path}")
    if path.suffix.lower() == ".npy":
        T = np.load(path)
    else:
        try:
            T = np.loadtxt(path, delimiter="," if path.suffix.lower() == ".csv" else None)
        except ValueError:
            T = np.loadtxt(path, delimiter=",")
    if T.shape == (3, 4):
        T = np.vstack((T, [0, 0, 0, 1]))
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("Transformation must be a finite 4x4 (or 3x4) matrix")
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("Invalid homogeneous transformation last row")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) <= 0:
        raise ValueError("Transform rotation is not approximately orthonormal")
    return np.linalg.inv(T) if inverse else T


def load_cloud(path: Path, color: tuple[float, float, float], voxel_size: float):
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(
        str(path), remove_nan_points=True, remove_infinite_points=True
    )
    if pcd.is_empty():
        raise ValueError(f"No valid XYZ points found in {path}")
    if voxel_size:
        pcd = pcd.voxel_down_sample(voxel_size)
    pcd.paint_uniform_color(color)
    return pcd


def update_in_place(target, source):
    """Keep the Open3D geometry instance registered with the visualizer."""
    import open3d as o3d
    target.points = o3d.utility.Vector3dVector(np.asarray(source.points))
    target.colors = o3d.utility.Vector3dVector(np.asarray(source.colors))
    if source.has_normals():
        target.normals = o3d.utility.Vector3dVector(np.asarray(source.normals))
    else:
        target.normals = o3d.utility.Vector3dVector(np.empty((0, 3)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lidar-dir", required=True, type=Path, help="Folder of timestamped LiDAR PCD files")
    parser.add_argument("--radar-dir", required=True, type=Path, help="Folder of timestamped radar PCD files")
    parser.add_argument("--transform", "--T-lidar-radar", type=Path, help="4x4 matrix mapping radar XYZ into LiDAR XYZ")
    parser.add_argument("--inverse", action="store_true", help="Invert the supplied transform")
    parser.add_argument("--max-delta-ms", type=float, default=80.0, help="Largest accepted radar/LiDAR timestamp difference [ms] (default: 80)")
    parser.add_argument("--radar-offset-ms", type=float, default=0.0, help="Add an estimated offset to RADAR filename times for pairing [ms]")
    parser.add_argument("--lidar-voxel", type=float, default=0.05, help="LiDAR downsample voxel [m], 0 disables (default: 0.05)")
    parser.add_argument("--radar-voxel", type=float, default=0.0, help="Radar downsample voxel [m], 0 disables")
    parser.add_argument("--fps", type=float, default=5.0, help="Playback frames per second (default: 5)")
    parser.add_argument("--realtime", action="store_true", help="Use LiDAR timestamps to pace playback, instead of fixed --fps")
    parser.add_argument("--max-gap", type=float, default=0.5, help="Cap pauses between timestamps in --realtime mode (s)")
    parser.add_argument("--speed", type=float, default=1.0, help="Initial playback speed multiplier (default: 1)")
    parser.add_argument("--start", type=int, default=0, help="Zero-based starting paired frame index")
    parser.add_argument("--limit", type=int, default=0, help="Max matched pairs to include (0 = all)")
    parser.add_argument("--paused", action="store_true", help="Start paused")
    parser.add_argument("--loop", action="store_true", help="Loop at the end")
    parser.add_argument("--point-size", type=float, default=3.0, help="Point size for both clouds (legacy Open3D viewer)")
    parser.add_argument("--no-axes", action="store_true", help="Do not draw coordinate axes")
    args = parser.parse_args(argv)
    if args.fps <= 0 or args.speed <= 0 or args.max_gap <= 0 or args.point_size <= 0:
        parser.error("--fps, --speed, --max-gap, and --point-size must be positive")
    if args.lidar_voxel < 0 or args.radar_voxel < 0 or args.max_delta_ms < 0:
        parser.error("Voxel sizes and --max-delta-ms must be nonnegative")
    if args.start < 0 or args.limit < 0:
        parser.error("--start and --limit must be nonnegative")
    return args


def main(argv=None):
    import open3d as o3d

    args = parse_args(argv)
    T = read_transform(args.transform, args.inverse)
    lidars = timestamped_pcds(args.lidar_dir)
    radars = timestamped_pcds(args.radar_dir)
    pairs = match_pairs(lidars, radars, args.max_delta_ms, args.radar_offset_ms)
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        raise ValueError(
            f"No matching LiDAR/radar timestamps within {args.max_delta_ms:g} ms. "
            "Try --max-delta-ms 150 or inspect timestamps."
        )
    if args.start >= len(pairs):
        raise ValueError(f"--start {args.start} is outside 0..{len(pairs)-1}")
    print(f"Found {len(lidars)} LiDAR scans, {len(radars)} radar scans, {len(pairs)} matched pairs.")
    print("Radar to LiDAR transformation:\n", np.array2string(T, precision=5, suppress_small=True))
    print("Controls: SPACE play/pause | A/D or left/right step | +/- speed | Q close")
    print("Click the Open3D window before using keyboard controls.\n")

    def read_pair(index):
        pair = pairs[index]
        lidar = load_cloud(pair.lidar_path, (0.72, 0.77, 0.82), args.lidar_voxel)
        radar = load_cloud(pair.radar_path, (1.0, 0.18, 0.10), args.radar_voxel)
        radar.transform(T)
        return lidar, radar

    idx = args.start
    lidar_geometry, radar_geometry = read_pair(idx)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(window_name="LiDAR + Radar Sequence Playback", width=1280, height=800):
        raise RuntimeError("Could not create the Open3D window")
    try:
        vis.add_geometry(lidar_geometry)
        vis.add_geometry(radar_geometry, reset_bounding_box=False)
        if not args.no_axes:
            vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.6), reset_bounding_box=False)
        opt = vis.get_render_option()
        opt.point_size = args.point_size
        opt.background_color = np.asarray([0.07, 0.09, 0.12])

        state = {"index": idx, "playing": not args.paused, "speed": args.speed,
                 "dirty": False, "last_update": time.monotonic()}

        def status():
            pair = pairs[state["index"]]
            mode = "PLAY" if state["playing"] else "PAUSE"
            print(
                f"\r[{mode}] frame {state['index']+1}/{len(pairs)}  "
                f"LiDAR={pair.lidar_time:.6f}  Radar={pair.radar_time:.6f}  "
                f"delta={pair.delta_ms:+.1f}ms  speed={state['speed']:.2f}x  ",
                end="", flush=True,
            )
        status()

        def toggle(_vis):
            state["playing"] = not state["playing"]
            state["last_update"] = time.monotonic()
            status()
            return False

        def step(direction):
            def callback(_vis):
                state["playing"] = False
                state["index"] = max(0, min(len(pairs) - 1, state["index"] + direction))
                state["dirty"] = True
                return False
            return callback

        def change_speed(factor):
            def callback(_vis):
                state["speed"] = max(0.125, min(16.0, state["speed"] * factor))
                state["last_update"] = time.monotonic()
                status()
                return False
            return callback

        vis.register_key_callback(32, toggle)          # SPACE
        vis.register_key_callback(ord("A"), step(-1))
        vis.register_key_callback(ord("D"), step(+1))
        vis.register_key_callback(263, step(-1))        # GLFW LEFT
        vis.register_key_callback(262, step(+1))        # GLFW RIGHT
        vis.register_key_callback(ord("-"), change_speed(0.5))
        vis.register_key_callback(ord("="), change_speed(2.0))
        vis.register_key_callback(334, change_speed(2.0))  # numpad plus
        vis.register_key_callback(333, change_speed(0.5))  # numpad minus

        while vis.poll_events():
            now = time.monotonic()
            if state["playing"] and not state["dirty"]:
                if state["index"] == len(pairs) - 1:
                    if args.loop:
                        state["index"] = 0
                        state["dirty"] = True
                    else:
                        state["playing"] = False
                        status()
                        print("\nReached final frame. Press A or LEFT to step backward.")
                else:
                    if args.realtime:
                        gap = pairs[state["index"] + 1].lidar_time - pairs[state["index"]].lidar_time
                        delay = min(max(0.0, gap), args.max_gap) / state["speed"]
                    else:
                        delay = 1.0 / (args.fps * state["speed"])
                    if now - state["last_update"] >= delay:
                        state["index"] += 1
                        state["dirty"] = True

            if state["dirty"]:
                next_lidar, next_radar = read_pair(state["index"])
                update_in_place(lidar_geometry, next_lidar)
                update_in_place(radar_geometry, next_radar)
                vis.update_geometry(lidar_geometry)
                vis.update_geometry(radar_geometry)
                state["last_update"] = time.monotonic()
                state["dirty"] = False
                status()
            vis.update_renderer()
            time.sleep(0.01)
        print()
    finally:
        vis.destroy_window()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        raise SystemExit(1)
