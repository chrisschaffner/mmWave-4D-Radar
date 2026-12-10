from pathlib import Path
import re
import numpy as np
import open3d as o3d

scan_dir = Path(".")
poses = np.load(
    next(Path("results").glob("*/*_poses.npy"))
)  # loads latest run
files = sorted(
    scan_dir.glob("*.ply"),  # change to *.pcd if needed
    key=lambda p: float(re.findall(r"\d+(?:\.\d+)?", p.stem)[-1]),
)

merged = o3d.geometry.PointCloud()
for path, T in zip(files, poses):
  pcd = o3d.io.read_point_cloud(str(path))
  pcd.transform(T)
  merged += pcd.voxel_down_sample(0.02)

merged = merged.voxel_down_sample(0.02)
o3d.io.write_point_cloud("kiss_icp_merged_map.ply", merged)
print(
    f"Saved kiss_icp_merged_map.ply with {len(merged.points):,} points"
)
