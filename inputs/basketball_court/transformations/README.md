# Sensor extrinsics — 20230920/data1

Converted from the supplied ROS `tf/static_transform_publisher` launch XML.
Translations are **meters**; quaternions are **qx qy qz qw**; 4x4 matrices are row-major text, one row per line, and map a point from the frame in the *right* side of the filename to the frame on the *left*:

    p_left = T_left_right @ [p_right_x, p_right_y, p_right_z, 1]

The XML uses `Body_T_Xt32` as the node name, but its actual child frame is `PandarXT-32`. File names follow the actual frame name.

## Most useful files

- `T_body_lidar.txt` = `T_body_PandarXT-32.txt` (Pandar LiDAR -> base_link)
- `T_body_radar.txt` = `T_body_oculii.txt` (oculii -> base_link, default convenience alias)
- `T_body_oculii_native.txt` (oculii_native -> base_link)
- `T_body_x36d.txt` (x36d -> base_link)
- `T_PandarXT-32_oculii.txt` (oculii -> Pandar LiDAR coordinates)
- `T_PandarXT-32_oculii_native.txt` (oculii_native -> Pandar LiDAR coordinates)
- `T_PandarXT-32_x36d.txt` (x36d -> Pandar LiDAR coordinates)

## Usage with `visualize_radar_lidar.py`

Direct matrix (best if PCD xyz values are in `oculii` frame):

    python visualize_radar_lidar.py --lidar lidar.pcd --radar radar.pcd --T-lidar-radar T_PandarXT-32_oculii.txt

If PCD xyz values are in the **native** radar frame `oculii_native`:

    python visualize_radar_lidar.py --lidar lidar.pcd --radar radar.pcd --T-lidar-radar T_PandarXT-32_oculii_native.txt

Or compose both sensor-to-body matrices automatically:

    python visualize_radar_lidar.py --lidar lidar.pcd --radar radar.pcd --T-body-lidar T_body_PandarXT-32.txt --T-body-radar T_body_oculii.txt

**Critical:** `oculii` and `oculii_native` are different frame orientations despite identical translations. Determine the coordinate frame used by the radar PCD producer (the ROS header `frame_id`, the recording documentation, or point-axis conventions). An incorrect choice gives apparently rotated/mirrored alignment. If the LiDAR PCD is already transformed into `base_link` rather than native Pandar coordinates, use a corresponding body-frame transform instead. These are rigid extrinsics only; they do NOT perform timestamp alignment or motion compensation.

## Additional files

The package includes the 8 original parent-to-child ROS transforms, all eight frame-to-base compositions, and three radar-to-Pandar transforms. Matrices were checked for orthonormal rotations, determinant +1 and composition consistency.
