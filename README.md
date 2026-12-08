# mmWave Radar-to-LiDAR Enhancement — StarLake Tower Experiment

> **Status:** Initial research prototype · 3 December 2026  
> **Task:** Predict additional LiDAR-like occupied voxels from sparse 4D radar point clouds, then evaluate the generated geometry through ICP-based odometry and 3D mapping.

This repository investigates learning-based **radar point-cloud enhancement** using paired radar–LiDAR observations. A voxel-based network predicts occupied voxels within the radar field of view (FOV). Predicted voxel centers are added to measured radar returns, and the resulting scans are registered into a cumulative 3D map using ICP.

The first StarLake Tower experiment produces visibly denser scene reconstructions and improves **GNSS-referenced horizontal absolute trajectory error (ATE)** relative to raw radar ICP. However, raw radar remains better on several short-term motion metrics. All results are **preliminary**, and an unseen-sequence evaluation is still needed.

## Contents

- [Pipeline](#pipeline)
- [Experiment configuration](#experiment-configuration)
- [Point-cloud visualizations](#point-cloud-visualizations)
- [Training results](#training-results)
- [ICP and odometry results](#icp-and-odometry-results)
- [Reproducing the experiment](#reproducing-the-experiment)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [Adding more screenshots](#adding-more-screenshots)

## Pipeline

```text
Timestamped raw radar PCDs + paired LiDAR PCDs
                │
                ├── Radar-to-LiDAR extrinsic transform
                │      ↓
                │   Radar PCDs in LiDAR/grid frame
                │      ↓
                └── Voxelization + radar FOV mask
                       ↓
                 VoxelNet occupancy model
                       ↓
              Predicted occupied voxel centers
                       ↓
            Measured radar + generated points
                       ↓
                 Enhanced radar PCDs
                       ↓
               Scan-to-submap ICP
                       ↓
               Global map + trajectory
                       ↓
          LiDAR ICP / GNSS-based comparison
```

The inference stage **retains measured radar points by default** and appends predictions above a probability threshold. The optional `--refine-existing` mode instead filters/snaps measured points; it is **not** enabled by the reproduction commands below.

## Experiment configuration

| Item | Configuration |
|---|---|
| Dataset | StarLake Tower, timestamp-paired radar and LiDAR PCD scans |
| Model | `VoxelNet(3)` defined in `train_radar_enhancer.py` |
| Training script | `train_radar_enhancer_fov.py` |
| Loss | FOV-masked, positive-weighted binary cross-entropy with logits |
| Voxel grid resolution | 0.5 m |
| Radar horizontal FOV | 113° (full angle) |
| Radar vertical FOV | 45° (full angle) |
| Maximum FOV range | 400 m |
| Training / validation split | Chronological 80% / 20% of matched scan pairs |
| Training samples | 1,130 paired scans per epoch (from the run log) |
| Training schedule | 30 epochs configured, AdamW, learning rate `1e-3` |
| Training device | NVIDIA Tesla T4 on Google Colab |
| Inference probability threshold | 0.55 |
| Maximum predicted points per frame | 30,000 |
| Local inference checkpoint | `outputs/radar_fov.pt` |

**Important:** The initial training script processes training scans in their original order; **per-epoch shuffling is proposed for the next experiment**, not part of the results documented here. Exact model architecture and grid extents are determined by `train_radar_enhancer.py`.

## Point-cloud visualizations

### Raw versus enhanced radar ICP maps

The images below show accumulated radar maps obtained by applying ICP separately to raw radar and enhanced radar scans. The relative point-density improvement is visible, but these screenshots **do not quantify geometric accuracy**; the viewer's rendering settings and point sizes may also affect appearance.

| Raw radar ICP | Enhanced radar ICP |
|:--:|:--:|
| ![Accumulated raw radar ICP point cloud](docs/images/raw_radar_icp.jpg) | ![Accumulated enhanced radar ICP point cloud](docs/images/enhanced_radar_icp.jpg) |
| Sparse returns and fragmented surfaces | Denser and more spatially continuous structures |

### Detail of the enhanced radar reconstruction

![Detail view of an enhanced radar ICP map](docs/images/enhanced_radar_map_detail.png)

### Surface reconstruction: exploratory result

The original accumulated point cloud retains more recognizable structural detail than an initial Poisson surface reconstruction (octree depth 11). The Poisson mesh develops smooth blobs and unsupported enclosing surfaces; it **must not** be interpreted as measured geometry.

| Accumulated point cloud | Poisson reconstruction (depth 11) |
|:--:|:--:|
| ![Accumulated point cloud before meshing](docs/images/radar_map_point_cloud.png) | ![Poisson mesh showing oversmoothed artifacts](docs/images/poisson_mesh_depth11.png) |

Ball Pivoting and density-trimmed Poisson reconstruction remain possible follow-up experiments; no validated mesh-quality result is claimed here.

## Training results

Selected epochs from the original **non-shuffled** training run:

| Epoch | Train loss ↓ | Validation loss ↓ | Validation IoU ↑ |
|---:|---:|---:|---:|
| 1 | 0.14895 | 0.25745 | 0.0905 |
| 2 | 0.15066 | 0.26108 | 0.1087 |
| 3 | 0.15170 | 0.26196 | 0.1097 |
| 5 | 0.13883 | 0.23592 | 0.1579 |
| 6 | 0.13551 | 0.23022 | 0.1568 |
| 20 | 0.09882 | 0.27083 | **0.1910** |

**Interpretation.** Validation IoU increased from 0.0905 to 0.1910 by epoch 20 (~111% relative increase). Meanwhile, validation loss at epoch 20 was higher than at epoch 1, so thresholded occupancy agreement improved without a corresponding improvement in the probability-based loss. Precision, recall, and probability calibration should be examined in the next run.

The full epoch-30 validation summary was **not supplied** for this report, so epoch 20 is the **latest reported validation metric**, not necessarily the best or final epoch. The inference pipeline subsequently generated all **2,119** enhanced radar PCDs.

For one reported frame, 1,027 measured points and 519 generated points yielded 1,546 output points (~50.5% more than the input). **More points are not proof of more accurate geometry.**

## ICP and odometry results

Three sequential scan-to-submap ICP trajectories were evaluated over approximately **141.2 seconds**:

- **LiDAR ICP:** `trajectory.csv` — 1,413 poses
- **Enhanced radar ICP:** `trajectory(1).csv` — 2,119 poses
- **Raw radar ICP:** `trajectory(2).csv` — 2,119 poses

These assignments reflect the confirmed upload order: **the second uploaded trajectory is enhanced radar**. ICP registration scores are computed from the reconstruction pipeline itself and must not be interpreted as independent pose accuracy.

### ICP registration diagnostics

| Method | Mean fitness ↑ | Mean inlier RMSE ↓ | Accepted registrations |
|---|---:|---:|---:|
| LiDAR ICP | 0.9862 | 0.198 m | 100% |
| **Enhanced radar ICP** | **0.9461** | **0.231 m** | 100% |
| Raw radar ICP | 0.8968 | 0.265 m | 100% |

The enhanced scans yield higher ICP fitness and lower inlier RMSE than raw scans. Because enhancement adds predicted points, these diagnostics may improve even without greater localization accuracy.

### GNSS-referenced global trajectory accuracy

GNSS latitude/longitude/altitude were converted to a local East–North–Up frame. Non-geographic `(0,0)` coordinates and records with the eighth numeric field other than `0` were excluded in this preliminary evaluation. After restricting to the common trajectory interval, **245 GNSS samples** remained. The interpretation of the eighth field as a fix-quality/status flag is **provisional** and requires dataset-format confirmation.

Each estimated trajectory was independently aligned to GNSS in the horizontal plane using a best-fit **SE(2) rotation and translation, with no scale correction**. The resulting errors are horizontal position ATE relative to the filtered GNSS observations, **not certified ground-truth errors**.

| Method | Horizontal ATE RMSE ↓ | Median ↓ | 95th percentile ↓ |
|---|---:|---:|---:|
| LiDAR ICP | **0.88 m** | **0.90 m** | **1.35 m** |
| **Enhanced radar ICP** | **7.66 m** | **7.28 m** | **11.72 m** |
| Raw radar ICP | 8.93 m | 8.49 m | 12.42 m |

**Preliminary result:** enhanced radar achieves **14.2% lower GNSS-aligned horizontal ATE RMSE** than raw radar (7.66 m versus 8.93 m).

![GNSS and three aligned ICP trajectories with horizontal error by timestamp](docs/images/gnss_trajectory_comparison.png)

![GNSS-aligned horizontal ATE RMSE bar chart](docs/images/gnss_ate_comparison.png)

The underlying aggregate metric file is available at [`docs/results/gnss_metrics.csv`](docs/results/gnss_metrics.csv).

### Short-term GNSS displacement agreement

The following values compare relative **horizontal displacement vectors** over approximately 1-, 5-, and 10-second intervals after global heading alignment. These are **not full SE(3) RPE** values, because the GNSS record does not provide orientation.

| Time interval | LiDAR ICP ↓ | Enhanced radar ICP ↓ | Raw radar ICP ↓ |
|---|---:|---:|---:|
| 1 s | **0.073 m** | 0.518 m | **0.358 m** |
| 5 s | **0.262 m** | 1.782 m | **1.583 m** |
| 10 s | **0.430 m** | 3.149 m | **2.904 m** |

In contrast to global ATE, **raw radar outperforms enhanced radar on these short-term displacement RMSE metrics**. This indicates that the current network's advantage is not uniform across trajectory metrics.

### LiDAR-ICP-referenced trajectory comparison

Using LiDAR ICP as a *reference estimate*, interpolating radar poses to common timestamps, and applying a rigid SE(3) alignment without scale correction:

| Method | ATE RMSE vs LiDAR ↓ | Translational RPE RMSE, 1 s ↓ | 5 s ↓ | 10 s ↓ |
|---|---:|---:|---:|---:|
| **Enhanced radar ICP** | **7.10 m** | 0.418 m | 1.275 m | 2.125 m |
| Raw radar ICP | 8.44 m | **0.250 m** | **0.778 m** | **1.498 m** |

This independent comparison against **LiDAR-based estimates** shows the same qualitative trade-off: better globally aligned shape for enhanced radar, better short-term translation estimates for raw radar. LiDAR ICP is not independently verified ground truth.

## Reproducing the experiment

### Install dependencies

Use a clean Python environment with compatible NumPy, Open3D, PyTorch, PyYAML, and `pypcd4` installations. On Colab, avoid downgrading its preinstalled CUDA-enabled PyTorch with an incompatible pin; refer to a verified environment-specific requirements file.

### 1. Transform radar scans to the LiDAR/grid frame

The training/inference code expects the input radar PCDs to **already be expressed in the LiDAR coordinate frame**. Prepare these using the project's radar-to-LiDAR extrinsics and transformation script before running the steps below.

### 2. Train the occupancy model (original experiment)

```bash
python train_radar_enhancer_fov.py \
  --lidar-dir starlake_tower/lidar \
  --radar-dir starlake_tower/radar/pcl_transformed \
  --radar-to-grid-transform data/transformations/T_PandarXT-32_oculii.txt \
  --fov-max-range-m 400 \
  --fov-horizontal-deg 113 \
  --fov-vertical-deg 45 \
  --checkpoint outputs/radar_fov.pt \
  --output-dir starlake_tower/radar/enhanced_fov
```

The `.pt` checkpoint stores the student network's weights, grid specification, FOV settings, radar-to-grid transform, and epoch number. The original implementation **does not** save optimizer state, so it cannot resume training exactly at an arbitrary step.

### 3. Run inference only (no LiDAR scans required)

```bash
python train_radar_enhancer_fov.py \
  --inference-only \
  --radar-dir starlake_tower/radar/pcl_transformed \
  --checkpoint outputs/radar_fov.pt \
  --output-dir starlake_tower/radar/enhanced_fov \
  --threshold 0.55 \
  --max-predicted-points 30000
```

The provided checkpoint must be compatible with the `VoxelNet` definition in `train_radar_enhancer.py`. For CPU-only inference on macOS, add `--device cpu`.

### 4. Build raw and enhanced radar maps

```bash
# Enhanced radar (example ICP parameters; match settings between experiments)
python build_radar_icp_map.py \
  --radar-dir starlake_tower/radar/enhanced_fov \
  --output-dir outputs/starlake_radar_icp \
  --voxel 0.5 --map-voxel 0.35 \
  --fine-distance 0.8 --min-fitness 0.2

# Raw radar baseline — SAME ICP settings
python build_radar_icp_map.py \
  --radar-dir starlake_tower/radar/pcl_transformed \
  --output-dir outputs/starlake_radar_original_icp \
  --voxel 0.5 --map-voxel 0.35 \
  --fine-distance 0.8 --min-fitness 0.2
```

**Note:** These are repeatable *example commands* rather than a verified record of the exact options used to produce the uploaded trajectory files. Record your exact ICP command lines alongside future results.

Outputs include `global_map.pcd`, `trajectory.csv`, `trajectory.tum`, and `poses.npz`. View `global_map.pcd` in CloudCompare or Open3D.

### 5. Play LiDAR and enhanced radar scans together

```bash
python play_radar_lidar_sequence.py \
  --lidar-dir starlake_tower/lidar \
  --radar-dir starlake_tower/radar/enhanced_fov \
  --max-delta-ms 80 --fps 5 --point-size 2
```

No additional `--transform` is needed for radar scans that are **already in the LiDAR frame**.

## Limitations

1. **Evaluation-sequence overlap:** The reported StarLake Tower reconstruction involves the sequence used to prepare training pairs; it should not be presented as evidence of generalization to an unseen environment. A chronological holdout mitigates adjacent-frame leakage but still shares the broader environment.
2. **GNSS interpretation and geometry:** GNSS status-column semantics, antenna-to-sensor lever arm, time offset, and altitude convention have not been independently validated. Each method was optimally aligned independently, so the resulting ATE describes trajectory agreement after alignment rather than directly measured absolute positioning error.
3. **ICP drift:** Sequential scan-to-submap ICP does not include global loop closure, pose-graph optimization, or motion compensation. All registrations being marked accepted does not guarantee their correctness.
4. **Point-density bias:** Enhanced scans include measured returns plus generated occupied voxels. Higher correspondence fitness or map density alone does not prove better underlying geometry.
5. **Mesh artifacts:** The preliminary Poisson mesh (octree depth 11) exhibits enclosing blobs and oversmoothing, likely reflecting sparse/noisy geometry, unreliable normals, and Poisson extrapolation. Meshing is exploratory visualization only.
6. **Training metrics:** Precision, recall, calibration, full epoch-30 metrics, and cross-seed variability have not yet been reported.

## Next steps

- [ ] **Shuffle training pairs independently each epoch**, while keeping the chronological validation split fixed; treat this as a controlled ablation against the non-shuffled baseline.
- [ ] Save both **best-validation model** and **resumable optimizer checkpoints**.
- [ ] Report occupancy precision/recall, IoU, and probability calibration across thresholds.
- [ ] Run **unseen-sequence / unseen-environment** evaluation to measure generalization.
- [ ] Compare raw, enhanced, and LiDAR trajectories with a verified reference and known time/extrinsic alignment.
- [ ] Compare geometry using a **common trajectory**, isolating enhancement quality from ICP effects.
- [ ] Evaluate confidence-based filtering or weighted ICP for generated points.
- [ ] Explore improved local meshing (Ball Pivoting, density-trimmed Poisson) after validating map quality.

## Adding more screenshots

All images in this report are referenced using **relative paths** under `docs/images/` so that they render on GitHub once the files are committed. To add more results:

1. Save a new screenshot, e.g. `docs/images/single_frame_raw.png` or `docs/images/single_frame_enhanced.png`.
2. Insert it into this README with Markdown:

   ```markdown
   ![Single-frame enhanced radar versus LiDAR reference](docs/images/single_frame_enhanced.png)
   ```

3. Use a short caption identifying the **sensor, processing stage, sequence, and viewpoint**. For fair comparisons, use the same camera pose, point size, and visible range.
4. Keep original screenshots and derived figures distinct from ground-truth claims.

<!-- Optional future figure gallery: uncomment only after adding both image files.
| Original radar scan | Enhanced radar scan |
|:--:|:--:|
| ![](docs/images/single_frame_raw.png) | ![](docs/images/single_frame_enhanced.png) |
-->

---

**Experiment status:** Initial demonstration, not yet a validated general-purpose radar SLAM system. The central open question is whether more accurate predicted geometry can also produce **consistently better odometry** across scenes, not just denser maps.

## How To's

Transform radar point clouds into lidar frame:

```
python transform_pcd_directory.py \
  --input-dir inputs/basketball_court/radar \
  --output-dir inputs/basketball_court/radar_transformed \
  --transform inputs/basketball_court/transformations/T_PandarXT-32_oculii.txt

```