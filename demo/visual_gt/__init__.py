"""Strictly IMU-free 6DoF object pose recovery from RGB video, Xsens SMPL-H motion and a metric CAD mesh.

Stage 1  camera_calib        metric camera from Xsens 3D joints and 2D keypoints
Stage 2  object_masks_depth  occlusion-aware object masks and metric-aligned monocular depth
Stage 3  pose_optimizer      multi-hypothesis initialisation, tracking and joint differentiable refinement
Stage 4  visualize           audit sheets, overlay videos and result export

``inputs.load_strict_visual_inputs`` is the only gateway to capture files and enforces the zero-IMU contract.
"""

PIPELINE_VERSION = "visual_gt-1.0"
