# 6D Object Pose Estimation Export

Export guidance for 6D object pose estimation models in `neuriplo-tasks`.

## Supported Models

| Model | Source | Input | Output | neuriplo-tasks type |
|-------|--------|-------|--------|---------------------|
| FoundationPose | [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) | RGB-D frames, camera intrinsics, CAD model or reference views | Per-object 6D pose (rotation + translation), tracking state | `foundationpose` |

## Current status

`ObjectPoseEstimation6DTask` exposes the task/result contract (`ObjectPose6D`
with row-major 3×3 rotation, translation in metres, confidence, and optional
`track_id`). Preprocessing and postprocessing intentionally throw
`std::logic_error` until a verified ONNX/TensorRT export contract is available.

The official FoundationPose implementation is PyTorch/CUDA with custom
rendering/refinement stages, and its inputs include depth maps, camera
intrinsics, and object models/reference views that do not yet map onto
`TaskInterface`'s image-vector boundary. Add an export guide here once the
runtime contract is frozen.

## Factory aliases

- `foundationpose` (and any string starting with `foundationpose`)
- `objectpose6d`
- `objectposeestimation6d`
