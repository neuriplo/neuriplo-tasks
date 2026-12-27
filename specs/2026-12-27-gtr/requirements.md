# GTR dense-prediction model family — Requirements

## Goal

Integrate GTR (https://github.com/IntellIndust-AI-Lab/GTR, MIT) into
`TaskFactory` for the tasks with existing library contracts: object detection,
instance segmentation, 2D human pose estimation, and monocular metric depth.

## Decisions

- **Reuse EdgeCrafter contracts for detection, segmentation, and pose.** GTR's
  `--postproc` ONNX exports use two inputs (`images`, `orig_target_sizes`),
  direct resize, BGR→RGB, `[0,1]` + ImageNet mean/std normalization, and output
  names/orders:
  - detection: `labels`, `boxes`, `scores` (xyxy already scaled to original
    pixels)
  - segmentation: `labels`, `boxes`, `scores`, `masks` (160×160 logits for 640
    input; upstream thresholds `sigmoid(logits) > 0.5`, i.e. `logits > 0.0`)
  - pose: `scores`, `labels`, `keypoints` (`[N, 60, 17, 2]`, already scaled to
    original pixels, COCO person label `1`, no per-keypoint confidence)
  Detection/segmentation reuse `EdgeCrafterPostprocessor` and
  `EdgeCrafterSegmentationPostprocessor`. Pose reuses
  `EdgeCrafterPosePostprocessor` with GTR's default output order when
  `ModelInfo::output_names` is omitted; label `1` maps to class id `0` via the
  existing offset and derived bbox from all keypoints (confidence 1.0).
- **GTR depth is a separate `DepthEstimationTask::ModelType::GTR_DEPTH`.** Its
  raw ONNX export takes one `images [1,3,640,640]` input (no
  `orig_target_sizes`), uses the same ImageNet normalization and direct resize,
  and outputs `pred_depth [1,640,640]` already in metric meters (no focal
  scaling). It reuses `DepthAnythingV2Preprocessor` and
  `DepthAnythingV2Postprocessor` with a 640×640 default input size; results
  report meters in `depth`/`min_depth`/`max_depth` plus normalized visualization.
- **Routing by GTR prefix and task marker.** Normalized names starting with
  `gtr`:
  - `gtr*seg*` excluding `semseg`/`semantic` → instance segmentation
  - `gtr*pose*` → 2D human pose
  - `gtr*depth*` → depth estimation
  - remaining `gtr*` without `seg`/`pose`/`depth`/`obb`/`oriented`/`semantic`/
    `semseg` → object detection (covers `gtr`, `gtr_s/m/l/x`, `gtr_s_obj365`)
- **Unsupported GTR tasks fail cleanly.** GTR semantic segmentation
  (`gtr_semseg*`) and oriented object detection (`gtrobb*`, `gtr_obb*`) have no
  semantic-segmentation or rotated-box task/result contract in `neuriplo-tasks`;
  they are rejected as unrecognized model types rather than misrouted to
  detection/instance segmentation.
- **License.** GTR is MIT-licensed; weights live in the Phoenix8125/GTR
  Hugging Face repository and are never committed.

## Scope

In: factory routing for the four supported GTR tasks, task-type mapping,
pre/postprocessing reuse, unit tests (routing, preprocessing, postprocessing,
unsupported rejection), README/features/model-list docs, four export guides,
batch matrix/segmentation docs, CHANGELOG, roadmap, this packet, and real ONNX
verification where the local toolchain permits.

Out: semantic segmentation and oriented detection tasks/results, new
postprocessor abstractions, new dependencies, result schema or TaskType
changes, weights/ONNX artifacts in the repo.
