# H2-DETR detection and instance segmentation — Requirements

## Goal

Integrate H2-DETR (https://github.com/Intellindust-AI-Lab/H2-DETR) detection
and instance-segmentation models into `TaskFactory`, using the existing
`ObjectDetectionTask` and `InstanceSegmentationTask` contracts. H2-DETR is a
hierarchical hybrid ViT detector built on EdgeCrafter and exports the same
two-input (`images`, `orig_target_sizes`) and ordered-output (`labels`, `boxes`,
`scores`, optional `masks`) ONNX signature.

## Decisions

- **Shared EdgeCrafter contract, no duplicated decoder.** Upstream
  `engine/h2detr/postprocessor.py` is byte-identical to EdgeCrafter's deployed
  postprocessor, and its deploy export emits the same output names, order,
  coordinate convention (xyxy scaled by `[width, height]` on the original
  frame), and mask-logit tensor. H2-DETR therefore reuses
  `EdgeCrafterPreprocessor`, `EdgeCrafterPostprocessor`, and
  `EdgeCrafterSegmentationPostprocessor`; no new postprocessor classes or
  `ModelType` enum entries are added. The preprocessor keeps ImageNet mean/std
  normalization, which matches upstream `tools/inference/onnx_inf.py` and
  `tools/inference/torch_inf.py`.
- **Routing by family prefix.** `TaskFactory` matches normalized names starting
  with `h2detr`. Names that also contain `seg` route to
  `InstanceSegmentationTask`; all other `h2detr*` names route to
  `ObjectDetectionTask` with the EdgeCrafter model type. This covers every
  upstream checkpoint and future size variant without enumerating them:
  `h2detr`, `h2detr_n`, `h2detr_s`, `h2detr_m`, `h2detr_l`, `h2detr_x`,
  `h2detr_visdrone_s`, `h2detr_seg`, `h2detr_seg_s`, `h2detr_seg_m`,
  `h2detr_seg_l`, `h2detr_seg_x`.
- **Both routing matchers updated.** `TaskFactory` decides the task class and
  `ObjectDetectionTask` / `InstanceSegmentationTask::detectModelType` decide
  the pre/postprocessor; all three recognize H2-DETR.
- **No pose task.** Upstream H2-DETR ships detection and instance segmentation
  only (no pose or keypoint head).
- **License.** Upstream code and model weights are under the H2-DETR
  Non-Commercial License; commercial use requires a separate license from
  Intellindust. The export guides state this explicitly and weights/ONNX files
  are never committed to this repository.

## Contracts

- **Inputs:**
  - `images`: float32 NCHW `[N, 3, H, W]` (default `H=W=640`), direct resize
    (no letterbox), BGR→RGB, scale to `[0,1]`, ImageNet normalization
    (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  - `orig_target_sizes`: integer `[N, 2]` carrying `[width, height]` of each
    **original** image, not the model input size.
- **Detection outputs:**
  - `labels` int64 `[N, Q]` (0-indexed class IDs, default `Q=300`)
  - `boxes` float32 `[N, Q, 4]` as `[x1, y1, x2, y2]` in original-image pixels
  - `scores` float32 `[N, Q]`
- **Segmentation outputs:** the three detection outputs plus `masks` float32
  `[N, Q, MH, MW]` mask logits (default `160x160` for a 640 input, mask
  downsample ratio 4). The postprocessor resizes masks to the original frame,
  thresholds with `TaskConfig::mask_threshold`, and restricts them to the
  clamped box (existing EdgeCrafter segmentation behavior). The upstream ONNX
  example thresholds resized logits at `0.0`; callers wanting exact upstream
  behavior set `TaskConfig::mask_threshold = 0.0f` (default remains `0.5f` for
  library-wide compatibility).
- **Batch caveat:** upstream `export_onnx.py` marks the input batch dimension
  symbolic, but the traced decoder graph only runs at `N=1` (batch 2 fails in
  `GatherElements`). The C++ pre/postprocessors still decode batched tensors,
  and the guides document the upstream export limitation.
- **Results:** existing `Detection` / `InstanceSegmentation` `Result` variants;
  no schema or `TaskType` change.

## Scope

In:

- Factory routing for `h2detr*` detection and `h2detr*seg*` instance
  segmentation.
- H2-DETR detection/segmentation model-type mapping in both task classes.
- Unit tests for routing, preprocessing (two buffers, original-size metadata,
  ImageNet normalization), and postprocessing (labels/boxes/scores and masks).
- README features and `TASKFACTORY_MODEL_LIST` entries, export guides under
  `export/detection/h2detr/` and `export/segmentation/h2detr/`, export index
  links, batch support matrix rows, CHANGELOG entry, roadmap entry, and this
  packet.
- Real ONNX export verification if the local toolchain permits (H2-DETR-N
  detection and/or H2-DETR-S segmentation), recorded in `validation.md`.

Out:

- New dependencies, new public postprocessor classes, result schema changes,
  pose support, training/eval tooling, and weight/ONNX artifacts in the repo.
