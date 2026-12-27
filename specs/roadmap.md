# Roadmap

*Living document — what shipped, what is in flight, what is proposed. Updated
when a packet merges, not when one is imagined.*

## Shipped

Releases are cut from `main` and recorded in [CHANGELOG.md](../CHANGELOG.md),
which stays the authority on the detail. This is the shape of the arc:

| Release | Theme |
|---------|-------|
| 0.1.0 – 0.2.0 | Detection, segmentation, classification, pose; `TaskInterface` / `TaskFactory` established |
| 0.3.0 | Breadth: image understanding (VLM), Gaussian splatting, Grounding DINO; README ↔ factory contract test |
| 0.3.1 – 0.3.2 | Routing and README drift closed; NMS-free coordinate scaling |
| 0.4.0 | Rename `vision-core` → `neuriplo-tasks`; batch preprocess/postprocess; task pipelines; Valgrind in CI |
| 0.4.1 | Class-aware NMS for NMS-free detection |
| 0.5.0 | RF-DETR keypoint pose |
| 0.6.0 – 0.6.1 | **OpenCV removed as a dependency** — native `vision::Image`, optional `vision-stb` and `vision-opencv` adapters |
| 0.7.0 | Framework-neutral polygon output for instance segmentation |
| 0.8.0 | YOLO26 depth estimation; vision hot-loop fast paths |
| 0.8.1 | `vision::decodeImage` for in-memory encoded images; [detector gaps](2026-08-20-detector-gaps/requirements.md) — YOLO NMS-free coordinate convention, RT-DETR-family normalization, D-FINE/DEIM factory routing |

## Merged to `main`, unreleased

- **Keypoint matching — SuperGlue** (PR
  [#21](https://github.com/olibartfast/neuriplo-tasks/pull/21)): `KeypointMatchingTask`
  with result type, factory routing, the pair contract, and a decoder verified
  against a real ONNX export (see
  [2026-10-15-keypoint-matching](2026-10-15-keypoint-matching/requirements.md)).
  Ships in the next release cut from `main`.
- **Keypoint matching — LightGlue** (PR
  [#24](https://github.com/olibartfast/neuriplo-tasks/pull/24)): end-to-end
  pipeline decoding verified against `thomasonzhou/superpoint-lightglue`
  (pixel-space keypoints, `[pair, src, tgt]` matches). Ships in the next release
  cut from `main`.
- **Keypoint matching — MatchAnything** (PR
  [#39](https://github.com/neuriplo/neuriplo-tasks/pull/39)): verified
  `transformers` EfficientLoFTR ONNX contract, packed grayscale pair
  preprocessor, transposed dense-grid decoder, export/probe scripts, and tests
  (see
  [2026-12-26-matchanything-decoder](2026-12-26-matchanything-decoder/requirements.md)).
  Other backbones remain unverified. Ships in the next release cut from `main`.
- **Video classification — V-JEPA 2, VideoPrism, PE Video** (PR
  [#23](https://github.com/olibartfast/neuriplo-tasks/pull/23)): per-family
  preprocessors and routing on the existing task, V-JEPA 2 verified against a
  real ONNX export (see
  [2026-11-03-video-model-families](2026-11-03-video-model-families/requirements.md)).
  PE Video classification additionally needs a fixed-vocabulary export.
  Ships in the next release cut from `main`.
- **Gaze + monocular 3D first models** (PR
  [#30](https://github.com/olibartfast/neuriplo-tasks/pull/30)):
  `GazeEstimationTask` (ETH-XGaze/GazeTR `[B,2]`/`[B,3]`, ptgaze angle
  convention) and `Monocular3DDetectionTask` (UrbanOmniDetect-style cuboids,
  YOLO-pose-style single tensor, kd=2/3), both verified against real ONNX
  exports (see
  [2026-11-09-gaze-monocular](2026-11-09-gaze-monocular/requirements.md)).
  Ships in the next release cut from `main`.

## In flight

- **Depth Anything 3 relative depth.** `DepthEstimationTask` gains
  `DEPTH_ANYTHING_3` (504-default ImageNet preprocessor, shared `[1,H,W]`
  postprocessing, `depthanything3*`/`da3*` routing; metric/nested rejected).
  Packet:
  [2026-11-18-depth-anything-3](2026-11-18-depth-anything-3/requirements.md).
- **Depth Anything 3 metric depth.** `da3metric-*` / `*depthanything3*metric*`
  routes to `DepthEstimationTask` with `TaskConfig::focal_length_px` and
  upstream `focal * net_output / 300` scaling (meters in `depth`/min/max;
  normalized visualization unchanged); nested remains rejected. Packet:
  [2026-12-26-da3-metric-depth](2026-12-26-da3-metric-depth/requirements.md).
- **Keypoint matching — FlexGlue decoder.** `flexglue*` factory routing with a
  descriptor preprocessor (two RGB buffers) and a sparse-matcher postprocessor
  verified against the v0.1 ONNX release; matcher keypoints are forwarded as
  tensors since the graph returns indices only. Packet:
  [2026-11-09-flexglue](2026-11-09-flexglue/requirements.md).
- **H2-DETR detection and instance segmentation.** `h2detr*` routes detection
  and `h2detr*seg*` routes instance segmentation through the existing
  EdgeCrafter two-input preprocessor and postprocessors; upstream H2-DETR
  exports the same `labels`/`boxes`/`scores`(/`masks`) contract. Packet:
  [2026-12-27-h2detr](2026-12-27-h2detr/requirements.md).
- **GTR detection, segmentation, pose, and metric depth.** `gtr*` routes
  detection, `gtr*seg*` instance segmentation, `gtr*pose*` 2D pose, and
  `gtr*depth*` metric depth; detection/segmentation/pose share EdgeCrafter's
  two-input ImageNet contract and depth uses the 640x640 metric depth path.
  Semantic segmentation and oriented detection remain rejected pending new
  task/result contracts. Packet:
  [2026-12-27-gtr](2026-12-27-gtr/requirements.md).

## Proposed

Candidates, **not commitments** — nothing here is scheduled, and the list is
the maintainer's to set.

- **EdgeCrafter preprocessing has no test.** `EdgeCrafterPreprocessor` was split
  off from `RtDetrPreprocessor` with its ImageNet normalization preserved,
  because no EdgeCrafter model was available to check it against. Its
  normalization is asserted by nobody. Obtaining a model and pinning the
  behaviour would close the last gap left by 2026-08-20-detector-gaps.
- **A detector-convention conformance suite.** Two coordinate-convention bugs
  (0.3.2, 0.8.1) and one normalization bug reached releases because per-family
  input and output conventions are encoded only in the code that implements
  them. A table-driven test over the families the README claims would catch the
  third instance before a consumer does.
- **Preprocessor ownership by family, not by shape.** RT-DETR, D-FINE, DEIM,
  RF-DETR, and EdgeCrafter share tensor shapes but not normalization. Sharing
  one preprocessor across them is what allowed the RT-DETR bug; the split has
  begun, and finishing it would make the mistake unrepresentable.
- **TPU-servable TensorFlow classifier export.** Validate the existing
  raw-BGR/logits SavedModel on a Cloud TPU service; add an opt-in export mode
  only if the current artifact cannot run there. Packet:
  [2026-11-09-tensorflow-gpu-remote-tpu](2026-11-09-tensorflow-gpu-remote-tpu/requirements.md).

## How work gets scheduled

Pick an item, open a packet under `specs/YYYY-MM-DD-name/`, and follow
[specs/README.md](README.md). A packet that merges updates this file in the
same branch — otherwise the roadmap describes intentions rather than history.

## OpenCV vector MatMul export compatibility — local validation

The opt-in RT-DETR ONNX helper preserves external model I/O while adapting
constant-vector MatMul to matrix-only runtimes. Synthetic reference tests and
real RT-DETRv4 ORT/OpenCV comparisons pass; downstream Slurm rerun awaits the
existing controller. See
[validation](2026-11-04-opencv-vector-matmul/validation.md).
