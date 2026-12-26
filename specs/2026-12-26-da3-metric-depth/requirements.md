# Depth Anything 3 metric depth — Requirements

## Goal

Support Depth Anything 3 metric monocular depth models (`da3metric-*`,
`depth-anything-3-metric`, e.g. Apache-2.0 `DA3METRIC-LARGE`) in
`DepthEstimationTask` through the existing DA3 routing, preprocessor, and depth
result schema. Follow-up to the relative-only slice in
[2026-11-18-depth-anything-3](../2026-11-18-depth-anything-3/requirements.md).

## Decisions

- **Focal plumbing**: add `TaskConfig::focal_length_px` (default `0.0f`), the
  focal length in pixels at the **model input resolution** (average of `fx` and
  `fy` after resizing camera intrinsics to the exported input size). Metric DA3
  models require a positive finite value; construction throws
  `std::invalid_argument` otherwise. Non-metric depth models ignore the field.
  Callers that know intrinsics in original-frame pixels rescale them to the
  model input geometry before setting the config; the contract is explicit
  rather than guessing the resize geometry inside the library.
- **Metric formula**: upstream DA3METRIC-LARGE outputs canonical depth and
  defines `metric_depth = focal * net_output / 300`. `focal_length_px` is
  therefore applied as a constant linear scale (`focal_length_px / 300`) to the
  decoded depth map. `depth`, `min_depth`, and `max_depth` are in meters;
  `normalized_depth` keeps its existing min/max `[0,1]` meaning. No `Result`
  schema or `TaskType` change.
- **Reuse**: metric DA3 uses the same `DepthAnything3Preprocessor` (504
  default, RGB `[0,1]` + ImageNet, NCHW float32) and the same `[B,H,W]`
  layout/resize path as relative DA3. A thin
  `DepthAnything3MetricPostprocessor` wraps `DepthAnythingV2Postprocessor` and
  applies the linear scale to `depth`/`min_depth`/`max_depth`; normalized output
  is unchanged by a positive linear scale.
- **Routing**: any DA3 name containing `metric` (`da3metric-large`,
  `depth-anything-3-metric`, etc.) maps to `ModelType::DEPTH_ANYTHING_3_METRIC`.
  Names containing `nested` remain rejected: DA3-Nested is an any-view branch
  that already emits meters and is outside this single-image metric slice.
  Camera-depth variants (4-channel input) remain out of scope.
- **Factory**: depth creators pass `TaskConfig` through to
  `DepthEstimationTask`; existing two-argument callers remain source compatible
  via the default config argument.
- **License**: DA3Metric-Large weights and upstream code are Apache-2.0.
  Weights/ONNX files are never committed.

## Scope

In:

- `TaskConfig::focal_length_px` additive field and tests.
- `ModelType::DEPTH_ANYTHING_3_METRIC` detection, validation, preprocessor and
  postprocessor wiring in `DepthEstimationTask`.
- Factory config pass-through for depth models and metric alias coverage.
- Unit tests: config defaults/assignment, metric required-focal validation,
  metric scaling (`focal=300` identity, `focal=600` doubles), resize/result
  geometry, factory routing with config, nested still rejected, README alias
  contract test config.
- README model block/Features, DA3 export guide, `export/README.md` tree entry,
  CHANGELOG `[Unreleased]`, roadmap update, and this packet.

Out:

- Nested any-view models, camera-depth 4-channel models, focal-length
  estimation from EXIF, per-image focal values in one batch, new result fields,
  new dependencies, or a new task class.

## Contracts

- Input: RGB float32 NCHW `[B,3,H,W]` (default 504x504, multiples of 14 at
  export), BGR→RGB, `[0,1]` + ImageNet mean/std.
- Output tensor 0: `[B,H,W]` (also `[B,1,H,W]` / `[H,W]` via shared layout
  parser) raw canonical metric depth `net_output`.
- Metric scaling: `depth_m = net_output * focal_length_px / 300.0`, resized to
  the original frame, min/max in meters, normalized visualization map in
  `[0,1]`.
- Errors: `da3metric-*` construction without positive finite
  `TaskConfig::focal_length_px` throws `std::invalid_argument`; `*nested*`
  DA3 names throw `std::invalid_argument`.
