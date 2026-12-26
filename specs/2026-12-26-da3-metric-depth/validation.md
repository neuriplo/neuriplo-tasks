# Depth Anything 3 metric depth — Validation

Written before implementation; Results filled in after.

## Checks

- V-1 — `TaskConfig::focal_length_px` defaults to `0.0f`, is assignable, and is
  ignored by non-metric depth tasks.
- V-2 — `DepthEstimationTask` constructs for `da3metric-large`,
  `depth-anything-3-metric`, and `DA3_Metric_Large` when
  `focal_length_px > 0`; throws `std::invalid_argument` for missing, zero,
  negative, NaN, or infinite focal. `da3-nested-giant-large` remains rejected
  even with focal.
- V-3 — Synthetic `[1,4,5]` metric output with `focal_length_px = 300` yields
  the same depth/min/max as raw output; `focal_length_px = 600` yields exactly
  doubled `depth`/`min_depth`/`max_depth`; `normalized_depth` stays `[0,1]`;
  frame-size resize still applies.
- V-4 — `TaskFactory` routes metric DA3 aliases with a valid config to
  `TaskType::DepthEstimation`; README quoted alias contract passes with a
  valid focal config; README model-list tests are green.
- V-5 — Real ONNX check against `depth-anything/DA3METRIC-LARGE` (export via
  `depth-anything-3-cpp-inference/export_onnx.py`): record model hash, ONNX
  output shape, Python/ONNX agreement, and C++ metric scaling formula parity.
  If weights/export cannot run in this environment, record not executed rather
  than pass.
- V-6 — Full gate green: clang-format `--dry-run --Werror`, cppcheck,
  `cmake -S . -B build -DBUILD_TESTS=ON -DWERROR=ON`, `ctest
  --output-on-failure`, valgrind on `test_depth_estimation` (or record if
  unavailable), `git diff --check`.

## Results

- V-1 — **pass**: `test_task_config` asserts default `0.0f`, assignment
  `512.0f`, and `FactoryDepthEstimationIgnoresUnusedFields` passes
  `focal_length_px = -1.0f` to `depth-anything-v2` without error.
- V-2 — **pass**:
  `DepthAnything3MetricRequiresPositiveFiniteFocalLength` and
  `DepthAnything3MetricNestedNamesAreRejected` cover missing/zero/negative/NaN/
  infinite focal, `da3metric-large`, `depth-anything-3-metric`,
  `DA3_Metric_Large`, `da3-nested-giant-large`, and
  `da3metric-nested-large`.
- V-3 — **pass**: `DepthAnything3MetricPostprocessScalesDepthToMeters`
  verifies `focal=300` gives raw `0..19`, `focal=600` gives `0..38` with raw
  depth elements `0` and `38` and normalized endpoints `0`/`1`;
  `DepthAnything3MetricPostprocessResizesToFrame` verifies `10x8` output for
  original `10x8` frame and finite min/max (cubic resize overshoot is existing
  shared behavior).
- V-4 — **pass**: `CreateValidDepthAnything3MetricTaskWithFocalLength` covers
  the three aliases and factory errors; `test_factory_aliases` passes with a
  valid focal config; full `ctest` 34/34 green.
- V-5 — **pass**: exported `depth-anything/DA3METRIC-LARGE` with
  `export_onnx.py --model-name da3metric-large --process-res 504 --fixed-size
  --opset 17` (model.safetensors 1,336,734,448 bytes; ONNX 1.3 GB, SHA256
  `13e5727d8cd7f1078e591d993f93b80050c6f512a8c0c3f9d1cdb9d39e8e1573`,
  1457 nodes). Graph input `image [1,3,504,504]` float32; output `depth`
  resolves to `[1,504,504]` float32 under ORT 1.32.0 (declared symbolic
  dimension). On Capitol `1016x762` with C++ preprocess → ORT → C++ task
  (`focal_length_px = 500`): raw canonical `5.0523..54.6643`, metric
  `8.4205..91.1072 m`, C++ vs Python `net_output * focal / 300` max abs diff
  `0.0`; resized frame `762x1016` min/max `7.2283..91.1697 m`. ONNX vs
  PyTorch raw `DepthAnything3Net` head max abs diff `4.6e-4`; the upstream
  legacy exporter's zero-dummy trace freezes the sky-clipping conditional, so
  the ONNX output is the raw head depth (recorded as an upstream exporter
  caveat in the export guide).
- V-6 — **pass** locally except valgrind: clang-format-21
  `--dry-run --Werror` clean, cppcheck exit 0, strict-warning build and
  `ctest --output-on-failure` 34/34 green, `git diff --check` clean; clang-tidy
  18 on the changed depth sources reported no diagnostics. Valgrind binary is
  not installed in this environment (not executed; CI job covers it).
