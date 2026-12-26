# Depth Anything 3 metric depth — Plan

1. **Config + task core** (`include/neuriplo/tasks/core/task_config.hpp`,
   `include`/`src/depth_estimation/`): add `focal_length_px`; extend
   `DepthEstimationTask` constructor with optional `TaskConfig`; add
   `DEPTH_ANYTHING_3_METRIC` detection (reject nested), focal validation,
   504 fallback, and `DepthAnything3MetricPostprocessor` scaling wrapper.
   Observable: `da3metric-large` constructs with `focal_length_px > 0`, throws
   without it, and scales synthetic depth by `focal / 300`.
2. **Factory** (`src/core/task_factory.cpp`): pass `TaskConfig` to every
   `DepthEstimationTask` creation; update DA3 comment/route description.
   Observable: `createTaskInstance("da3metric-large", info, cfg)` returns a
   depth task with config, while nested still throws.
3. **Unit tests** (`tests/test_depth_estimation.cpp`,
   `tests/test_task_factory.cpp`, `tests/test_task_config.cpp`,
   `tests/test_factory_aliases.cpp`): config defaults/assignment, metric
   validation and scale/min-max/normalized checks, factory routing with focal,
   nested rejection, README alias check with a valid focal config.
   Observable: `ctest` green.
4. **Docs**: README Features + model block prose, DA3 export guide
   (supported metric variant, Apache-2.0, focal contract), `export/README.md`
   entry, CHANGELOG `[Unreleased]`, roadmap bullet, packet validation results.
   Observable: `test_factory_aliases` and `test_readme_model_types` green.
5. **Verification**: real ONNX export of `DA3METRIC-LARGE` if environment
   permits; compare Python/ONNX runtime raw output and metric scaling against
   the C++ postprocessor path. Record results (or honest not-executed status) in
   `validation.md`.
6. **Gate**: clang-format, cppcheck, strict-warning CMake build, full ctest,
   and valgrind on the depth test binary.
