# H2-DETR detection and instance segmentation — Plan

1. **Routing** (`src/core/task_factory.cpp`): add `H2DetrSegmentation` matcher
   (`startsWith("h2detr") && contains("seg")`) before detection, and
   `H2DetrDetection` matcher (`startsWith("h2detr")`) after the EdgeCrafter
   family. Observable: `TaskFactory::createTaskInstance` returns the right task
   type for all `h2detr*` and `h2detr*seg*` aliases.
2. **Task model detection** (`src/object_detection/object_detection_task.cpp`,
   `src/instance_segmentation/instance_segmentation_task.cpp`): map H2-DETR
   names to the existing `EDGECRAFTER` / `EDGECRAFTER_SEG` model types and
   update comments/header docs to name both families. Observable:
   `ObjectDetectionTask(info, "h2detr_s")` and
   `InstanceSegmentationTask(info, "h2detr_seg_s")` use the two-input
   ImageNet-normalized preprocessor, original-size metadata, and EdgeCrafter
   postprocessors.
3. **Tests** (`tests/test_h2detr.cpp`, `tests/CMakeLists.txt`,
   `tests/test_task_factory.cpp`): add H2-DETR-specific coverage for factory
   routing (detection and segmentation aliases, normalization), preprocessing
   (two buffers, original-size `[w,h]`, ImageNet pixel value), output-name
   ordering, detection postprocess, and segmentation postprocess including mask
   resize/threshold. Observable: `ctest` beats green including the new suite.
4. **Documentation**: README Features and `TASKFACTORY_MODEL_LIST` entries,
   export guides `export/detection/h2detr/README.md` and
   `export/segmentation/h2detr/README.md` (clone, environment, weight download,
   export, ONNX I/O contract, non-commercial license note),
   `export/README.md` tree/links, `docs/batch_support_matrix.md`,
   `docs/segmentation_outputs.md`, `CHANGELOG.md` `[Unreleased]`, and
   `specs/roadmap.md`. Observable: `test_factory_aliases` and
   `git diff --check` pass.
5. **Real ONNX verification** (if local environment permits): export
   `h2detr_n` (and `h2detr_seg_s` if feasible) with the upstream script to
   `/tmp/opencode`, inspect graph I/O, run ONNX Runtime from C++ preprocessed
   buffers, and compare C++ `TaskFactory` postprocess output against the Python
   reference decode. Record exact hashes/shapes/agreement or mark not executed.
6. **Gate**: clang-format-21 `--dry-run --Werror`, cppcheck,
   `cmake -S . -B build -DBUILD_TESTS=ON -DWERROR=ON`, `cmake --build`,
   `ctest --output-on-failure`, valgrind if available, `git diff --check`.
