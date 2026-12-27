# GTR dense-prediction model family — Plan

1. **Routing** (`src/core/task_factory.cpp`): add `GtrSegmentation` (excluding
   `semseg`/`semantic`), `GtrPose`, `GtrDepth`, and `GtrDetection` descriptors
   with task-marker precedence. Observable: `gtr*` aliases route to the matching
   task type, and `gtr_semseg*`/`gtrobb*` are rejected.
2. **Task wiring** (`src/object_detection/object_detection_task.cpp`,
   `src/instance_segmentation/instance_segmentation_task.cpp`,
   `src/human_pose_estimation_2d/human_pose_estimation_2d_task.cpp`,
   `src/depth_estimation/depth_estimation_task.cpp`, headers): map GTR names to
   EdgeCrafter detection/segmentation/pose paths (pose with GTR output-name
   order) and add `GTR_DEPTH` using the 640×640 ImageNet depth path and metric
   depth-map postprocessor.
3. **Tests** (`tests/test_gtr.cpp`, `tests/test_task_factory.cpp`,
   `tests/test_factory_aliases.cpp`, `tests/CMakeLists.txt`): cover routing for
   all four tasks, unsupported rejection, two-input ImageNet/original-size
   preprocessing, depth ImageNet preprocessing, detection/segmentation/pose/
   depth postprocessing, GTR pose default output order, and README alias
   contract fragments.
4. **Docs**: README Features and `TASKFACTORY_MODEL_LIST` entries for each
   task, export guides under `export/{detection,segmentation,
   human_pose_estimation_2d,depth_estimation}/gtr/`, `export/README.md`,
   `docs/batch_support_matrix.md`, `docs/segmentation_outputs.md`,
   `docs/batch_processing.md`, `AGENTS.md`, `specs/tech-stack.md`,
   `CHANGELOG.md`, `specs/roadmap.md`, and this packet.
5. **Real ONNX verification** (if the local Python toolchain permits): export
   GTR-S detection/segmentation/pose/depth checkpoints with upstream
   `tensorrt_plugin/export_onnx.py --gla primitive`, inspect contracts, run ONNX
   Runtime on C++ preprocessed buffers, and compare C++ task postprocess with
   the Python reference decode. Record exact hashes/shapes/agreement or mark
   not executed.
6. **Gate**: clang-format-21 `--dry-run --Werror`, cppcheck,
   `cmake -S . -B build -DBUILD_TESTS=ON -DWERROR=ON`, `cmake --build`,
   `ctest --output-on-failure`, valgrind if available, `git diff --check`.
