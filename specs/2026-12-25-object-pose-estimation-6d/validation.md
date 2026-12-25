# Object Pose Estimation 6D — Validation

## Method selection

- **Primary:** Specification-Driven Development (SDD) — this packet fixes the
  public contract before code. **Supporting:** Test-Driven Development (TDD) —
  deterministic API/routing tests are written before implementation.
- **Not adopted:** BDD (no cross-role domain workflow), ADD/ATDD (acceptance
  is the maintainer's existing task-contract convention), Demonstration-Driven
  (no verified reference output yet), PDD (prompt not durable), EDD (no
  probabilistic product output in this slice).

## Checks (defined before implementation)

- `test_result_types`: `ObjectPose6D` defaults, variant membership, appended
  index 13, and `TaskType::ObjectPoseEstimation6D` value 13.
- `test_task_factory`: `foundationpose`, `FoundationPose`, `foundation_pose`,
  `objectpose6d`, and `objectposeestimation6d` route to
  `TaskType::ObjectPoseEstimation6D`; `test_factory_aliases` verifies README
  aliases round-trip.
- `test_object_pose_estimation_6d`: task type, required-frame default, and
  explicit `std::logic_error` on `preprocess()`/`postprocess()` until the
  FoundationPose export contract is verified.
- `clang-format-21 --dry-run --Werror` on `src include tests`.
- `cppcheck` with warnings enabled.
- CMake `-DBUILD_TESTS=ON -DWERROR=ON` build and full `ctest`.

## Results

Executed 2026-12-25 on `change/object-pose-estimation-6d`:

- TDD red step: new task/result/factory tests failed to compile before the
  implementation existed.
- `clang-format-21 --dry-run --Werror`: pass.
- `src`/`include`/`tests` formatting and `git diff --check`: pass.
- `cppcheck --enable=warning ... -I include src/`: pass.
- `cmake -S . -B build -DBUILD_TESTS=ON -DWERROR=ON` + `cmake --build build`:
  pass.
- `ctest --test-dir build --output-on-failure`: **35/35 passed**, including
  `test_object_pose_estimation_6d`, updated `test_result_types`, and
  `test_factory_aliases`.

All existing task-type and result-variant indices remain unchanged.
