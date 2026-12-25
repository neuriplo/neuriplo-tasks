# Object Pose Estimation 6D — Requirements

## Goal

Add the `ObjectPoseEstimation6D` task vocabulary for 6D object pose models
starting with NVIDIA FoundationPose: result type, task type, task class,
factory routing, docs, and regression tests. This first slice establishes the
public contract without inventing a model tensor format.

## Decisions

- **Names:** `TaskType::ObjectPoseEstimation6D`, `ObjectPoseEstimation6DTask`,
  and result `ObjectPose6D` (paired with `HumanPoseEstimation2D` /
  `HumanPose2D`).
- **Result contract:** `ObjectPose6D` carries a row-major 3×3 rotation matrix,
  a 3-vector translation in metres, a confidence score, and an optional
  `track_id` (`-1` when untracked). Defaults are identity rotation, zero
  translation, zero confidence, and `-1` track id.
- **Skeleton only:** FoundationPose's official implementation is
  PyTorch/CUDA with custom rendering and no verified ONNX contract. Inputs also
  require RGB-D, intrinsics, and an object mesh/reference views, which the
  current `TaskInterface` (`vector<Image>`) cannot express unambiguously.
  `preprocess()` and `postprocess()` therefore throw `std::logic_error` with an
  explicit pending-contract message, like the existing MatchAnything
  precedent. No fake tensor decoder or placeholder normalisation is added.
- **Factory routing:** `foundationpose*`, `objectpose6d`, and
  `objectposeestimation6d` route to `ObjectPoseEstimation6DTask`.
- **Compatibility:** append `ObjectPoseEstimation6D` to `TaskType` and
  `ObjectPose6D` to `Result` without renumbering existing alternatives.

## Scope

In:

- `ObjectPose6D` result type, `TaskType::ObjectPoseEstimation6D`, task class,
  factory descriptor, README/AGENTS/export documentation, changelog, roadmap,
  and tests.

Out:

- Actual FoundationPose preprocessing/postprocessing, RGB-D/intrinsics/mesh
  input API changes, tracking state machine, ONNX export script, and real
  model validation. Those belong to a later slice once the export contract is
  verified.
