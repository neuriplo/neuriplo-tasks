# Object Pose Estimation 6D — Plan

1. **Spec and tests first (TDD):** write result/task/factory tests, confirm
   they fail before implementation.
2. **Core vocabulary:** add `ObjectPose6D`, append `TaskType::ObjectPoseEstimation6D`
   and `ObjectPose6D` to `Result`, update result-type index assertions.
3. **Task skeleton and routing:** add `ObjectPoseEstimation6DTask`, register
   `foundationpose*`, `objectpose6d`, and `objectposeestimation6d`.
4. **Documentation and repository metadata:** README feature/model list,
   AGENTS task table/routing, export guide and index, tech-stack domain list,
   roadmap, changelog.
5. **Verification:** run formatting, cppcheck, WERROR build, and ctest; record
   results in `validation.md`.
