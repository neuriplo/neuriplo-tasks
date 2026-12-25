#pragma once

#include "neuriplo/tasks/human_pose_estimation_2d/pose_postprocessor.hpp"

namespace neuriplo_tasks {

class ViTPosePostprocessor : public PosePostprocessor {
  public:
    ViTPosePostprocessor();

    std::vector<HumanPose2D> postprocess(const std::vector<Tensor>& tensors, const Size& original_size,
                                         const Size& input_size) override;
};

} // namespace neuriplo_tasks
