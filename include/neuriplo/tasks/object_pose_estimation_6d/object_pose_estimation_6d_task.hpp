#pragma once

#include "neuriplo/tasks/core/task_interface.hpp"

#include <string>
#include <vector>

namespace neuriplo_tasks {

/**
 * @brief 6D object pose estimation task (FoundationPose family).
 *
 * FoundationPose estimates a rigid object's 6D pose from RGB-D frames,
 * camera intrinsics, and a CAD model or reference views. The runtime input
 * contract does not yet fit TaskInterface's image-vector boundary and the
 * official PyTorch/CUDA implementation has no verified ONNX contract, so
 * preprocess() and postprocess() currently throw std::logic_error.
 */
class ObjectPoseEstimation6DTask : public TaskInterface {
  public:
    explicit ObjectPoseEstimation6DTask(const ModelInfo& model_info, const std::string& model_name);

    TaskType getTaskType() override { return TaskType::ObjectPoseEstimation6D; }

    std::vector<std::vector<uint8_t>> preprocess(const std::vector<Image>& imgs) override;

    std::vector<Result> postprocess(const Size& frame_size, const std::vector<Tensor>& tensors) override;

  private:
    std::string model_name_;
};

} // namespace neuriplo_tasks
