#pragma once

#include "neuriplo/tasks/core/preprocessor.hpp"
#include "neuriplo/tasks/core/task_interface.hpp"
#include "neuriplo/tasks/human_pose_estimation_2d/pose_postprocessor.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace neuriplo_tasks {

class PosePreprocessStrategy;

class HumanPoseEstimation2DTask : public TaskInterface {
  public:
    explicit HumanPoseEstimation2DTask(const ModelInfo& model_info, const std::string& model_type,
                                       float confidence_threshold = 0.25f, float nms_threshold = 0.45f);
    ~HumanPoseEstimation2DTask() override;

    TaskType getTaskType() override { return TaskType::HumanPoseEstimation2D; }

    std::vector<std::vector<uint8_t>> preprocess(const std::vector<Image>& imgs) override;

    std::vector<Result> postprocess(const Size& frame_size, const std::vector<Tensor>& tensors) override;

  private:
    enum class ModelType : uint8_t { RFDETRPOSE, UNKNOWN, YOLO, VITPOSE, EDGECRAFTER, GTR };

    std::unique_ptr<PosePreprocessStrategy> preprocess_strategy_;
    std::unique_ptr<PosePostprocessor> postprocessor_;
    ModelType model_type_;
    std::string model_name_;

    static ModelType detectModelType(const std::string& model_type);

    std::unique_ptr<Preprocessor> createPreprocessor(ModelType type, const Size& input_size);
    std::unique_ptr<PosePreprocessStrategy> createPreprocessStrategy(ModelType type, const Size& input_size);
    std::unique_ptr<PosePostprocessor> createPostprocessor(ModelType type, const Size& input_size,
                                                           float confidence_threshold, float nms_threshold);
};

} // namespace neuriplo_tasks
