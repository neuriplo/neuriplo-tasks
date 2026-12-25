#include "neuriplo/tasks/object_pose_estimation_6d/object_pose_estimation_6d_task.hpp"

#include <cctype>
#include <stdexcept>

namespace neuriplo_tasks {

namespace {

std::string normalizeModelName(const std::string& model_name) {
    std::string normalized;
    normalized.reserve(model_name.size());
    for (char character : model_name) {
        if (std::isspace(static_cast<unsigned char>(character)) != 0 || character == '-' || character == '_') {
            continue;
        }
        normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
    }
    return normalized;
}

bool startsWith(const std::string& value, const std::string& prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

bool isSupportedModel(const std::string& normalized) {
    return startsWith(normalized, "foundationpose") || normalized == "objectpose6d" ||
           normalized == "objectposeestimation6d";
}

} // namespace

ObjectPoseEstimation6DTask::ObjectPoseEstimation6DTask(const ModelInfo& model_info, const std::string& model_name)
    : TaskInterface(model_info), model_name_(model_name) {
    if (!isSupportedModel(normalizeModelName(model_name))) {
        throw std::invalid_argument("Unsupported object pose estimation 6D model type: " + model_name);
    }
}

std::vector<std::vector<uint8_t>> ObjectPoseEstimation6DTask::preprocess(const std::vector<Image>& /*imgs*/) {
    throw std::logic_error("ObjectPoseEstimation6D preprocessing is pending a verified FoundationPose ONNX input "
                           "contract (RGB-D, intrinsics, object model/reference views)");
}

std::vector<Result> ObjectPoseEstimation6DTask::postprocess(const Size& /*frame_size*/,
                                                            const std::vector<Tensor>& /*tensors*/) {
    throw std::logic_error("ObjectPoseEstimation6D postprocessing is pending a verified FoundationPose ONNX output "
                           "contract (6D pose tensors)");
}

} // namespace neuriplo_tasks
