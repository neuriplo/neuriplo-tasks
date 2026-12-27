#include "neuriplo/tasks/human_pose_estimation_2d/human_pose_estimation_2d_task.hpp"

#include "neuriplo/tasks/human_pose_estimation_2d/edgecrafter_pose_postprocessor.hpp"
#include "neuriplo/tasks/human_pose_estimation_2d/rfdetr_pose_postprocessor.hpp"
#include "neuriplo/tasks/human_pose_estimation_2d/vit_pose_postprocessor.hpp"
#include "neuriplo/tasks/human_pose_estimation_2d/yolo_pose_postprocessor.hpp"
#include "neuriplo/tasks/object_detection/detection_preprocessor.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace neuriplo_tasks {

class PosePreprocessStrategy {
  public:
    virtual ~PosePreprocessStrategy() = default;

    [[nodiscard]] virtual std::vector<std::vector<uint8_t>>
    preprocess(const std::vector<vision::Image>& imgs) const = 0;
};

namespace {

constexpr float kDefaultRfDetrKeypointUncertaintyAlpha = 0.5F;
constexpr float kDefaultEdgeCrafterKeypointThreshold = 0.3F;

class SingleInputPosePreprocessStrategy final : public PosePreprocessStrategy {
  public:
    explicit SingleInputPosePreprocessStrategy(std::unique_ptr<Preprocessor> preprocessor)
        : preprocessor_(std::move(preprocessor)) {}

    [[nodiscard]] std::vector<std::vector<uint8_t>> preprocess(const std::vector<vision::Image>& imgs) const override {
        return preprocessor_->preprocess(imgs);
    }

  private:
    std::unique_ptr<Preprocessor> preprocessor_;
};

class ModelInputPosePreprocessStrategy final : public PosePreprocessStrategy {
  public:
    ModelInputPosePreprocessStrategy(std::unique_ptr<Preprocessor> preprocessor, const ModelInfo& model_info)
        : preprocessor_(std::move(preprocessor)), model_info_(model_info) {}

    [[nodiscard]] std::vector<std::vector<uint8_t>> preprocess(const std::vector<vision::Image>& imgs) const override {
        std::vector<std::vector<uint8_t>> results;
        results.reserve(model_info_.input_shapes.size());

        for (const auto& img : imgs) {
            if (img.empty()) {
                throw std::invalid_argument("Empty input image provided");
            }
        }

        for (size_t i = 0; i < model_info_.input_names.size(); ++i) {
            const auto& input_name = model_info_.input_names[i];
            const auto& input_shape = model_info_.input_shapes[i];

            if (input_shape.size() >= 3) {
                std::vector<uint8_t> batched;
                for (const auto& img : imgs) {
                    auto buf = preprocessor_->preprocess(img.view());
                    batched.insert(batched.end(), buf.begin(), buf.end());
                }
                results.push_back(std::move(batched));
            } else if (input_name == "orig_target_sizes" || input_name == "orig_size") {
                std::vector<int64_t> all_sizes;
                all_sizes.reserve(imgs.size() * 2);
                for (const auto& img : imgs) {
                    all_sizes.push_back(static_cast<int64_t>(img.cols()));
                    all_sizes.push_back(static_cast<int64_t>(img.rows()));
                }
                const auto* begin = reinterpret_cast<const uint8_t*>(all_sizes.data());
                const auto* end = begin + all_sizes.size() * sizeof(int64_t);
                results.emplace_back(begin, end);
            } else {
                results.emplace_back();
            }
        }

        return results;
    }

  private:
    std::unique_ptr<Preprocessor> preprocessor_;
    ModelInfo model_info_;
};

} // namespace

HumanPoseEstimation2DTask::HumanPoseEstimation2DTask(const ModelInfo& model_info, const std::string& model_type,
                                                     float confidence_threshold, float nms_threshold)
    : TaskInterface(model_info), model_type_(detectModelType(model_type)), model_name_(model_type) {

    vision::Size input_size(input_width_, input_height_);

    preprocess_strategy_ = createPreprocessStrategy(model_type_, input_size);
    if (!preprocess_strategy_) {
        throw std::invalid_argument("Unsupported pose model type: " + model_name_);
    }

    postprocessor_ = createPostprocessor(model_type_, input_size, confidence_threshold, nms_threshold);
    if (!postprocessor_) {
        throw std::invalid_argument("Unsupported pose model type: " + model_name_);
    }
}

HumanPoseEstimation2DTask::~HumanPoseEstimation2DTask() = default;

std::vector<std::vector<uint8_t>> HumanPoseEstimation2DTask::preprocess(const std::vector<vision::Image>& imgs) {
    return preprocess_strategy_->preprocess(imgs);
}

std::vector<Result> HumanPoseEstimation2DTask::postprocess(const vision::Size& frame_size,
                                                           const std::vector<Tensor>& tensors) {

    vision::Size input_size(input_width_, input_height_);

    auto poses = postprocessor_->postprocess(tensors, frame_size, input_size);

    std::vector<Result> results;
    results.reserve(poses.size());
    for (const auto& pose : poses) {
        results.emplace_back(pose);
    }
    return results;
}

HumanPoseEstimation2DTask::ModelType HumanPoseEstimation2DTask::detectModelType(const std::string& model_type) {
    std::string lower_name = model_type;
    std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(),
                   [](unsigned char character) { return static_cast<char>(std::tolower(character)); });

    if (lower_name.find("rfdetr") == 0 &&
        (lower_name.find("pose") != std::string::npos || lower_name.find("keypoint") != std::string::npos ||
         lower_name.find("kpt") != std::string::npos)) {
        return ModelType::RFDETRPOSE;
    }
    if (lower_name.find("yolo") == 0) {
        return ModelType::YOLO;
    }
    if (lower_name == "vitpose") {
        return ModelType::VITPOSE;
    }
    if (lower_name.find("ecpose") == 0 ||
        (lower_name.find("edgecrafter") == 0 && lower_name.find("pose") != std::string::npos)) {
        return ModelType::EDGECRAFTER;
    }
    if (lower_name.find("gtr") == 0 && lower_name.find("pose") != std::string::npos) {
        return ModelType::GTR;
    }

    return ModelType::UNKNOWN;
}

std::unique_ptr<Preprocessor> HumanPoseEstimation2DTask::createPreprocessor(ModelType type,
                                                                            const vision::Size& input_size) {
    switch (type) {
    case ModelType::RFDETRPOSE:
        return std::make_unique<RfDetrPreprocessor>(input_size);

    case ModelType::YOLO:
        return std::make_unique<YoloPreprocessor>(input_size);

    case ModelType::VITPOSE:
    case ModelType::EDGECRAFTER:
    case ModelType::GTR: {
        PreprocessConfig config;
        config.input_size = input_size;
        config.format = ImageFormat::NCHW;
        config.data_type = DataType::FLOAT32;
        config.normalize = true;
        config.apply_imagenet_norm = true;
        config.bgr_to_rgb = true;
        return std::make_unique<Preprocessor>(config);
    }

    default:
        return nullptr;
    }
}

std::unique_ptr<PosePreprocessStrategy>
HumanPoseEstimation2DTask::createPreprocessStrategy(ModelType type, const vision::Size& input_size) {
    auto preprocessor = createPreprocessor(type, input_size);
    if (!preprocessor) {
        return nullptr;
    }
    preprocessor->applyImageInputType(model_info_);

    if (type == ModelType::EDGECRAFTER || type == ModelType::GTR) {
        return std::make_unique<ModelInputPosePreprocessStrategy>(std::move(preprocessor), model_info_);
    }

    return std::make_unique<SingleInputPosePreprocessStrategy>(std::move(preprocessor));
}

std::unique_ptr<PosePostprocessor> HumanPoseEstimation2DTask::createPostprocessor(ModelType type,
                                                                                  const vision::Size& input_size,
                                                                                  float confidence_threshold,
                                                                                  float nms_threshold) {
    switch (type) {
    case ModelType::RFDETRPOSE:
        return std::make_unique<RfDetrPosePostprocessor>(input_size, confidence_threshold,
                                                         kDefaultRfDetrKeypointUncertaintyAlpha);

    case ModelType::YOLO:
        return std::make_unique<YoloPosePostprocessor>(input_size, confidence_threshold, nms_threshold,
                                                       model_name_.find("26") != std::string::npos);

    case ModelType::VITPOSE:
        return std::make_unique<ViTPosePostprocessor>();

    case ModelType::EDGECRAFTER:
        return std::make_unique<EdgeCrafterPosePostprocessor>(
            confidence_threshold, kDefaultEdgeCrafterKeypointThreshold, model_info_.output_names);

    case ModelType::GTR: {
        static const std::vector<std::string> kGtrDefaultOutputNames = {"scores", "labels", "keypoints"};
        const auto& output_names = model_info_.output_names.empty() ? kGtrDefaultOutputNames : model_info_.output_names;
        return std::make_unique<EdgeCrafterPosePostprocessor>(confidence_threshold,
                                                              kDefaultEdgeCrafterKeypointThreshold, output_names);
    }

    default:
        return nullptr;
    }
}

} // namespace neuriplo_tasks
