#include "neuriplo/tasks/depth_estimation/depth_anything_3_metric_postprocessor.hpp"

namespace neuriplo_tasks {

namespace {
constexpr float kMetricScaleDivisor = 300.0f;
}

DepthAnything3MetricPostprocessor::DepthAnything3MetricPostprocessor(float focal_length_px)
    : focal_length_px_(focal_length_px) {}

std::vector<DepthEstimation>
DepthAnything3MetricPostprocessor::postprocess(const std::vector<TensorElement>& depth_output,
                                               const std::vector<int64_t>& shape, const Size& frame_size) {
    auto results = base_.postprocess(depth_output, shape, frame_size);
    const float scale = focal_length_px_ / kMetricScaleDivisor;

    for (auto& result : results) {
        const auto& depth = toImage(result.depth);
        if (depth.empty()) {
            continue;
        }
        result.depth = fromImage(depth.convertedTo(vision::PixelType::Float32, scale, 0.0));
        result.min_depth *= scale;
        result.max_depth *= scale;
    }

    return results;
}

} // namespace neuriplo_tasks
