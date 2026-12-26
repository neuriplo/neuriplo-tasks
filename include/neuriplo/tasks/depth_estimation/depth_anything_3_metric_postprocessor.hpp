#pragma once

#include "neuriplo/tasks/depth_estimation/depth_anything_v2_postprocessor.hpp"

namespace neuriplo_tasks {

/**
 * @brief Depth Anything 3 metric postprocessor
 *
 * Decodes the shared `[B,H,W]` depth layout and converts upstream canonical
 * output to metric depth in meters using `focal_length_px * net_output / 300`.
 * `depth`, `min_depth`, and `max_depth` are in meters; `normalized_depth`
 * remains the min/max [0,1] visualization map.
 */
class DepthAnything3MetricPostprocessor : public DepthEstimationPostprocessor {
  public:
    explicit DepthAnything3MetricPostprocessor(float focal_length_px);

    std::vector<DepthEstimation> postprocess(const std::vector<TensorElement>& depth_output,
                                             const std::vector<int64_t>& shape, const Size& frame_size) override;

  private:
    DepthAnythingV2Postprocessor base_;
    float focal_length_px_{0.0f};
};

} // namespace neuriplo_tasks
