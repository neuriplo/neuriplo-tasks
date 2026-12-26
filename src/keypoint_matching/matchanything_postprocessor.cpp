#include "neuriplo/tasks/keypoint_matching/matchanything_postprocessor.hpp"

#include "neuriplo/tasks/core/tensor_utils.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace neuriplo_tasks {

namespace {

struct MatchAnythingOutputs {
    const Tensor* keypoints{nullptr};
    const Tensor* matches{nullptr};
    const Tensor* scores{nullptr};
};

std::size_t elementCount(const Tensor& tensor) {
    std::size_t count = 1;
    for (int64_t dim : tensor.shape) {
        count *= static_cast<std::size_t>(dim);
    }
    return count;
}

bool holdsInteger(const Tensor& tensor) {
    return !tensor.data.empty() && !std::holds_alternative<float>(tensor.data.front());
}

/**
 * @brief Group the export's outputs by shape and element type
 *
 * `keypoints [1, 2, N, 2]` float, `matches [1, 2, N]` int and
 * `matching_scores [1, 2, N]` float. Shapes/element types identify them so a
 * different output order still decodes; unrelated tensors are ignored.
 */
MatchAnythingOutputs classifyOutputs(const std::vector<Tensor>& tensors) {
    MatchAnythingOutputs outputs;
    for (const Tensor& tensor : tensors) {
        const std::vector<int64_t>& shape = tensor.shape;
        if (shape.size() == 4 && shape[0] == 1 && shape[1] == 2 && shape[3] == 2) {
            if (!holdsInteger(tensor) && outputs.keypoints == nullptr) {
                outputs.keypoints = &tensor;
            }
            continue;
        }
        if (shape.size() == 3 && shape[0] == 1 && shape[1] == 2) {
            if (holdsInteger(tensor)) {
                if (outputs.matches == nullptr) {
                    outputs.matches = &tensor;
                }
            } else if (outputs.scores == nullptr) {
                outputs.scores = &tensor;
            }
        }
    }
    return outputs;
}

void requireShape(const Tensor& tensor, std::size_t expected_elements, const char* name) {
    if (elementCount(tensor) != tensor.data.size() || tensor.data.size() != expected_elements) {
        throw std::invalid_argument(std::string("MatchAnything '") + name + "' output expects " +
                                    std::to_string(expected_elements) + " elements but holds " +
                                    std::to_string(tensor.data.size()));
    }
}

} // namespace

MatchAnythingPostprocessor::MatchAnythingPostprocessor(float score_threshold) : score_threshold_(score_threshold) {}

KeypointMatching MatchAnythingPostprocessor::postprocess(const std::vector<Tensor>& tensors, const Size& source_size,
                                                         const Size& target_size) {
    if (tensors.empty()) {
        return {};
    }

    const MatchAnythingOutputs outputs = classifyOutputs(tensors);
    if (outputs.keypoints == nullptr) {
        throw std::invalid_argument("MatchAnything: no [1, 2, N, 2] float keypoints output found");
    }
    if (outputs.matches == nullptr) {
        throw std::invalid_argument("MatchAnything: no [1, 2, N] integer matches output found");
    }
    if (outputs.scores == nullptr) {
        throw std::invalid_argument("MatchAnything: no [1, 2, N] float matching_scores output found");
    }

    const std::size_t count = static_cast<std::size_t>(outputs.keypoints->shape[2]);
    requireShape(*outputs.keypoints, count * 4, "keypoints");
    requireShape(*outputs.matches, count * 2, "matches");
    requireShape(*outputs.scores, count * 2, "matching_scores");

    const std::vector<TensorElement>& keypoint_data = outputs.keypoints->data;
    const std::vector<TensorElement>& match_data = outputs.matches->data;
    const std::vector<TensorElement>& score_data = outputs.scores->data;

    KeypointMatching result;
    result.source_keypoints.reserve(count);
    result.target_keypoints.reserve(count);
    result.matches.reserve(count);

    // Side 0 slot j is keyed by target cell j and stores the matched source cell
    // i; the target keypoint for that match lives at side-1 slot i.
    for (std::size_t j = 0; j < count; ++j) {
        const float score = tensorElementToFloat(score_data[j]);
        if (!(score > score_threshold_)) {
            continue;
        }
        const int matched = tensorElementToInt(match_data[j]);
        if (matched < 0 || static_cast<std::size_t>(matched) >= count) {
            continue;
        }
        const std::size_t i = static_cast<std::size_t>(matched);

        Keypoint source;
        source.x = tensorElementToFloat(keypoint_data[j * 2]) * static_cast<float>(source_size.width);
        source.y = tensorElementToFloat(keypoint_data[(j * 2) + 1]) * static_cast<float>(source_size.height);

        Keypoint target;
        target.x = tensorElementToFloat(keypoint_data[(count + i) * 2]) * static_cast<float>(target_size.width);
        target.y = tensorElementToFloat(keypoint_data[((count + i) * 2) + 1]) * static_cast<float>(target_size.height);

        const int index = static_cast<int>(result.matches.size());
        result.source_keypoints.push_back(source);
        result.target_keypoints.push_back(target);
        result.matches.emplace_back(index, index, score);
    }

    return result;
}

} // namespace neuriplo_tasks
