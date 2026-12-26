#pragma once

#include "neuriplo/tasks/keypoint_matching/keypoint_matching_postprocessor.hpp"

namespace neuriplo_tasks {

/**
 * @brief MatchAnything postprocessor
 *
 * Decodes the verified transformers MatchAnything export
 * (`EfficientLoFTRForKeypointMatching`, e.g. `zju-community/matchanything_eloftr`
 * exported with `torch.onnx.export`). The graph takes the image pair as one
 * tensor, `pixel_values [1, 2, 3, 832, 832]`, and returns three dense coarse-grid
 * outputs, where `N` is the number of coarse cells (10816 at 832x832, read from
 * the tensors, never hardcoded):
 *
 * - `matches [1, 2, N]` int64 — `-1` when unmatched. Side 0 slot `j` is keyed
 *   by the second-image cell `j` and stores the matched first-image cell `i`;
 *   side 1 slot `i` stores the inverse `j`.
 * - `matching_scores [1, 2, N]` float32 — match confidence; `0.0` where
 *   unmatched. Mutual entries have equal scores on both sides.
 * - `keypoints [1, 2, N, 2]` float32 — refined coordinates normalized by the
 *   model input width/height. `keypoints[0][j]` is the first-image coordinate
 *   for side-0 slot `j`; `keypoints[1][i]` is the second-image coordinate for
 *   side-1 slot `i`. The two sides are transposed dense arrays, so a valid
 *   side-0 slot decodes with `i = matches[0][j]` and pairs `keypoints[0][j]`
 *   with `keypoints[1][i]` — not `keypoints[1][j]`.
 *
 * Tensors are identified by shape/element type, not position. Matches at or
 * below `score_threshold` and `-1`/out-of-range cells are dropped. Only matched
 * keypoints are emitted (one source and one target keypoint per kept match, with
 * sequential match indices); coordinates are scaled to each original image
 * size. The export carries no detector score, so `Keypoint::confidence` stays
 * at its default value; use `KeypointMatch::score` for match quality.
 *
 * Other MatchAnything backbones/exports (for example RoMa) are not verified and
 * are not supported here.
 */
class MatchAnythingPostprocessor : public KeypointMatchingPostprocessor {
  public:
    explicit MatchAnythingPostprocessor(float score_threshold = 0.0f);

    KeypointMatching postprocess(const std::vector<Tensor>& tensors, const Size& source_size,
                                 const Size& target_size) override;

  private:
    float score_threshold_{0.0f};
};

} // namespace neuriplo_tasks
