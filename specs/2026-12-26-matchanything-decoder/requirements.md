# Requirements — MatchAnything keypoint matching decoder

**Date:** 2026-12-26
**Branch:** `change/matchanything-decoder` → `main`
**Status:** Delivered on branch (validation recorded)
Parent packet: [2026-10-15-keypoint-matching](../2026-10-15-keypoint-matching/requirements.md)

## Goal

Finish MatchAnything support in `KeypointMatchingTask`: `matchanything*` is
already routed and constructs the task, but `MatchAnythingPostprocessor` throws
`std::logic_error` because no ONNX contract had been verified. This packet pins
the contract against a real export, adds a family preprocessor, implements the
decoder, and records the verified values in tests and docs.

## Verified ONNX contract (2026-12-26)

Source model: [`zju-community/matchanything_eloftr`](https://huggingface.co/zju-community/matchanything_eloftr),
a `transformers` `EfficientLoFTRForKeypointMatching` port of
[`zju3dv/MatchAnything`](https://github.com/zju3dv/MatchAnything)
(upstream source/weights are published through the Hugging Face Space
`LittleFrog/MatchAnything`). Exported with `torch.onnx.export(..., dynamo=True,
opset_version=18)` from a wrapper returning `(matches, matching_scores,
keypoints)`; probed with `export/keypoint_matching/probe_matchanything.py`
against CPU ONNX Runtime and compared with the PyTorch model (`matches` exact;
`matching_scores` max delta 7.8e-6; `keypoints` max delta 6.0e-8).

| Tensor | Shape | Meaning |
|--------|-------|---------|
| `pixel_values` (in) | `[1, 2, 3, 832, 832]` float32 | one packed pair input; pair on axis 1, source first; grayscale replicated to 3 channels, `[0, 1]`, no mean/std; squashed bilinear resize from the transformers `EfficientLoFTRImageProcessor` config |
| `matches` | `[1, 2, N]` int64 | dense coarse-cell matches; `-1` when unmatched; `N = 10816` for 832x832 (`104 x 104` coarse cells) |
| `matching_scores` | `[1, 2, N]` float32 | match confidence; `0.0` for unmatched slots |
| `keypoints` | `[1, 2, N, 2]` float32 | refined coordinates normalized by model-input `width`/`height`: `x / 832`, `y / 832` |

`N` is read from the output tensor shape, never hardcoded.

### Dense slot semantics

The two sides are transposed dense arrays over the same coarse-cell space:

- `matches[0][j] = i`: side 0 slot `j` is keyed by the **second-image** coarse
  cell `j` and stores the matched first-image cell `i`; `keypoints[0][j]` is
  the refined coordinate in the **first** image (`source`).
- `matches[1][i] = j`: side 1 slot `i` is keyed by the **first-image** coarse
  cell `i` and stores the matched second-image cell `j`; `keypoints[1][i]` is
  the refined coordinate in the **second** image (`target`).
- For a mutual match, `scores[0][j] == scores[1][i]`. A valid side-0 slot `j`
  therefore decodes to `i = matches[0][j]`, source keypoint
  `keypoints[0][j] * (source_w, source_h)`, target keypoint
  `keypoints[1][i] * (target_w, target_h)`, score `matching_scores[0][j]`.

Important consequence: `keypoints[1][j]` is **not** the target coordinate for
side-0 slot `j`; it is the coordinate for side-1 slot `j` (image-0 cell `j`).
The transformers `post_process_keypoint_matching` helper currently pairs
`keypoints[1][j]` with `keypoints[0][j]`; on the Capitol probe pair that yields
34/707 RANSAC inliers, while pairing `keypoints[1][matches[0][j]]` yields
369/707 and equals the side-1 decode exactly (707 matches, identical sets).
This decoder follows the verified cross-index pairing.

## In Scope

- [R-1] `MatchAnythingPreprocessor`: packs the pair into one `[2, 3, H, W]`
  float32 buffer (source slot first), grayscale replicated to 3 channels,
  RGB weights `0.2989 / 0.5870 / 0.1140`, `[0, 1]` scaling, BGR→RGB swap,
  bilinear resize, no mean/std. Default input size `832x832`; empty image
  rejected.
- [R-2] Task wiring: `ModelType::MATCH_ANYTHING` selects
  `MatchAnythingPreprocessor`; rank-5 `[1, 2, C, H, W]` input-size extraction
  covers the export; fallback for missing shape is `832x832`; threshold comes
  from `TaskConfig::confidence_threshold`; pair contract (`getRequiredFrames()
  == 2`, one result per pair) unchanged.
- [R-3] `MatchAnythingPostprocessor`: shape-driven classification of
  `[1, 2, N, 2]` float keypoints, `[1, 2, N]` int matches and `[1, 2, N]`
  float scores; validates element counts and N agreement; decodes cross-index
  pairs as above; keeps matches with `score > score_threshold_`; skips `-1`
  and out-of-range matched cell indices; scales normalized coordinates to each
  original image size. Emits one source keypoint and one target keypoint per
  kept match, with sequential match indices and raw match scores; keypoint
  `confidence` remains 0 (no detector score in the graph).
- [R-4] Export + probe tooling: `export/keypoint_matching/export_matchanything.py`
  reproduces the verified ONNX export from the HF model;
  `export/keypoint_matching/probe_matchanything.py` prints the graph contract
  and decoded values, including the cross-index check.
- [R-5] Tests in `tests/test_keypoint_matching.cpp`: packed buffer shape and
  grayscale/unit-scaling values, verified-export decode values including the
  transposed pairing and scaling to original sizes, threshold filtering,
  malformed/missing tensor rejection, task-level input size/wiring; keep
  generic two-buffer coverage via FlexGlue/direct preprocessor tests.
- [R-6] Docs: README feature bullet and `TASKFACTORY_MODEL_LIST` MatchAnything
  paragraph; `export/keypoint_matching/README.md` verified contract, export
  recipe, probe command, verification run, and status; `export/README.md`
  script references; `docs/batch_support_matrix.md` row; `CHANGELOG.md`
  `[Unreleased]`; `specs/roadmap.md` in-flight/status cleanup.

## Out of Scope

- **MatchAnything-RoMa** (`matchanything_roma`) and other backbone variants:
  routing stays prefix-based, but only the verified EfficientLoFTR
  `transformers` export is decoded. Any other export must be probed and gets
  its own contract.
- Dynamic input shapes / variable `N` across resolutions. The verified export
  is fixed at `832x832` (`N = 10816`); the decoder reads `N` from the tensors,
  but the exporter/preprocessor use 832.
- Batched multi-pair matching, fp16/quantized exports, and bundling ONNX or
  model weights in the repo (blocked extensions; artifacts stay local).
- Changes to `TaskInterface`, the `Result` variant, or `TaskType`.

## Decisions

- [D-1] Use the `transformers` HF model and a `torch.onnx.export` wrapper
  rather than `optimum-cli`. The wrapper returns the three tensors as named
  ONNX outputs; the export is verified numerically against PyTorch.
- [D-2] Pin `832x832` as the default/preprocessor size (the model's
  `preprocessor_config.json`) and read the size from `ModelInfo` when present;
  decoder derives `N` from output shapes so a future export at another square
  resolution still decodes if the contract is unchanged.
- [D-3] One packed buffer rather than the generic two-buffer preprocessor: the
  graph takes a single rank-5 `pixel_values` tensor with the pair on axis 1.
  Follows the per-family split precedent (SuperGlue, LightGlue).
- [D-4] Decode the transposed dense arrays with cross-index lookup
  (`keypoints[1][matches[0][j]]`), **not** the same-slot pairing used by the
  current transformers helper. Evidence: 369/707 vs 34/707 RANSAC inliers on
  the Capitol pair, and side-0/side-1 decodes produce identical match sets.
- [D-5] Emit matched-only keypoints (one per kept match) because the graph has
  no validity mask for its dense cell coordinates; unmatched slots are indexing
  artifacts. Sequential `KeypointMatch` indices refer to the emitted arrays.
- [D-6] Reuse `TaskConfig::confidence_threshold` with strict `>` (matching
  SuperGlue/LightGlue/FlexGlue); the graph itself already filters coarse
  matches at 0.2 (`coarse_matching_threshold`), so lower task thresholds do not
  invent matches. `Keypoint::confidence` stays 0.

## Constraint check against the constitution

- `mission.md`: pixels-in/results-out, no runtime calls, no model weights or
  ONNX files committed.
- `tech-stack.md`: routing already has both matcher layers; no new runtime
  dependency; decoder preserves the existing pair contract and result schema.
- `REPO_META.yaml`: no result-schema change; no new public dependency; ONNX /
  weight file extensions remain gitignored.
