# Plan — MatchAnything keypoint matching decoder

Task groups in dependency order. Each ends in something observable.
Group 1 was completed before touching `include/` or `src/`.

## 1. Spec packet

Write `requirements.md`, this plan, and `validation.md` — including the checks
that define done — before touching `include/` or `src/`.

**Observable:** three documents exist and agree with the constitution's
constraint check.

## 2. Export and probe a real ONNX file (before any decoder)

- Export `zju-community/matchanything_eloftr` at `832x832` to a scratch path
  (`/tmp/opencode/matchanything/`, never committed) with a wrapper returning
  `(matches, matching_scores, keypoints)`.
- Add `export/keypoint_matching/export_matchanything.py` and
  `export/keypoint_matching/probe_matchanything.py`.
- Probe graph I/O, preprocessing parity, output values, dense slot semantics,
  cross-index pairing, threshold counts, and side-0/side-1 symmetry on the
  Capitol pair. Compare PyTorch vs ONNX Runtime outputs.

**Observable:** verified contract table in the export guide; probe script
prints the contract and sample decoded matches.

## 3. Preprocessor + task wiring

- Add `include/neuriplo/tasks/keypoint_matching/matchanything_preprocessor.hpp`
  and `src/keypoint_matching/matchanything_preprocessor.cpp`: single packed
  `[2, 3, H, W]` float32 grayscale buffer, default 832x832, copy-free resize
  path consistent with `SuperGluePreprocessor`.
- `KeypointMatchingTask`: include/select `MatchAnythingPreprocessor` for
  `MATCH_ANYTHING`; default fallback input size 832x832; pass
  `match_score_threshold_` to `MatchAnythingPostprocessor`. Update CMake source
  and header lists.

**Observable:** library builds; task preprocess for `matchanything` emits one
buffer of `2 * 3 * 832 * 832 * 4` bytes (or the `ModelInfo` input size).

## 4. Decoder

- Update `matchanything_postprocessor.hpp` contract docs and constructor.
- Implement `MatchAnythingPostprocessor::postprocess`: classify outputs by
  shape/element type, validate shapes/counts, decode cross-index dense slots,
  rescale normalized keypoints to original image sizes, strict score
  threshold, skip unmatched / out-of-range entries, emit matched-only
  keypoint arrays and sequential matches.

**Observable:** unit decode of verified values matches the Python probe; no
`std::logic_error` remains for `matchanything`.

## 5. Tests and consumer documentation

- `tests/test_keypoint_matching.cpp`: update generic two-buffer test to
  FlexGlue; replace the throw test with MatchAnything preprocess values,
  verified decode values (including decoy same-slot keypoint), threshold,
  malformed tensors, task-level wiring/scaling.
- Update `README.md`, `export/keypoint_matching/README.md`,
  `export/README.md`, `docs/batch_support_matrix.md`, `CHANGELOG.md`,
  `specs/roadmap.md`.

**Observable:** `ctest` green; README model-type contract test passes.

## 6. Gate

Run the local gate from `AGENTS.md`: clang-format, cppcheck, `-DWERROR=ON`
configure/build, `ctest`, and Valgrind if available. Record honest evidence in
`validation.md`.

**Observable:** all runnable checks green before review.
