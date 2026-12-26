# Validation — MatchAnything keypoint matching decoder

Written before implementation. Each requirement maps to an observable check;
the Results section records what was actually run, and a check that could not
be run is **not executed**, not a pass.

## Methodology stack

Selected with `select-development-methodologies` for the combined decoder,
app-integration, and evidence unit:

- **Spec-driven (SDD) intent:** `specs/2026-10-15-keypoint-matching` plus this
  packet (requirements, plan, validation) record scope and the verified ONNX
  contract; owner is the `neuriplo-tasks` maintainer, reviewed through the PR.
- **Demonstration-Driven reference:** the exported ONNX graph's own
  `(matches, matching_scores, keypoints)` values and the probe/comparison
  scripts are the concrete reference; they gate coordinate/index semantics.
- **Test-Driven (TDD) verification:** unit tests in
  `tests/test_keypoint_matching.cpp` cover preprocessing, verified-export
  excerpt decoding, threshold filtering, malformed tensors, and task wiring;
  run by `ctest` and CI.
- **Eval-Driven (EDD)-lite evidence:** match quality cannot be fully specified
  per input, so the Capitol reference pair records qualitative counts
  (`596` app matches at 0.25; `261` at 0.5) and geometric consistency
  (`369/707` vs `34/707` RANSAC inliers) rather than exact-match claims.
- **Explicit non-adoption:** BDD/Gherkin and ADD/ATDD are unnecessary here
  (no disputed cross-role acceptance criteria); PDD is not durable
  verification. Revisit if consumer acceptance or labelled matching-quality
  thresholds become contested.

## Checks

| # | Requirement | Check | Result |
|---|-------------|-------|--------|
| V-1 | R-1 preprocessing | `MatchAnythingPreprocessPacksOnePairBuffer` asserts one buffer of `2 * 3 * 832 * 832 * 4` bytes from a task with the export `ModelInfo`; `MatchAnythingPreprocessAppliesGrayscaleAndUnitScaling` asserts RGB weights, replicated planes, source/target slot order, and empty-image rejection | **pass** |
| V-2 | R-2 task wiring | `matchanything` task uses the export rank-5 `[1,2,3,832,832]` shape and falls back to 832x832 when absent; pair contract and factory routing tests unchanged | **pass** |
| V-3 | R-3 decode vs reference | Verified-export excerpt decodes to expected matched-only keypoints/matches/scores with cross-index pairing; full Capitol export decode in C++ equals Python decode (707 matches at threshold 0.0 and 592 at 0.25, identical coordinates/scores) | **pass** |
| V-4 | R-3 threshold | `MatchAnythingDropsMatchesBelowThreshold` keeps scores strictly greater than threshold; threshold above all scores yields zero matches and zero emitted keypoints | **pass** |
| V-5 | R-3 malformed tensors | Missing keypoints/matches/scores, wrong element count, or mismatched N rejects with `std::invalid_argument`; `-1` and out-of-range matched cells skipped; empty tensor list returns empty | **pass** |
| V-6 | R-4 tooling | `export_matchanything.py` reproduces the verified 832 graph (67 MB, opset 18, three named outputs); `probe_matchanything.py` prints the contract and decoded sample matches; cross-index geometry check matches evidence | **pass** |
| V-7 | R-5 tests | `tests/test_keypoint_matching.cpp` has 38 tests including preprocess, verified decode, threshold, malformed, fallback, and task scaling; generic two-buffer coverage retained via FlexGlue/direct preprocessor | **pass** |
| V-8 | R-6 docs | README feature bullet + `TASKFACTORY_MODEL_LIST` paragraph, export guide verified table/recipe/verification run, export/README, batch matrix row, CHANGELOG, roadmap updated; `test_readme_model_types` passed | **pass** |
| V-9 | Constitution | No new runtime deps in `src/`/`include/`; no OpenCV; result schema/TaskType unchanged; no ONNX/weights committed | **pass** |
| V-10 | Gate | clang-format-21 `--dry-run --Werror`, cppcheck, `-DWERROR=ON` build, `ctest --output-on-failure` | **pass** |
| V-11 | Gate (memory) | Valgrind on Debug test build | **not executed** — Valgrind unavailable locally; CI job covers it |

**Explicitly not executed / out of scope:**

- MatchAnything-RoMa or other backbone exports (no verified contract).
- Accuracy against labelled datasets (no evaluation harness).
- Batched multi-pair matching (out of scope by parent packet decision 2).
- clang-tidy-18 pinned locally; clang-tidy-21 was run on the new sources and
  reported no new-code diagnostics after adding explicit parentheses (only
  pre-existing warnings in untouched headers).

## Probe contract (verified 2026-12-26)

Exported `zju-community/matchanything_eloftr` (`transformers` 5.27.1,
`torch` 2.16.0+cpu, `onnxscript` 0.7.2) with `export_matchanything.py` at
`832x832`, opset 18. Probed the resulting 67 MB graph with ONNX Runtime 1.32.0
on the magicleap phototourism Capitol pair (`1016x762` / `1048x626`):

| Tensor | Shape | Meaning |
|--------|-------|---------|
| `pixel_values` (in) | `[1, 2, 3, 832, 832]` float32 | pair on axis 1, source first; grayscale replicated to 3 channels, `[0,1]`, no mean/std |
| `matches` | `[1, 2, 10816]` int64 | dense coarse-cell matches; `-1` unmatched |
| `matching_scores` | `[1, 2, 10816]` float32 | match confidence; `0.0` unmatched |
| `keypoints` | `[1, 2, 10816, 2]` float32 | normalized by model input `width`/`height` |

Dense sides are transposed arrays: side 0 slot `j` stores source cell
`i = matches[0][j]` and source coordinate `keypoints[0][j]`; side 1 slot `i`
stores target cell `j = matches[1][i]` and target coordinate `keypoints[1][i]`.
`probe_matchanything.py --threshold 0.25` reports 593 valid slots per side
encoding the same mutual match set; same-slot pairing (as in the current
transformers `post_process_keypoint_matching` helper) gives 34/707 RANSAC
inliers vs 369/707 for cross-index pairing on the Capitol pair.

PyTorch vs ONNX Runtime on the same `pixel_values`: `matches` exact,
`matching_scores` max delta `7.8e-6`, `keypoints` max delta `6.0e-8`.
Preprocessing via the probe's PIL path differs from the transformers
antialiased processor by max one 8-bit quantization step (`mean |diff| =
3.0e-6` on `[0,1]`).

## Evidence Log

| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| probe | `probe_matchanything.py --model model_832.onnx --source capitol1.jpg --target capitol2.jpg --threshold 0.25` | pass | 2026-12-26 | `N=10816`, 593 valid per side, mutual sets equal, sample cross-index matches printed |
| export | `export_matchanything.py --output model_script.onnx` | pass | 2026-12-26 | 67 MB, input `[1,2,3,832,832]`, outputs `matches`/`matching_scores`/`keypoints` |
| parity | PyTorch vs ORT on saved `input_832.npy` | pass | 2026-12-26 | matches exact; scores `7.8e-6`; keypoints `6.0e-8` |
| full-decode | scratch C++ `MatchAnythingPostprocessor` vs Python on full 10816-cell outputs | pass | 2026-12-26 | threshold 0.0: 707/707 identical lines; threshold 0.25: 592/592 identical lines |
| tests | `ctest --test-dir build --output-on-failure` | pass | 2026-12-26 | 34/34 suites; `test_keypoint_matching` 38/38 |
| static | `clang-format-21 --dry-run --Werror`; `cppcheck --error-exitcode=1` | pass | 2026-12-26 | all files formatted; 67 files checked clean |
| build | `cmake -S . -B build -DBUILD_TESTS=ON -DWERROR=ON` + build | pass | 2026-12-26 | warnings-as-errors build clean |

## Deviations

- The transformers `post_process_keypoint_matching` helper pairs
  `keypoints[1][j]` with `keypoints[0][j]`, but the graph's side 1 is keyed by
  first-image cells (`i = matches[0][j]`); the decoder intentionally decodes
  cross-index (`keypoints[1][matches[0][j]]`) and documents this in the guide
  and postprocessor header. Geometric and side-0/side-1 symmetry checks show
  the cross-index decode is the correct one.
- Probe-count difference (593 with PIL vs 592 with the transformers
  antialiased resize) is preprocessing-kernel rounding, not a decoder issue.
- Valgrind and clang-tidy-18 are unavailable locally; CI covers Valgrind and
  the pinned clang-tidy job.

## Definition of Done (integration)

- [x] Every runnable automatic/manual check executed, evidence recorded
- [x] Evidence traced to [R-n]; deviations documented
- [x] Spec, code, roadmap, and changelog agree — merge as one coherent change
- [x] Durable discoveries propagated to the guide/requirements
