# H2-DETR detection and instance segmentation — Validation

Written before implementation; Results filled in after.

## Checks

- V-1 — `TaskFactory` routes `h2detr`, `h2detr_n`, `h2detr_s`, `h2detr_m`,
  `h2detr_l`, `h2detr_x`, `h2detr_visdrone_s`, and mixed-case/hyphen/underscore
  spellings to `TaskType::Detection`.
- V-2 — `TaskFactory` routes `h2detrseg`, `h2detr_seg_s`, `h2detr-seg-m`,
  `h2detr_seg_l`, `h2detr_seg_x`, and mixed-case/hyphen/underscore spellings to
  `TaskType::InstanceSegmentation`, and segmentation matchers precede generic
  detection.
- V-3 — H2-DETR preprocessing returns two buffers: `[images]` float32 NCHW at
  the model input size with ImageNet normalization (single synthetic pixel
  check) and `orig_target_sizes` as original `[width, height]` in the runtime
  datatype, for both detection and segmentation.
- V-4 — H2-DETR detection postprocessing resolves `labels`, `boxes`, `scores`
  by name (including reordered outputs), filters by confidence threshold, and
  returns `Detection` class/confidence/xyxy box in original pixels.
- V-5 — H2-DETR segmentation postprocessing resolves four outputs by name,
  clamps boxes, resizes mask logits to the frame, thresholds with
  `mask_threshold`, and returns `InstanceSegmentation` masks; polygon output
  remains available via the shared `InstanceSegmentationTask`.
- V-6 — Batched detection/segmentation outputs (`N > 1`) decode per batch entry
  through the shared EdgeCrafter postprocessors.
- V-7 — README features and model list document H2-DETR aliases; every quoted
  alias routes via `TaskFactory` (`test_factory_aliases`); export guides and
  index links point to existing files; license note present.
- V-8 — Real ONNX verification: export `h2detr_n` (and `h2detr_seg_s` if
  feasible) with the upstream exporter, record ONNX input/output contract and
  hashes, run ONNX Runtime on a C++-preprocessed buffer, and compare C++ task
  postprocess results against the Python reference decode. If weights/export
  cannot run in this environment, record "not executed" rather than pass.
- V-9 — Gate green: clang-format-21 `--dry-run --Werror`, cppcheck,
  `-DWERROR=ON` build, `ctest --output-on-failure`, valgrind (if available),
  `git diff --check`.

## Results

- V-1 — **pass**: `H2DetrFactoryRoutingTest.DetectionModels` and
  `TaskFactoryTest.SpecificH2DetrAliasesRouteBySegSuffix` cover all listed
  detection aliases and normalization forms.
- V-2 — **pass**: `H2DetrFactoryRoutingTest.SegmentationModels` and
  `SegmentationMatcherPrecedesDetection` cover all listed segmentation aliases;
  `test_task_factory` passes with H2-DETR segmentation/detection precedence.
- V-3 — **pass**: `H2DetrDetectionTaskTest.DirectTaskUsesEdgeCrafterContract`
  and `H2DetrInstanceSegmentationTaskTest.DirectTaskUsesEdgeCrafterContract`
  assert two buffers, `3*640*640*4` image bytes, ImageNet-normalized pixel
  value for input 127, int64 original-size buffer `[456, 123]`.
- V-4 — **pass**: `H2DetrDetectionTest.ResolvesOutputNamesAndBuildsDetection`
  reorders outputs to `scores`, `labels`, `boxes` and verifies class 5,
  confidence 0.9, box `(100,100,200,200)`; low-score entries are dropped.
- V-5 — **pass**: `H2DetrSegmentationTest.ResolvesOutputNamesAndBuildsMask`
  resolves reordered four outputs, clamps/builds full-frame mask
  (`640x480`, foreground inside box, background outside);
  `PolygonOutputAvailableThroughTaskConfig` verifies polygon mode via
  `TaskConfig::segmentation_output`.
- V-6 — **pass (synthetic tensors)**: `H2DetrDetectionTest.SplitsBatchedOutputs`
  and `H2DetrSegmentationTest.SplitsBatchedOutputs` decode `N=2` tensors into
  two results each. **Caveat:** the upstream H2-DETR ONNX export declares
  symbolic batch `N` on inputs but fails at runtime for `N=2` in the decoder
  `GatherElements` node; documented in both export guides and the batch matrix.
- V-7 — **pass**: `test_factory_aliases` passes, README feature bullets and
  model-list aliases route, export guides exist at
  `export/detection/h2detr/README.md` and
  `export/segmentation/h2detr/README.md`, and both include the non-commercial
  license warning. External H2-DETR repo/license URLs return HTTP 200; the
  repository blob URLs for the new docs resolve after merge (404 before push).
- V-8 — **pass**: exported with upstream `tools/deployment/export_onnx.py`
  (no `--simplify`) using Python 3.11.15, torch `2.8.0+cpu`, torchvision
  `0.23.0+cpu`, onnx `1.24.0`, onnxruntime `1.32.0` (CPU). Evidence:

  | Artifact | Bytes | SHA256 |
  |----------|-------|--------|
  | `h2detr_n.pth` | 16,510,238 | `4efcb3a362266122bf2c8fa4ffd07149efbd8bf2a65c39e3e29dc9aecdbbabaf` |
  | `h2detr_n.onnx` | 16,627,624 | `dedbcd55e878216438006805e52d8b16b9e6ff8aec84c65e5c377c7170ac07a0` |
  | `h2detr_seg_s.pth` | 43,209,686 | `8a503dff8c9e51c4b6e01f532a9e09f8523737cab9debd14d86e97c3565da9da` |
  | `h2detr_seg_s.onnx` | 39,672,116 | `5fdef3bb6aee48028c51734da87fce0825c77b5ea391857a0b6f411804795dbd` |

  Graph facts: opset 18, ir_version 8; detection 3,092 nodes, segmentation
  extra mask output. Inputs `images` float32 (symbolic batch `N`, `3x640x640`)
  and `orig_target_sizes` int64 `[N,2]`. Outputs detected as
  `labels int64 [1,300]`, `boxes float32 [1,300,4]`, `scores float32 [1,300]`
  and for segmentation `masks float32 [1,300,160,160]`.

  `dog.jpg` (`768x576`) through C++ `TaskFactory` preprocess → ONNX Runtime on
  the C++ buffer → C++ postprocess matched the Python reference decode exactly:
  - Detection (`h2detr_n`, threshold 0.4): 5/5 identical class IDs, scores to
    6 decimals, and integer boxes:
    `class=1 score=0.903167 bbox=128,130,438,290`,
    `class=16 score=0.900864 bbox=131,220,178,319`,
    `class=2 score=0.737341 bbox=467,74,213,95`,
    `class=3 score=0.635963 bbox=56,71,58,53`,
    `class=7 score=0.457219 bbox=467,74,215,96`.
  - Segmentation (`h2detr_seg_s`, threshold 0.4, `mask_threshold=0.0`):
    5/5 identical class IDs, scores, boxes, and mask areas
    (`36046`, `54330`, `12826`, `1668`, `12597`; frame `768x576`).
  - C++ preprocessed float buffer vs torchvision `Resize(640,640)` + normalize
    had mean abs diff `0.0139`, max `0.4552` (bilinear/antialias kernel
    difference); both preprocessing paths yield the same five dog-image
    detections with boxes within ~2 px.
  - Batch 2 ORT probe failed in `/model/decoder/GatherElements` for both
    exports as noted in V-6.

- V-9 — **pass** locally except valgrind: `clang-format-21 --dry-run --Werror`
  clean, `cppcheck --enable=warning --error-exitcode=1 -I include src/` clean
  (68 files), `cmake -S . -B build -DBUILD_TESTS=ON -DWERROR=ON` build clean,
  `ctest --test-dir build --output-on-failure` 35/35 green (including new
  `test_h2detr` 10/10), `git diff --check` clean. Valgrind and clang-tidy-18
  are not installed in this environment (not executed; CI covers them).
