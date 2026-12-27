# GTR dense-prediction model family — Validation

Written before implementation; Results filled in after.

## Checks

- V-1 — `TaskFactory` routes `gtr`, `gtr_s`, `gtr_m`, `gtr_l`, `gtr_x`,
  `gtr_s_obj365`, and mixed-case/hyphen/underscore variants to
  `TaskType::Detection`.
- V-2 — `TaskFactory` routes `gtrseg`, `gtr_seg_s`, `gtrseg_s_coco`, and
  mixed-case variants to `TaskType::InstanceSegmentation`.
- V-3 — `TaskFactory` routes `gtrpose`, `gtr_pose_s`, `gtrpose_s_coco`, and
  mixed-case variants to `TaskType::HumanPoseEstimation2D`.
- V-4 — `TaskFactory` routes `gtrdepth`, `gtr_depth_s`, `gtrdepth_m`, and
  mixed-case variants to `TaskType::DepthEstimation`.
- V-5 — GTR semantic-segmentation (`gtr_semseg*`, `gtr_semantic_seg`) and
  oriented-detection (`gtrobb*`, `gtr_obb*`, `gtr_oriented*`) names are
  rejected with `std::invalid_argument`.
- V-6 — Detection/segmentation/pose preprocessing returns two buffers with
  ImageNet normalization and original-image `[width,height]` int64 sizes; depth
  preprocessing returns one ImageNet-normalized `[3,640,640]` buffer.
- V-7 — Detection resolves output names and builds detections; segmentation
  resolves four outputs and builds mask at frame size; pose decodes
  `scores`/`labels`/`keypoints` (explicit names and GTR default order), maps
  person label to class 0, and derives bbox; depth decodes `[1,H,W]` metric
  values without focal scaling and resizes to frame.
- V-8 — README features/model list document GTR aliases and links; every quoted
  alias routes (`test_factory_aliases`); export guides exist; MIT/license note
  present; unsupported GTR tasks documented.
- V-9 — Real ONNX verification: export GTR-S detection/segmentation/pose/depth
  with upstream exporter (`--gla primitive`, `--postproc` where supported);
  record hashes/graph contracts; run ONNX Runtime on C++-preprocessed buffers;
  compare C++ task results against Python reference. If export cannot run in
  this environment, record "not executed".
- V-10 — Gate green: clang-format-21, cppcheck, `-DWERROR=ON` build, full
  `ctest`, valgrind if available, `git diff --check`.

## Results

- V-1 — **pass**: `GtrFactoryRoutingTest.DetectionModels` and
  `TaskFactoryTest.GtrAliasesRouteByTaskMarker` cover all listed aliases and
  normalization forms.
- V-2 — **pass**: `GtrFactoryRoutingTest.SegmentationModels` and
  `TaskFactoryTest.GtrAliasesRouteByTaskMarker` cover `gtrseg*` and
  `gtr_seg*` forms.
- V-3 — **pass**: `GtrFactoryRoutingTest.PoseModels` and
  `TaskFactoryTest.GtrAliasesRouteByTaskMarker` cover `gtrpose*` and
  `gtr_pose*` forms.
- V-4 — **pass**: `GtrFactoryRoutingTest.DepthModels` and
  `TaskFactoryTest.GtrAliasesRouteByTaskMarker` cover `gtrdepth*` and
  `gtr_depth*` forms.
- V-5 — **pass**: `GtrFactoryRoutingTest.UnsupportedTasksAreRejected` and
  `TaskFactoryTest.GtrAliasesRouteByTaskMarker` assert `std::invalid_argument`
  for semantic-segmentation and OBB names.
- V-6 — **pass**: `GtrTaskTest.Detection/Segmentation/PosePreprocessUsesImageNetAndOriginalSize`
  assert two buffers, `3*640*640*4` image bytes, normalized pixel for input
  127, and int64 `[456,123]`; `DepthPreprocessUsesImageNetNormalization`
  asserts one `3*640*640*4` normalized buffer.
- V-7 — **pass**: `GtrDetectionTest.ResolvesOutputNamesAndBuildsDetection`,
  `GtrSegmentationTest.BuildsMaskFromLogits`,
  `GtrPoseTest.DecodesKeypointsInGtrOutputOrder`,
  `GtrPoseTest.DefaultOutputOrderUsesScoresLabelsKeypoints`, and
  `GtrDepthTest.DecodesMetricDepthMap` cover output resolution, person label
  mapping/bbox derivation, mask sizing/cropping, and metric depth values.
- V-8 — **pass**: `test_factory_aliases` and `test_readme_model_types` pass;
  README documents `gtr`, `gtrseg`, `gtrpose`, `gtrdepth` and notes unsupported
  semantic segmentation/OBB; four export guides exist with MIT/weights notes.
- V-9 — **pass**: exported GTR-S checkpoints with upstream
  `tensorrt_plugin/export_onnx.py --gla primitive --no-simplify` (`--postproc`
  for detection/segmentation/pose) using Python 3.12.12, torch `2.16.0+cpu`,
  onnx `1.24.0`, onnxruntime `1.32.0`, flash-linear-attention `0.5.0` +
  fla-core `0.5.0`, triton `3.6.0` (CPU fallback), scipy `1.18.1`. The temp
  export wrapper selected CPU because upstream hardcodes `cuda`; no upstream
  source was committed. Evidence:

  | Artifact | Bytes | SHA256 |
  |----------|-------|--------|
  | `gtr_s_coco.pth` | 97,639,281 | `69b8bed4d2bdddd8c965170195a6e40e6b848d13c9bb72f73776dfa0f5dd1979` |
  | `gtr_s.onnx` | 50,053,432 | `607fd3caa1f4190c66555391beff0aea5f4b2553eb452f8de69548e7081c073e` |
  | `gtrseg_s_coco.pth` | 101,893,297 | `14113f7b7cf367411a2977085043cecd327205aa1b77d5ed7a60f0a474281a24` |
  | `gtrseg_s.onnx` | 52,194,394 | `bc83eeb1ccf18a27803db1b8dd312250545b807173781e420a40983b31baa4d9` |
  | `gtrpose_s_coco.pth` | 96,159,895 | `ead7a3958a1103c2af5049c9cc6ad2572704c9fe7af3535f4828a00881c51fe8` |
  | `gtrpose_s.onnx` | 49,305,748 | `6df87cf2773f28f4d77cd6f1208a9ae1b12828e00364349bf0b24b0d84c46108` |
  | `gtrdepth_s.pth` | 92,313,253 | `e798c6347bc2228b2e42fb951da1afcca96425cd14fb34571145480412e8bb6c` |
  | `gtrdepth_s.onnx` | 46,218,999 | `af2314993911599bb68f9b06222421fc059d99123dc6530923d014d5e35133c2` |

  Graph facts (opset 17, 3,004/3,116/3,455/2,012 nodes):
  - detection: inputs `images [1,3,640,640]` float32, `orig_target_sizes
    [1,2]` int64; outputs `labels [1,300]` int64, `boxes [1,300,4]` float32,
    `scores [1,300]` float32.
  - segmentation: same inputs plus `masks [1,300,160,160]` float32 logits.
  - pose: same inputs; outputs `scores [1,60]` float32, `labels [1,60]` int64,
    `keypoints [1,60,17,2]` float32 already in original pixels; labels are all
    COCO person id 1 in the probe.
  - depth: single input `images [1,3,640,640]` float32; output `pred_depth
    [1,640,640]` float32 metric meters.

  C++ preprocess → ONNX Runtime on the C++ buffer → C++ postprocess matched the
  Python reference decode exactly:
  - detection (`dog.jpg` 768×576, threshold 0.4): 5/5 identical class IDs, scores
    to 6 decimals, integer boxes (bicycle, dog, truck, car, motorcycle;
    first: `class=1 score=0.929964 bbox=125,131,441,290`).
  - segmentation (`dog.jpg`, threshold 0.4, `mask_threshold=0.0`): 5/5
    identical class IDs/scores/boxes/mask areas (`56695`, `35605`, `12906`,
    `1687`, `12827`).
  - pose (`person.jpg` 640×424, threshold 0.25): 1/1 exact `score=0.950949`,
    17 keypoints, `bbox=196,121,69,238`, first keypoint `(245.331909,
    131.029541)`; COCO label 1 mapped to class 0.
  - depth (`dog.jpg`, `pred_depth`): min/max `1.633353/16.904570`, first/last
    `2.461458/1.969755` identical at 640×640; resized to the 768×576 frame
    produced `min=1.634969 max=16.900326` and `768x576` output.
  - C++ preprocessed float buffer vs torchvision `Resize(640,640)` + normalize:
    mean abs diff `0.0139`, max `0.4552` on `dog.jpg` (bilinear/antialias
    kernel difference; same five detections within ~2 px).
- V-10 — **pass** locally except valgrind: `clang-format-21 --dry-run --Werror`
  clean, cppcheck clean, `-DWERROR=ON` build clean, full `ctest` 36/36 green
  including new `test_gtr` 14/14, `git diff --check` clean. Valgrind and
  clang-tidy-18 are unavailable locally (not executed; CI covers them).
