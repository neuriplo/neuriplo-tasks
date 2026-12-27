# H2-DETR Instance Segmentation ONNX Export

Export an H2-DETR instance-segmentation checkpoint to ONNX for use with C++
inference.

> **License:** H2-DETR code and model weights are released under the
> [H2-DETR Non-Commercial License](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/main/LICENSE.md).
> Commercial use requires a separate license from Intellindust. Do not commit
> checkpoints or ONNX files to `neuriplo-tasks`.

## Prerequisites

- Python 3.11
- Git

## Steps

```bash
# 1. Clone H2-DETR
git clone --depth 1 https://github.com/Intellindust-AI-Lab/H2-DETR
cd H2-DETR

# 2. Create virtual environment and install dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install onnx onnxsim onnxscript

# 3. Download a segmentation checkpoint (s, m, l, x)
curl -L -o h2detr_seg_s.pth \
  https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_s.pth

# 4. Export to ONNX
python tools/deployment/export_onnx.py \
  -c configs/h2detr_seg/h2detr_seg_s.yml \
  -r h2detr_seg_s.pth \
  --check \
  --simplify
```

Available segmentation checkpoints and configs:

| Model | Config | Weights |
|-------|--------|---------|
| H2-DETR-S Seg | `configs/h2detr_seg/h2detr_seg_s.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_s.pth` |
| H2-DETR-M Seg | `configs/h2detr_seg/h2detr_seg_m.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_m.pth` |
| H2-DETR-L Seg | `configs/h2detr_seg/h2detr_seg_l.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_l.pth` |
| H2-DETR-X Seg | `configs/h2detr_seg/h2detr_seg_x.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_seg_x.pth` |

The exported `h2detr_seg_s.onnx` (and optional `h2detr_seg_s.onnx.data`) is
written next to the checkpoint.

## ONNX I/O Contract

| Role    | Name               | Dtype  | Shape            | Description                          |
|---------|--------------------|--------|------------------|--------------------------------------|
| Input   | `images`           | float  | `[1, 3, H, W]`   | NCHW preprocessed image              |
| Input   | `orig_target_sizes`| int64  | `[1, 2]`         | Original image `[width, height]`     |
| Output  | `labels`           | int64  | `[1, 300]`       | Class IDs (0-indexed COCO by default)|
| Output  | `boxes`            | float  | `[1, 300, 4]`    | `[x1, y1, x2, y2]` in orig coords   |
| Output  | `scores`           | float  | `[1, 300]`       | Confidence scores                    |
| Output  | `masks`            | float  | `[1, 300, MH, MW]`| Per-instance mask logits            |

The upstream exporter marks the input batch dimension symbolic (`N`), but the
traced graph only runs at batch size 1: a batch-2 call fails in the decoder
`GatherElements` node. Keep `N = 1` for exported H2-DETR graphs.

Preprocessing: direct resize to `[H, W]` (no letterbox) → BGR to RGB → scale
to `[0,1]` → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`,
`std=[0.229, 0.224, 0.225]`).

For a 640×640 input the segmentation head emits `160×160` mask logits
(`mask_downsample_ratio = 4`). The C++ postprocessor resizes them to the
original frame, thresholds with `TaskConfig::mask_threshold`, and clips the
mask to the box. Upstream's ONNX example thresholds resized logits at `0.0`;
set `TaskConfig::mask_threshold = 0.0f` for exact upstream behavior (the
library default is `0.5f`).

The ONNX graph handles top-k selection and box coordinate scaling internally.
If `ModelInfo::output_names` is provided, the C++ postprocessor resolves
tensors by exact output name (`labels`, `boxes`, `scores`, `masks`); omitted
names keep the documented default order.

## `TaskFactory` usage

Route with any normalized type string starting with `h2detr` and containing
`seg`, e.g. `h2detr_seg_s`, `h2detr_seg_m`, `h2detr_seg_l`, `h2detr_seg_x`.
H2-DETR segmentation reuses the EdgeCrafter two-input preprocessor and
four-output segmentation postprocessor.
