# H2-DETR Detection ONNX Export

Export an H2-DETR detection checkpoint to ONNX for use with C++ inference.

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

# 3. Download a detection checkpoint (n, s, m, l, x)
curl -L -o h2detr_s.pth \
  https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_s.pth

# 4. Export to ONNX
python tools/deployment/export_onnx.py \
  -c configs/h2detr/h2detr_s.yml \
  -r h2detr_s.pth \
  --check \
  --simplify
```

Available detection checkpoints and configs:

| Model | Config | Weights |
|-------|--------|---------|
| H2-DETR-N | `configs/h2detr/h2detr_n.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_n.pth` |
| H2-DETR-S | `configs/h2detr/h2detr_s.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_s.pth` |
| H2-DETR-M | `configs/h2detr/h2detr_m.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_m.pth` |
| H2-DETR-L | `configs/h2detr/h2detr_l.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_l.pth` |
| H2-DETR-X | `configs/h2detr/h2detr_x.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_x.pth` |
| H2-DETR-S VisDrone | `configs/visdrone/h2detr_s_visdrone.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_visdrone_s.pth` |
| H2-DETR-M VisDrone | `configs/visdrone/h2detr_m_visdrone.yml` | `https://github.com/capsule2077/H2-DETR/releases/download/v1/h2detr_visdrone_m.pth` |

The exported `h2detr_s.onnx` (and optional `h2detr_s.onnx.data`) is written
next to the checkpoint.

## ONNX I/O Contract

| Role    | Name               | Dtype  | Shape            | Description                          |
|---------|--------------------|--------|------------------|--------------------------------------|
| Input   | `images`           | float  | `[1, 3, H, W]`   | NCHW preprocessed image              |
| Input   | `orig_target_sizes`| int64  | `[1, 2]`         | Original image `[width, height]`     |
| Output  | `labels`           | int64  | `[1, 300]`       | Class IDs (0-indexed COCO by default)|
| Output  | `boxes`            | float  | `[1, 300, 4]`    | `[x1, y1, x2, y2]` in orig coords   |
| Output  | `scores`           | float  | `[1, 300]`       | Confidence scores                    |

The upstream exporter marks the input batch dimension symbolic (`N`), but the
traced graph only runs at batch size 1: a batch-2 call fails in the decoder
`GatherElements` node. Keep `N = 1` for exported H2-DETR graphs.

Preprocessing: direct resize to `[H, W]` (no letterbox) → BGR to RGB → scale
to `[0,1]` → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`,
`std=[0.229, 0.224, 0.225]`).

The ONNX graph handles top-k selection and box coordinate scaling to
`orig_target_sizes` internally. If `ModelInfo::output_names` is provided, the
C++ postprocessor resolves tensors by exact output name (`labels`, `boxes`,
`scores`); omitted names keep the documented default order.

## `TaskFactory` usage

Route with any normalized type string starting with `h2detr` that does not
contain `seg`, e.g. `h2detr`, `h2detr_s`, `h2detr_m`, `h2detr_l`,
`h2detr_visdrone_s`. H2-DETR uses the same two-input, ImageNet-normalized
EdgeCrafter contract and reuses the EdgeCrafter detection postprocessor.
