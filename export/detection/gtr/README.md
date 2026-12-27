# GTR Detection ONNX Export

Export a GTR object-detection checkpoint to ONNX for use with C++ inference.

GTR code and weights are MIT-licensed. Weights live in the
[Phoenix8125/GTR](https://huggingface.co/Phoenix8125/GTR) Hugging Face
repository; do not commit checkpoints or ONNX files to `neuriplo-tasks`.

## Steps

```bash
# 1. Clone GTR
git clone --depth 1 https://github.com/Intellindust-AI-Lab/GTR
cd GTR

# 2. Reference environment (upstream requires CUDA for the exporter)
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install onnx onnxsim "onnxruntime>=1.32"

# 3. Download a detection checkpoint (S/M/L/X)
curl -L -o gtr_s_coco.pth \
  https://huggingface.co/Phoenix8125/GTR/resolve/main/det/gtr_s_coco.pth

# 4. Export with the postprocessor and the opset-17 primitive GLA path
python tensorrt_plugin/export_onnx.py \
  -c configs/det/coco_finetune/gtr_s.yml \
  --resume gtr_s_coco.pth \
  -o gtr_s.onnx \
  --gla primitive --postproc
```

The upstream exporter selects the EMA weights from the checkpoint and writes
`gtr_s.onnx` plus `gtr_s.meta.json`. `--gla primitive` keeps all GLA recurrence
ops as standard ONNX (`CumSum`/`Exp`/`MatMul`, opset 17); `--gla
linear_attention` is an alternative for ONNX Runtime >= 1.32 at opset 27.

Detection configs/weights: `configs/det/coco_finetune/gtr_{s,m,l,x}.yml` and
`https://huggingface.co/Phoenix8125/GTR/resolve/main/det/gtr_{s,m,l,x}_coco.pth`.

## ONNX I/O Contract

| Role    | Name               | Dtype  | Shape            | Description                          |
|---------|--------------------|--------|------------------|--------------------------------------|
| Input   | `images`           | float  | `[1, 3, H, W]`   | NCHW preprocessed image (640x640)    |
| Input   | `orig_target_sizes`| int64  | `[1, 2]`         | Original image `[width, height]`     |
| Output  | `labels`           | int64  | `[1, 300]`       | Class IDs (0-indexed COCO)           |
| Output  | `boxes`            | float  | `[1, 300, 4]`    | `[x1, y1, x2, y2]` in orig pixels    |
| Output  | `scores`           | float  | `[1, 300]`       | Confidence scores                    |

Preprocessing: direct resize to `[H, W]` (no letterbox) → BGR to RGB → scale
to `[0,1]` → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`,
`std=[0.229, 0.224, 0.225]`).

`TaskFactory` routes any normalized string starting with `gtr` without
`seg`/`pose`/`depth`/`obb`/`semseg` (e.g. `gtr`, `gtr_s`, `gtr_s_obj365`) to
`ObjectDetectionTask`, sharing the EdgeCrafter two-input contract and
postprocessor. If `ModelInfo::output_names` is provided, tensors are resolved
by name (`labels`, `boxes`, `scores`).
