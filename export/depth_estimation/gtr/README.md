# GTR Metric Depth ONNX Export

Export a GTR monocular metric-depth checkpoint to ONNX for use with C++
inference.

GTR code and weights are MIT-licensed. Weights live in
[Phoenix8125/GTR](https://huggingface.co/Phoenix8125/GTR); do not commit
checkpoints or ONNX files to `neuriplo-tasks`.

## Steps

```bash
# 1. Clone GTR and install the reference dependencies
git clone --depth 1 https://github.com/Intellindust-AI-Lab/GTR
cd GTR
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install onnx onnxsim "onnxruntime>=1.32"

# 2. Download a depth checkpoint (S/M/L/X)
curl -L -o gtrdepth_s.pth \
  https://huggingface.co/Phoenix8125/GTR/resolve/main/depth/gtrdepth_s.pth

# 3. Export raw metric depth (no --postproc; depth uses no size input)
python tensorrt_plugin/export_onnx.py \
  -c configs/depth/pretrain/gtrdepth_s.yml \
  --resume gtrdepth_s.pth \
  -o gtrdepth_s.onnx \
  --gla primitive
```

Configs/weights: `configs/depth/pretrain/gtrdepth_{s,m,l,x}.yml` and
`https://huggingface.co/Phoenix8125/GTR/resolve/main/depth/gtrdepth_{s,m,l,x}.pth`.

## ONNX I/O Contract

| Role    | Name        | Dtype  | Shape            | Description                              |
|---------|-------------|--------|------------------|------------------------------------------|
| Input   | `images`    | float  | `[1, 3, 640, 640]` | NCHW preprocessed image                |
| Output  | `pred_depth`| float  | `[1, 640, 640]`  | Metric depth in meters, full input size  |

Preprocessing: direct resize to `640x640` → BGR to RGB → scale to `[0,1]` →
ImageNet normalization (`mean=[0.485, 0.456, 0.406]`,
`std=[0.229, 0.224, 0.225]`). The depth head predicts metric depth directly in
meters (`log_depth` sigmoid/exp decode baked into `pred_depth`); no
`orig_target_sizes` input or focal-length scaling is involved.

The C++ `DepthEstimationTask` uses the same ImageNet preprocessor and resizes
`pred_depth` to the original frame, returning meters in `depth`, `min_depth`,
and `max_depth` plus the min/max-normalized `[0,1]` `normalized_depth` map.

`TaskFactory` routes any normalized string starting with `gtr` and containing
`depth` (e.g. `gtrdepth`, `gtr_depth_s`, `gtrdepth_m`) to
`DepthEstimationTask` with a 640x640 default input size.
