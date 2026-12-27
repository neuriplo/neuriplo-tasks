# GTR Instance Segmentation ONNX Export

Export a GTR instance-segmentation checkpoint to ONNX for use with C++ inference.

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

# 2. Download a segmentation checkpoint (S/M/L/X)
curl -L -o gtrseg_s_coco.pth \
  https://huggingface.co/Phoenix8125/GTR/resolve/main/seg/gtrseg_s_coco.pth

# 3. Export with the postprocessor and primitive GLA ops
python tensorrt_plugin/export_onnx.py \
  -c configs/seg/coco_seg_finetune/gtrseg_s.yml \
  --resume gtrseg_s_coco.pth \
  -o gtrseg_s.onnx \
  --gla primitive --postproc
```

Configs/weights: `configs/seg/coco_seg_finetune/gtrseg_{s,m,l,x}.yml` and
`https://huggingface.co/Phoenix8125/GTR/resolve/main/seg/gtrseg_{s,m,l,x}_coco.pth`.

## ONNX I/O Contract

| Role    | Name               | Dtype  | Shape            | Description                          |
|---------|--------------------|--------|------------------|--------------------------------------|
| Input   | `images`           | float  | `[1, 3, H, W]`   | NCHW preprocessed image (640x640)    |
| Input   | `orig_target_sizes`| int64  | `[1, 2]`         | Original image `[width, height]`     |
| Output  | `labels`           | int64  | `[1, 300]`       | Class IDs (0-indexed COCO)           |
| Output  | `boxes`            | float  | `[1, 300, 4]`    | `[x1, y1, x2, y2]` in orig pixels    |
| Output  | `scores`           | float  | `[1, 300]`       | Confidence scores                    |
| Output  | `masks`            | float  | `[1, 300, MH, MW]`| Per-instance mask logits            |

Preprocessing: direct resize to `[H, W]` (no letterbox) → BGR to RGB → scale
to `[0,1]` → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`,
`std=[0.229, 0.224, 0.225]`).

For a 640x640 input the segmentation head emits `160x160` mask logits. The C++
postprocessor resizes them to the original frame, thresholds with
`TaskConfig::mask_threshold`, and clips the mask to the box. GTR's reference
renderer applies `sigmoid(logits) > 0.5`, i.e. `logits > 0.0`; pass
`TaskConfig::mask_threshold = 0.0f` for exact upstream behavior (the library
default is `0.5f`, applied to the logits).

`TaskFactory` routes any normalized string starting with `gtr` and containing
`seg` (excluding `semseg`/`semantic`), e.g. `gtrseg`, `gtr_seg_s`,
`gtrseg_s_coco`, to `InstanceSegmentationTask`, sharing the EdgeCrafter
four-output segmentation contract.
