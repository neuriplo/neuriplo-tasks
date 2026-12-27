# GTR 2D Human Pose Estimation ONNX Export

Export a GTR COCO keypoint checkpoint to ONNX for use with C++ inference.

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

# 2. Download a pose checkpoint (S/M/L/X)
curl -L -o gtrpose_s_coco.pth \
  https://huggingface.co/Phoenix8125/GTR/resolve/main/pose/gtrpose_s_coco.pth

# 3. Export with the postprocessor and primitive GLA ops
python tensorrt_plugin/export_onnx.py \
  -c configs/pose/coco_pose_finetune/gtrpose_s.yml \
  --resume gtrpose_s_coco.pth \
  -o gtrpose_s.onnx \
  --gla primitive --postproc
```

Configs/weights: `configs/pose/coco_pose_finetune/gtrpose_{s,m,l,x}.yml` and
`https://huggingface.co/Phoenix8125/GTR/resolve/main/pose/gtrpose_{s,m,l,x}_coco.pth`.

## ONNX I/O Contract

| Role    | Name               | Dtype  | Shape            | Description                          |
|---------|--------------------|--------|------------------|--------------------------------------|
| Input   | `images`           | float  | `[1, 3, H, W]`   | NCHW preprocessed image (640x640)    |
| Input   | `orig_target_sizes`| int64  | `[1, 2]`         | Original image `[width, height]`     |
| Output  | `scores`           | float  | `[1, 60]`        | Person confidence scores             |
| Output  | `labels`           | int64  | `[1, 60]`        | COCO person class id (1)             |
| Output  | `keypoints`        | float  | `[1, 60, 17, 2]` | `[x, y]` in original-image pixels    |

Preprocessing: direct resize to `[H, W]` (no letterbox) → BGR to RGB → scale
to `[0,1]` → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`,
`std=[0.229, 0.224, 0.225]`).

The postprocessor scales keypoints by `orig_target_sizes` internally. There is
no per-keypoint confidence in this export; the C++ decoder assigns confidence
1.0 to each keypoint, maps the COCO person label `1` to class id `0` (dropping
unused label `0`), and derives the `HumanPose2D` bounding box from the
keypoints. Output tensors are resolved by name (`scores`, `labels`,
`keypoints`) with that order as the GTR default when output names are omitted.

`TaskFactory` routes any normalized string starting with `gtr` and containing
`pose` (e.g. `gtrpose`, `gtr_pose_s`, `gtrpose_s_coco`) to
`HumanPoseEstimation2DTask`.
