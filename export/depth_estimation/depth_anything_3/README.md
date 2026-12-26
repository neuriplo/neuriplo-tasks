# Depth Anything 3 Export

Depth Anything 3 (DA3) monocular depth models, exported with the upstream
script in [depth-anything-3-cpp-inference](https://github.com/olibartfast/depth-anything-3-cpp-inference)
(`export_onnx.py`). neuriplo-tasks consumes relative-depth and metric-depth
variants; Nested (any-view) and camera-depth models are rejected — see below.

## Setup and export

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2" torchvision xformers
python -m pip install -e /path/to/Depth-Anything-3

python /path/to/depth-anything-3-cpp-inference/export_onnx.py \
    --model-name da3-large --output da3-large.onnx --process-res 504
```

Supported `--model-name` values for this task (relative depth):
`da3-small`, `da3-base`, `da3-large`, `da3-giant`, `da3mono-large`
(prefer the retrained `-1.1` checkpoints for large/giant where available).
Metric depth: `da3metric-large` (Apache-2.0).
`da3-nested-giant-large` and the camera-depth family (`d405`, `d435`, …) are
**not** supported by this task: Nested is an any-view branch and camera-depth
models take a 4-channel RGB+sensor-depth input `export_onnx.py` cannot produce.

Do not commit downloaded checkpoints or exported ONNX models. Small, Base,
Mono, and Metric checkpoints are Apache-2.0; Large, Giant, and Nested are
CC BY-NC 4.0 (non-commercial) — prefer Apache-2.0 variants unless the use
allows it.

## neuriplo-tasks contract

- TaskFactory model types: `depth-anything-3`, `depth_anything_3`,
  `da3-small`, `da3mono-large`, or any type containing `depthanything3` or
  starting with `da3`; metric names such as `da3metric-large` /
  `depth-anything-3-metric` choose the metric path
- Input: RGB float32 NCHW `[B,3,H,W]` (default 504x504), `[0,1]` + ImageNet
  mean/std, BGR→RGB. Export dims must be multiples of 14 (RoPE constraint);
  the export is shape-locked to the trace resolution, so run the size it was
  traced with (`--process-res`, or `--fixed-size` and that exact size)
- Output tensor 0: float depth map `[B,H,W]` (relative or canonical metric
  `net_output`); an optional second `conf` map is currently ignored
- Result: one `DepthEstimation` per batch item with the map in `depth`,
  display-normalized values in `normalized_depth`, and observed `min_depth` /
  `max_depth`. Metric variants multiply by `focal_length_px / 300` and return
  `depth`, `min_depth`, and `max_depth` in meters; `normalized_depth` remains
  min/max `[0,1]`.
- Metric config: set `TaskConfig::focal_length_px` to a positive finite focal
  length in pixels **at the model input resolution** (average of `fx` and `fy`
  after resizing camera intrinsics to the exported input size). Construction
  throws `std::invalid_argument` when it is missing or non-positive. For a
  camera intrinsic matrix `(fx, fy)` in original-frame pixels and model input
  `(input_w, input_h)` over frame `(frame_w, frame_h)`, use
  `focal_length_px = 0.5 * (fx * input_w / frame_w + fy * input_h / frame_h)`.

## Verified metric export (2026-12-26)

`depth-anything/DA3METRIC-LARGE` (Apache-2.0, `config.json` + 1.3 GB
`model.safetensors`) exported with:

```bash
python /path/to/depth-anything-3-cpp-inference/export_onnx.py \
    --model-name da3metric-large \
    --output da3metric-large-504.onnx \
    --process-res 504 --fixed-size --opset 17
```

Graph: input `image [1,3,504,504]` float32; output `depth` is declared with a
symbolic second dimension and resolves to `[1,504,504]` float32 in ONNX
Runtime 1.32.0; 1457 nodes; exported file SHA256
`13e5727d8cd7f1078e591d993f93b80050c6f512a8c0c3f9d1cdb9d39e8e1573`.
On the Capitol image (`1016x762`), C++ preprocessing → ORT → C++ metric
postprocess (`focal_length_px = 500`) gave raw canonical range
`5.0523..54.6643`, metric `8.4205..91.1072 m`, and matched the Python
`net_output * focal_length_px / 300` map with max abs diff `0.0`; the resized
`1016x762` result had min/max `7.2283..91.1697 m`. ONNX matched the PyTorch
`DepthAnything3Net` raw depth head to max abs diff `4.6e-4`. Note: the
upstream legacy-tracer exporter traces with a zero dummy input, which freezes
the `_process_mono_sky_estimation` conditional; the ONNX graph therefore
returns the raw head depth (including raw sky depth) rather than applying
PyTorch's sky-clip replacement. The metric formula is applied to the ONNX
output as-is.

See the [Depth Anything 3 project page](https://depth-anything-3.github.io/) for
model variants and accuracy metrics.
