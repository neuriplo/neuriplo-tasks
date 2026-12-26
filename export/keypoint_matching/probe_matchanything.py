"""Probe a MatchAnything ONNX export before trusting the C++ decoder.

Prints the graph contract and, when given an image pair, the values
`MatchAnythingPostprocessor` relies on: dense output shapes, normalized
keypoint coordinates, the transposed side-0/side-1 dense slot indexing, and
how many matches survive a score threshold.

Usage:
    python probe_matchanything.py --model matchanything_eloftr.onnx
    python probe_matchanything.py --model matchanything_eloftr.onnx \
        --source a.jpg --target b.jpg

Requires: numpy, onnxruntime, Pillow (from transformers'
EfficientLoFTRImageProcessor contract: 832x832 bilinear, rescale 1/255,
grayscale replicated to 3 channels, no mean/std).
"""

import argparse

import numpy as np
import onnxruntime as ort

DEFAULT_SIZE = 832  # width, height


def preprocess(path, size):
    from PIL import Image

    width, height = size
    image = Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR)
    array = np.asarray(image).astype(np.float32) / 255.0
    gray = 0.2989 * array[..., 0] + 0.5870 * array[..., 1] + 0.1140 * array[..., 2]
    return np.stack([gray, gray, gray])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source")
    parser.add_argument("--target")
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()

    ort.set_default_logger_severity(3)
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    print("inputs:")
    for item in session.get_inputs():
        print(f"  {item.name} {item.shape} {item.type}")
    print("outputs:")
    for item in session.get_outputs():
        print(f"  {item.name} {item.shape} {item.type}")

    if not (args.source and args.target):
        return

    from PIL import Image

    width, height = Image.open(args.source).size
    target_width, target_height = Image.open(args.target).size
    input_shape = session.get_inputs()[0].shape
    if len(input_shape) == 5 and isinstance(input_shape[-1], int):
        size = (input_shape[-1], input_shape[-2])
    else:
        size = (DEFAULT_SIZE, DEFAULT_SIZE)

    inputs = np.stack([preprocess(args.source, size), preprocess(args.target, size)])[None].astype(np.float32)
    outputs = dict(
        zip(
            [o.name for o in session.get_outputs()],
            session.run(None, {session.get_inputs()[0].name: inputs}),
        )
    )

    matches = outputs["matches"][0]
    scores = outputs["matching_scores"][0]
    keypoints = outputs["keypoints"][0]
    count = matches.shape[1]
    print(f"\nN={count} coarse cells; matches {matches.shape} scores {scores.shape} keypoints {keypoints.shape}")

    valid0 = (scores[0] > args.threshold) & (matches[0] > -1)
    valid1 = (scores[1] > args.threshold) & (matches[1] > -1)
    print(f"side-0 valid slots={int(valid0.sum())}, side-1 valid slots={int(valid1.sum())}")

    set0 = {(int(matches[0][j]), int(j)) for j in np.where(valid0)[0]}
    set1 = {(int(i), int(matches[1][i])) for i in np.where(valid1)[0]}
    print(f"side-0 and side-1 encode the same mutual matches: {set0 == set1}")

    print("\nfirst matches (score, source px, target px); source/kp0 use slot j, target/kp1 use i=matches[0][j]:")
    shown = 0
    for j in np.where(valid0)[0]:
        i = int(matches[0][j])
        if i < 0 or i >= count:
            continue
        score = float(scores[0][j])
        source = keypoints[0][j] * np.array([width, height], dtype=np.float32)
        target = keypoints[1][i] * np.array([target_width, target_height], dtype=np.float32)
        print(f"  {score:.6f} ({source[0]:.2f}, {source[1]:.2f}) -> ({target[0]:.2f}, {target[1]:.2f})")
        shown += 1
        if shown == 5:
            break

    print("\nNote: keypoints[1][j] is the transposed slot, not the target for side-0 slot j.")
    print("Decode uses keypoints[1][matches[0][j]]; this matches the side-1 decode.")


if __name__ == "__main__":
    main()
