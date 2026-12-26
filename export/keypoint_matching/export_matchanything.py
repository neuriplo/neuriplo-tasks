"""Export zju-community/matchanything_eloftr to ONNX for KeypointMatchingTask.

The verified export is a fixed 832x832 graph with three named outputs:
`matches [1,2,N]` int64, `matching_scores [1,2,N]` float32, and
`keypoints [1,2,N,2]` float32 (N = 10816 at this size). It uses the
torch.export-based dynamo exporter.

Usage:
    python export_matchanything.py --output matchanything_eloftr.onnx

Requires: torch, transformers, onnxscript (and onnx/onnxruntime for probing).
"""

import argparse

import torch
from transformers import AutoModelForKeypointMatching


class _MatchAnythingWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        output = self.model(pixel_values=pixel_values)
        return output.matches, output.matching_scores, output.keypoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="zju-community/matchanything_eloftr")
    parser.add_argument("--output", default="matchanything_eloftr.onnx")
    parser.add_argument("--input-size", type=int, default=832)
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    model = AutoModelForKeypointMatching.from_pretrained(args.model).eval()
    wrapper = _MatchAnythingWrapper(model).eval()
    dummy = torch.zeros(1, 2, 3, args.input_size, args.input_size, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy,),
        args.output,
        input_names=["pixel_values"],
        output_names=["matches", "matching_scores", "keypoints"],
        opset_version=args.opset,
        dynamo=True,
        external_data=False,
    )
    print(f"Wrote {args.output} ({args.input_size}x{args.input_size}, opset {args.opset})")


if __name__ == "__main__":
    main()
