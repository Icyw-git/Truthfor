from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .model import LightweightRetouchNet, ModelConfig


def export_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path | None = None,
    image_size: int | None = None,
    opset: int = 18,
    verify: bool = True,
) -> Path:
    # Only load checkpoints produced by a trusted local training run.
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = state["config"]
    size = int(image_size or config["image_size"])
    model = LightweightRetouchNet(
        ModelConfig(image_size=size, dropout=float(config["dropout"]), pretrained=False)
    )
    model.load_state_dict(state["model"])
    model.eval()
    destination = Path(output_path) if output_path else Path(checkpoint_path).with_suffix(".onnx")
    destination.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 3, size, size)
    with torch.inference_mode():
        reference = model(example)
        torch.onnx.export(
            model,
            (example,),
            destination,
            input_names=["image"],
            output_names=["grades", "presence"],
            dynamic_axes={
                "image": {0: "batch", 2: "height", 3: "width"},
                "grades": {0: "batch"},
                "presence": {0: "batch"},
            },
            opset_version=opset,
            dynamo=False,
        )
    if verify:
        session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
        for tensor in (example, torch.randn(2, 3, size + 32, size)):
            if tensor is example:
                expected = reference
            else:
                with torch.inference_mode():
                    expected = model(tensor)
            actual = session.run(["grades", "presence"], {"image": tensor.numpy()})
            for name, wanted, got in zip(("grades", "presence"), expected.values(), actual, strict=True):
                np.testing.assert_allclose(wanted.numpy(), got, rtol=1e-4, atol=1e-4, err_msg=name)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trusted checkpoint to dynamic-size ONNX")
    parser.add_argument("checkpoint")
    parser.add_argument("--output")
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    print(export_onnx(args.checkpoint, args.output, args.image_size, args.opset, not args.no_verify))


if __name__ == "__main__":
    main()
