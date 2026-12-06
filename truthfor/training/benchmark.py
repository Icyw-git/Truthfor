from __future__ import annotations

import argparse
import json
import time

import torch

from .model import LightweightRetouchNet, ModelConfig, count_parameters


def benchmark(device: str = "cpu", size: int = 384, runs: int = 10, checkpoint: str | None = None) -> dict:
    model = LightweightRetouchNet(ModelConfig(image_size=size, pretrained=False))
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    model = model.to(device).eval()
    image = torch.randn(1, 3, size, size, device=device)
    with torch.inference_mode():
        for _ in range(3):
            model(image)
        timings = []
        for _ in range(runs):
            started = time.perf_counter()
            model(image)
            if device == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
    return {"device": device, "size": size, "parameters": count_parameters(model), "median_ms": sorted(timings)[len(timings) // 2] * 1000, "min_ms": min(timings) * 1000}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.device, args.size, args.runs, args.checkpoint), indent=2))

