from __future__ import annotations

import argparse
import json
from pathlib import Path

from .manifest import manifest_summary, prepare_faldetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leak-safe external FAL test manifest")
    parser.add_argument("--root", default="data/faldetector")
    parser.add_argument("--output", default="data/manifests/faldetector_test.jsonl")
    args = parser.parse_args()
    records = prepare_faldetector(args.root, args.output)
    summary = manifest_summary(records)
    Path(args.output).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

