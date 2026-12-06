from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyze import analyze_image
from .imageio import read_image
from .report import save_analysis, save_restore
from .restore.pipeline import restore_image
from .samples import save_demo_samples
from .types import RestoreOptions


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "analyze":
        return _run_analyze(args)
    if args.command == "restore":
        return _run_restore(args)
    if args.command == "demo":
        return _run_demo(args)
    parser.print_help()
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="truthfor", description="照片修图检测与近似还原"
    )
    subparsers = parser.add_subparsers(dest="command")

    analyze = subparsers.add_parser("analyze", help="检测一张图片")
    analyze.add_argument("image", type=Path)
    analyze.add_argument("--out", type=Path, default=Path("outputs"))
    analyze.add_argument("--json", action="store_true", help="只输出 JSON")

    restore = subparsers.add_parser("restore", help="近似还原一张图片")
    restore.add_argument("image", type=Path)
    restore.add_argument("--out", type=Path, default=Path("outputs"))
    restore.add_argument("--strength", type=float, default=0.8)
    restore.add_argument("--tone", type=float, default=0.8)
    restore.add_argument("--texture", type=float, default=0.8)
    restore.add_argument("--seed", type=int, default=7)

    demo = subparsers.add_parser("demo", help="生成合成样本并跑通检测/还原")
    demo.add_argument("--out", type=Path, default=Path("outputs"))
    return parser


def _run_analyze(args: argparse.Namespace) -> int:
    bundle = read_image(args.image)
    report = analyze_image(args.image)
    paths = save_analysis(report, args.out, bundle.rgb)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_report(report)
        print(f"\n报告：{paths['report']}")
        if "overlay" in paths:
            print(f"热力图：{paths['overlay']}")
    return 0


def _run_restore(args: argparse.Namespace) -> int:
    bundle = read_image(args.image)
    options = RestoreOptions(
        strength=args.strength, tone_strength=args.tone, texture_strength=args.texture, seed=args.seed
    )
    result = restore_image(bundle.rgb, options)
    paths = save_restore(result, args.out, stem=f"{args.image.stem}_restored")
    print(result.report["disclaimer"])
    print(f"还原图：{paths['image']}")
    print(f"区域掩码：{paths['mask']}")
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    samples = save_demo_samples(args.out / "samples")
    print("已生成合成样本：")
    for name, path in samples.items():
        print(f"  {name}: {path}")

    print("\n检测结果：")
    for name in ("clean_png", "clean_jpeg", "retouched", "tagged"):
        bundle = read_image(samples[name])
        report = analyze_image(samples[name])
        save_analysis(report, args.out / "analysis" / name, bundle.rgb)
        print(
            f"  {name:<12} 概率={report.probability:.1%}  "
            f"结论={report.verdict}  置信={report.confidence}"
        )

    bundle = read_image(samples["retouched"])
    result = restore_image(bundle.rgb, RestoreOptions())
    paths = save_restore(result, args.out, stem="retouched_restored")
    print(f"\n还原输出：{paths['image']}")
    print(f"还原报告：{paths['report']}")
    return 0


def _print_report(report) -> None:
    print(f"文件：{report.path}")
    print(f"尺寸：{report.width}×{report.height}  格式：{report.format}")
    print(f"结论：{report.verdict}  概率：{report.probability:.1%}  置信度：{report.confidence}")
    print(f"可能类型：{'、'.join(report.tags)}")
    print()
    print(f"{'检查项':<16}{'分数':>7}{'权重':>7}  说明")
    for check in sorted(report.checks, key=lambda item: item.weight, reverse=True):
        print(f"{check.name:<16}{check.score:>7.0%}{check.weight:>7.0%}  {check.summary}")
    print()
    for note in report.notes:
        print(f"- {note}")


if __name__ == "__main__":
    raise SystemExit(main())
