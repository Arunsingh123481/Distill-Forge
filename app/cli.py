"""
cli.py — Command-line interface for Distill Forge.

Provides commands for all major operations:
  distill-forge preflight      — check environment readiness
  distill-forge validate       — validate a JSON/JSONL dataset
  distill-forge quality        — run 10-dimension quality report
  distill-forge clean          — run cleaning pipeline
  distill-forge recipe         — create a training recipe
  distill-forge hardware       — detect hardware and estimate resources
  distill-forge serve          — start the API server

Usage:
    python -m app.cli <command> [options]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass


def cmd_preflight(args: argparse.Namespace) -> int:
    """Check environment readiness."""
    from .preflight import collect
    report = collect()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("+==========================================+")
        print("|       Distill Forge - Preflight Check    |")
        print("+==========================================+")
        print(f"  Python:    {report['python']}")
        print(f"  Platform:  {report['platform']}")
        print()
        print("  Packages:")
        for pkg, installed in report["packages"].items():
            status = "[OK]" if installed else "[  ]"
            print(f"    {status} {pkg}")
        print()
        print(f"  CUDA:      {'[OK] ' + (report['cuda']['device'] or '') if report['cuda']['available'] else '[  ] Not available'}")
        print(f"  GGUF:      {'[OK]' if report['ready']['gguf'] else '[  ] llama.cpp not configured'}")
        print()
        print("  Readiness:")
        for cap, ready in report["ready"].items():
            status = "[OK]" if ready else "[  ]"
            print(f"    {status} {cap}")
        print()
    return 0 if report["ready"]["api"] else 1


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate a dataset file."""
    from .schema_detect import detect
    path = Path(args.file)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON: {e}", file=sys.stderr)
        return 1

    report = detect(payload)

    if args.json:
        print(json.dumps({
            "shape": report.dataset_shape.value,
            "total": report.total,
            "valid": report.valid,
            "needs_teacher": report.needs_teacher_generation,
            "errors": [{"index": e.index, "reason": e.reason} for e in report.errors[:20]],
            "inconsistent_count": len(report.inconsistent),
        }, indent=2))
    else:
        print(f"Dataset: {path.name}")
        print(f"  Shape:    {report.dataset_shape.value}")
        print(f"  Total:    {report.total}")
        print(f"  Valid:    {report.valid}")
        print(f"  Errors:   {len(report.errors)}")
        if report.needs_teacher_generation:
            print("  [!] Needs teacher generation (prompt-only records)")
        if report.errors:
            print()
            print("  First errors:")
            for err in report.errors[:5]:
                print(f"    Record {err.index}: {err.reason}")
    return 0 if report.valid > 0 else 1


def cmd_quality(args: argparse.Namespace) -> int:
    """Run quality report on a dataset."""
    from .schema_detect import detect
    from .datasets.quality_score import generate_quality_report

    path = Path(args.file)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    payload = json.loads(path.read_text(encoding="utf-8"))
    detection = detect(payload)
    if detection.valid == 0:
        print("Error: no valid records found", file=sys.stderr)
        return 1

    report = generate_quality_report(detection.records)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"Dataset Quality Report: {path.name}")
        print(f"  Records: {report.record_count}")
        print(f"  Overall: {report.overall_score:.1f}/100")
        print()
        for dim in report.dimensions:
            bar = "█" * int(dim.score / 5) + "░" * (20 - int(dim.score / 5))
            print(f"  {dim.name:<25} {bar} {dim.score:.0f}")
            if dim.details:
                print(f"  {'':25} {dim.details}")
        if report.recommendations:
            print()
            print("  Recommendations:")
            for rec in report.recommendations:
                print(f"    • {rec}")
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    """Run cleaning pipeline."""
    from .schema_detect import detect
    from .datasets.cleaner import run_cleaning_pipeline, CleaningConfig

    path = Path(args.file)
    payload = json.loads(path.read_text(encoding="utf-8"))
    detection = detect(payload)
    if detection.valid == 0:
        print("Error: no valid records found", file=sys.stderr)
        return 1

    config = CleaningConfig()
    if args.config:
        config = CleaningConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))

    report = run_cleaning_pipeline(detection.records, config)

    if args.json:
        print(json.dumps({
            "total_before": report.total_before,
            "total_after": report.total_after,
            "total_removed": report.total_removed,
            "operations": [
                {
                    "name": op.operation,
                    "removed": op.removed_count,
                    "reason": op.reason,
                }
                for op in report.operations
            ],
        }, indent=2))
    else:
        print(f"Cleaning Report: {path.name}")
        print(f"  Before: {report.total_before}")
        print(f"  After:  {report.total_after}")
        print(f"  Removed: {report.total_removed}")
        print()
        for op in report.operations:
            if op.removed_count > 0:
                print(f"  {op.operation:<35} −{op.removed_count:>5}  {op.reason}")

    # Write cleaned output if requested
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n  Cleaned output written to: {out_path}")

    return 0


def cmd_recipe(args: argparse.Namespace) -> int:
    """Create a training recipe."""
    from .recipes.schema import build_beginner_recipe

    recipe = build_beginner_recipe(
        task=args.task,
        teacher_model=args.teacher,
        student_model=args.student,
        target_runtime=args.runtime,
        quality_priority=args.quality,
        teacher_provider=args.teacher_provider,
    )

    if args.format == "yaml":
        output = recipe.to_yaml()
    else:
        output = recipe.to_json()

    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"Recipe written to: {args.output}")
    else:
        print(output)
    return 0


def cmd_hardware(args: argparse.Namespace) -> int:
    """Detect hardware and estimate resources."""
    from .planner.hardware import detect_hardware, estimate_training_resources

    profile = detect_hardware()

    if args.json:
        result = {"hardware": profile.to_dict()}
        if args.model_params:
            estimate = estimate_training_resources(
                model_params_b=args.model_params,
                peft_mode=args.peft_mode,
                lora_r=args.lora_r,
                hardware=profile,
            )
            result["estimate"] = estimate.to_dict()
        print(json.dumps(result, indent=2))
    else:
        print("+==========================================+")
        print("|       Hardware Profile                   |")
        print("+==========================================+")
        print(f"  OS:        {profile.os_name} {profile.os_version}")
        print(f"  CPU:       {profile.cpu_model} ({profile.cpu_cores} cores)")
        print(f"  RAM:       {profile.system_ram_gb:.1f} GB")
        print(f"  GPU:       {profile.gpu_model or 'None detected'}")
        if profile.cuda_available:
            print(f"  VRAM:      {profile.vram_gb:.1f} GB")
            print(f"  CUDA:      {profile.cuda_version}")
        print(f"  Disk Free: {profile.disk_free_gb:.1f} GB")
        print(f"  Precision: {', '.join(profile.supported_precisions)}")

        if args.model_params:
            print()
            estimate = estimate_training_resources(
                model_params_b=args.model_params,
                peft_mode=args.peft_mode,
                lora_r=args.lora_r,
                hardware=profile,
            )
            print("  Resource Estimate:")
            print(f"    Peak VRAM:    {estimate.peak_vram_gb:.1f} GB")
            print(f"    System RAM:   {estimate.system_ram_gb:.1f} GB")
            print(f"    Disk Usage:   {estimate.disk_usage_gb:.1f} GB")
            print(f"    Fits:         {'[OK] Yes' if estimate.fits_in_memory else '[!!] No'}")
            print(f"    Complexity:   {estimate.relative_complexity}")
            if estimate.warnings:
                print()
                for w in estimate.warnings:
                    print(f"    [!] {w}")
            if estimate.alternatives:
                print()
                print("    Alternatives:")
                for a in estimate.alternatives:
                    print(f"      -> {a}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the API server."""
    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn not installed. Run: pip install uvicorn", file=sys.stderr)
        return 1

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="distill-forge",
        description="Distill Forge — AI model-engineering platform",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 1.0.0")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # preflight
    p = subparsers.add_parser("preflight", help="Check environment readiness")
    p.add_argument("--json", action="store_true")

    # validate
    p = subparsers.add_parser("validate", help="Validate a dataset file")
    p.add_argument("file", help="JSON dataset file path")
    p.add_argument("--json", action="store_true")

    # quality
    p = subparsers.add_parser("quality", help="Run quality report")
    p.add_argument("file", help="JSON dataset file path")
    p.add_argument("--json", action="store_true")

    # clean
    p = subparsers.add_parser("clean", help="Run cleaning pipeline")
    p.add_argument("file", help="JSON dataset file path")
    p.add_argument("--output", "-o", help="Output file for cleaned data")
    p.add_argument("--config", help="Cleaning config JSON file")
    p.add_argument("--json", action="store_true")

    # recipe
    p = subparsers.add_parser("recipe", help="Create a training recipe")
    p.add_argument("--task", required=True, help="Task description")
    p.add_argument("--teacher", required=True, help="Teacher model ID")
    p.add_argument("--student", required=True, help="Student model ID")
    p.add_argument("--runtime", default="laptop", choices=["edge", "laptop", "server", "cloud"])
    p.add_argument("--quality", default="balanced", choices=["speed", "balanced", "quality"])
    p.add_argument("--teacher-provider", default="openai_api")
    p.add_argument("--format", default="yaml", choices=["yaml", "json"])
    p.add_argument("--output", "-o", help="Output file")

    # hardware
    p = subparsers.add_parser("hardware", help="Detect hardware")
    p.add_argument("--model-params", type=float, help="Model size in billions for estimation")
    p.add_argument("--peft-mode", default="qlora", choices=["lora", "qlora", "full"])
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--json", action="store_true")

    # serve
    p = subparsers.add_parser("serve", help="Start API server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return 0

    commands = {
        "preflight": cmd_preflight,
        "validate": cmd_validate,
        "quality": cmd_quality,
        "clean": cmd_clean,
        "recipe": cmd_recipe,
        "hardware": cmd_hardware,
        "serve": cmd_serve,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
