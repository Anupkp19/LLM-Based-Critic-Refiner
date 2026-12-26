"""Command-line entry point: ``critic-refiner`` or ``python -m critic_refiner``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .config import ConfigError, Settings, load_env_file
from .llm.factory import build_router
from .orchestration.experiment import Experiment
from .orchestration.strategies import STRATEGIES
from .problem import DEFAULT_RUBRIC, PROBLEMS
from .reporting import Reporter, new_run_dir, write_run


COMMANDS = {"run", "problem", "rubric", "conditions"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="critic-refiner",
        description="Multi-agent critique-and-refine experiment on a hard system-design problem.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--env-file", type=Path, help="path to a .env file (default: ./.env)")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", parents=[common], help="run the experiment (default command)")
    run.add_argument("--mock", action="store_true", help="use the offline simulator; no API key needed")
    run.add_argument("--conditions", help=f"comma-separated, from: {', '.join(STRATEGIES)}")
    run.add_argument("--rounds", type=int, help="design versions per condition, including v1")
    run.add_argument("--judge-samples", type=int, help="independent judge calls averaged per design")
    run.add_argument("--no-debate", action="store_true", help="skip the panel's cross-review phase")
    run.add_argument("--output-dir", type=Path, help="where run folders are written")
    run.add_argument("--seed", type=int, help="seed for the mock simulator")
    run.add_argument("--quiet", action="store_true", help="only print the final summary")
    run.add_argument("--plain", action="store_true", help="plain text output even if rich is installed")

    sub.add_parser("problem", parents=[common], help="print the problem statement the agents see")
    sub.add_parser("rubric", parents=[common], help="print the scoring rubric")
    sub.add_parser("conditions", parents=[common], help="list the experimental conditions")
    return parser


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    conditions = tuple(c.strip().lower() for c in args.conditions.split(",") if c.strip()) if args.conditions else None
    return settings.with_overrides(
        provider="mock" if args.mock else None,
        conditions=conditions,
        rounds=args.rounds,
        judge_samples=args.judge_samples,
        panel_debate=False if args.no_debate else None,
        output_dir=args.output_dir,
        seed=args.seed,
    ).validate()


async def _run(args: argparse.Namespace) -> int:
    settings = _settings(args)
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")
    reporter = Reporter(quiet=args.quiet, plain=args.plain)
    problem = PROBLEMS["atlas-pay"]
    router = build_router(settings)
    reporter.info(
        f"critic-refiner {__version__} | provider={settings.provider} | models={router.models()} | "
        f"conditions={','.join(settings.conditions)} | rounds={settings.rounds}"
    )
    experiment = Experiment(settings, router, problem, DEFAULT_RUBRIC, on_post=reporter.on_post)
    result = await experiment.run()
    run_dir = write_run(result, problem, DEFAULT_RUBRIC, new_run_dir(settings.output_dir, settings.provider))
    reporter.summary(result)
    reporter.info(f"Report: {run_dir / 'report.md'}")
    return 1 if any(c.error for c in result.conditions) else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS | {"-h", "--help", "--version"}:
        argv = ["run", *argv]  # `critic-refiner --mock` means `critic-refiner run --mock`
    args = parser.parse_args(argv)
    load_env_file(args.env_file)
    command = args.command
    if command == "problem":
        print(PROBLEMS["atlas-pay"].render())
        return 0
    if command == "rubric":
        print(DEFAULT_RUBRIC.render())
        return 0
    if command == "conditions":
        for name, cls in STRATEGIES.items():
            print(f"{name:9} {cls.summary}")
        return 0
    try:
        return asyncio.run(_run(args))
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
