"""Command-line entry point for reproducible benchmark runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from hpo_lab.config import ExperimentConfig
from hpo_lab.llm_pareto import (
    LLM_METHODS,
    LLMParetoConfig,
    run_llm_pareto_benchmark,
)
from hpo_lab.plots import (
    plot_convergence,
    plot_llm_hypervolume_ci,
    plot_llm_pareto_frontier,
    plot_quality_vs_time,
    plot_seed_stability,
)
from hpo_lab.search import available_methods, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hpo-lab",
        description="Run a fair, reproducible HPO benchmark.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="benchmark",
        choices=("benchmark", "llm-pareto"),
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "quick", "full"),
        default="quick",
    )
    parser.add_argument(
        "--dataset",
        choices=("diabetes", "breast_cancer"),
        default="diabetes",
        help="Dataset for the tabular benchmark command.",
    )
    parser.add_argument(
        "--method",
        action="append",
        dest="methods",
        help=(
            "Optimizer to include; repeat this flag to select multiple. "
            f"Tabular: {', '.join(available_methods())}. "
            f"LLM Pareto: {', '.join(LLM_METHODS)}."
        ),
    )
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for saved CSV/JSON/PNG artifacts "
            "(default: artifacts/latest for benchmark, "
            "artifacts/llm-pareto for llm-pareto)."
        ),
    )
    return parser


def _validate_methods(
    parser: argparse.ArgumentParser,
    methods: list[str] | None,
    allowed: tuple[str, ...],
    command: str,
) -> None:
    if not methods:
        return
    invalid = [method for method in methods if method not in allowed]
    if invalid:
        allowed_list = ", ".join(allowed)
        invalid_list = ", ".join(invalid)
        parser.error(
            f"invalid --method for {command!r}: {invalid_list} "
            f"(choose from {allowed_list})"
        )


def _run_tabular_command(args: argparse.Namespace) -> int:
    output_target = (
        Path("artifacts/latest")
        if args.output_dir is None
        else args.output_dir
    )
    config = ExperimentConfig.for_mode(args.mode, n_jobs=args.n_jobs)
    result = run_benchmark(
        config,
        dataset_name=args.dataset,
        methods=args.methods,
    )
    output_dir = result.save(output_target)
    for name, plotter in (
        ("convergence.png", plot_convergence),
        ("quality-vs-time.png", plot_quality_vs_time),
        ("seed-stability.png", plot_seed_stability),
    ):
        figure, _ = plotter(result)
        figure.savefig(output_dir / name, dpi=160, bbox_inches="tight")
        plt.close(figure)

    printable = result.summary.copy()
    numeric = printable.select_dtypes("number").columns
    printable[numeric] = printable[numeric].round(4)
    print(printable.to_string(index=False))
    print(f"\nArtifacts: {output_dir.resolve()}")
    return 0


def _run_llm_pareto_command(args: argparse.Namespace) -> int:
    output_target = (
        Path("artifacts/llm-pareto")
        if args.output_dir is None
        else args.output_dir
    )
    config = LLMParetoConfig.for_mode(args.mode)
    result = run_llm_pareto_benchmark(config, methods=args.methods)
    output_dir = result.save(output_target)

    frontier_method = (
        "MOTPE"
        if "MOTPE" in result.config.methods
        else result.config.methods[0]
    )
    frontier_fig, _ = plot_llm_pareto_frontier(result, method=frontier_method)
    frontier_fig.savefig(
        output_dir / "llm-pareto-frontier.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(frontier_fig)

    hv_fig, _ = plot_llm_hypervolume_ci(result)
    hv_fig.savefig(
        output_dir / "llm-hypervolume-ci.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(hv_fig)

    printable = result.summary.copy()
    numeric = printable.select_dtypes("number").columns
    printable[numeric] = printable[numeric].round(4)
    print(printable.to_string(index=False))
    print(f"\nArtifacts: {output_dir.resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "llm-pareto":
        _validate_methods(parser, args.methods, LLM_METHODS, "llm-pareto")
        return _run_llm_pareto_command(args)
    _validate_methods(parser, args.methods, available_methods(), "benchmark")
    return _run_tabular_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
