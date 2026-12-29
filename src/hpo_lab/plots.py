"""Matplotlib visualizations designed for honest HPO comparison."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

from hpo_lab.advanced import MultifidelityResult, MultiObjectiveResult
from hpo_lab.llm_pareto import (
    QUANTIZATIONS,
    REASONING_EFFORTS,
    LLMParetoBenchmarkResult,
)
from hpo_lab.search import BenchmarkResult

_METHOD_COLORS = {
    "Baseline": "#475569",
    "Grid": "#D97706",
    "Random": "#0284C7",
    "NSGA-II": "#7C3AED",
    "MOTPE": "#059669",
    "TPE": "#059669",
    "GP": "#7C3AED",
    "CMA-ES": "#E11D48",
}

_WORKLOAD_LABELS = {
    "short_factual": "Short factual",
    "multi_step_reasoning": "Multi-step reasoning",
    "domain_adaptation_mcqa": "Domain MCQA",
}

_WORKLOAD_STYLES = {
    "short_factual": {"color": "#DC2626", "marker": "o"},
    "multi_step_reasoning": {"color": "#059669", "marker": "s"},
    "domain_adaptation_mcqa": {"color": "#2563EB", "marker": "^"},
}

_MODELED_COST = "Modeled cost (USD per 1k requests, not billed)"


def _seed_offsets(count: int) -> np.ndarray:
    return np.linspace(-0.14, 0.14, count) if count > 1 else np.zeros(count)


def plot_convergence(result: BenchmarkResult):
    """Plot best-so-far loss with the observed seed range at each trial."""

    history = result.history
    seeds = result.config.seeds
    figure, axis = plt.subplots(figsize=(10, 5.5))
    for method in result.config.methods:
        method_frame = history[history["method"] == method]
        if method_frame.empty:
            continue
        pivot = method_frame.pivot(
            index="trial",
            columns="seed",
            values="best_cv_loss",
        )
        (line,) = axis.plot(
            pivot.index,
            pivot.mean(axis=1),
            label=method,
            color=_METHOD_COLORS.get(method),
            linewidth=2,
            marker="o" if len(pivot) <= 12 else None,
            markersize=4,
        )
        if pivot.shape[1] > 1:
            axis.fill_between(
                pivot.index,
                pivot.min(axis=1),
                pivot.max(axis=1),
                color=line.get_color(),
                alpha=0.12,
            )

    baseline = result.runs_frame.query("method == 'Baseline'")["best_cv_loss"].mean()
    axis.axhline(
        baseline,
        color=_METHOD_COLORS["Baseline"],
        linestyle="--",
        label="Baseline mean" if len(seeds) > 1 else "Baseline",
    )
    variation = (
        f"mean and observed range (min–max) across {len(seeds)} seeds"
        if len(seeds) > 1
        else f"seed {seeds[0]}"
    )
    axis.set(
        xlabel="Completed trials per optimizer",
        ylabel=f"Best CV {result.dataset.loss_name} (lower is better)",
        title=f"Convergence: {variation}",
    )
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    _style_clean_axis(axis)
    axis.legend(ncol=2)
    figure.tight_layout()
    return figure, axis


def plot_quality_vs_time(result: BenchmarkResult):
    """Show the quality/cost trade-off instead of reporting a winner alone."""

    summary = result.summary
    figure, axis = plt.subplots(figsize=(8, 5.5))
    for row in summary.itertuples():
        axis.scatter(
            row.search_seconds_mean,
            row.holdout_loss_mean,
            color=_METHOD_COLORS.get(row.method),
            label=row.method,
            s=90,
        )
    axis.set(
        xlabel="Mean search time (seconds, excluding the final fit)",
        ylabel=f"Mean holdout {result.dataset.loss_name} (lower is better)",
        title="Holdout loss versus search time",
    )
    _style_clean_axis(axis)
    axis.legend(ncol=2)
    figure.tight_layout()
    return figure, axis


def plot_seed_stability(result: BenchmarkResult):
    """Show each holdout result, separating tied seeds horizontally."""

    frame = result.runs_frame
    methods = frame["method"].drop_duplicates().tolist()
    losses = frame.pivot(index="method", columns="seed", values="holdout_loss")
    n_seeds = len(losses.columns)
    offsets = _seed_offsets(n_seeds)
    positions = np.arange(len(methods))
    figure, axis = plt.subplots(figsize=(10, 5.5))
    markers = ("o", "s", "^", "D", "v")
    for i, (seed, values) in enumerate(losses.reindex(methods).items()):
        axis.scatter(
            positions + offsets[i],
            values,
            label=f"Seed {seed}",
            marker=markers[i % len(markers)],
            s=75,
            zorder=3,
        )
    axis.set_xticks(positions, methods)
    axis.set_xlim(-0.5, len(methods) - 0.5)
    axis.set(
        ylabel=f"Holdout {result.dataset.loss_name} (lower is better)",
        title="Holdout loss by seed" if n_seeds > 1 else "Holdout loss on one split",
    )
    _style_clean_axis(axis, grid_axis="y")
    axis.legend(ncol=min(n_seeds, 5))
    figure.tight_layout()
    return figure, axis


def plot_pruning_budget(result: MultifidelityResult):
    """Compare requested trees across folds and completed/pruned trials."""

    summary = result.summary
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].bar(summary["strategy"], summary["resource_units"])
    axes[0].set(
        ylabel="Trees requested across CV folds",
        title="Tree budget (compute proxy)",
    )
    completed = summary["completed_trials"].to_numpy()
    pruned = summary["pruned_trials"].to_numpy()
    axes[1].bar(summary["strategy"], completed, label="Completed")
    axes[1].bar(
        summary["strategy"],
        pruned,
        bottom=completed,
        label="Pruned",
    )
    axes[1].set(ylabel="Trials", title="Trial outcomes")
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].set_ylim(0, 1.18 * (completed + pruned).max())
    axes[1].legend(ncol=2, loc="upper center", frameon=False)
    for axis in axes:
        _style_clean_axis(axis, grid_axis="y")
    figure.tight_layout()
    return figure, axes


def plot_pareto_front(result: MultiObjectiveResult):
    """Plot all trials and highlight the non-dominated frontier."""

    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.scatter(
        result.trials["complexity"],
        result.trials["cv_loss"],
        alpha=0.45,
        label="All trials",
    )
    axis.scatter(
        result.pareto["complexity"],
        result.pareto["cv_loss"],
        s=90,
        label="Pareto frontier",
    )
    selected = result.trials[result.trials["trial"] == result.selected_trial].iloc[0]
    axis.scatter(
        [selected["complexity"]],
        [selected["cv_loss"]],
        marker="*",
        s=220,
        label="Selected knee",
    )
    axis.set_xscale("log")
    axis.set(
        xlabel="Complexity proxy: requested trees × leaf limit (log scale)",
        ylabel="CV loss (lower is better)",
        title="CV loss and model complexity on the Pareto frontier",
    )
    _style_clean_axis(axis)
    axis.legend()
    figure.tight_layout()
    return figure, axis


def _ci95_half_width(values: pd.Series) -> float:
    if len(values) < 2:
        return float("nan")
    critical_value = t.ppf(0.975, df=len(values) - 1)
    return float(critical_value * values.sem())


def _style_clean_axis(axis, *, grid_axis: str = "both") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis=grid_axis, alpha=0.22)


def _panel_title(axis, title: str, detail: str) -> None:
    axis.set_title(title, fontsize=13, fontweight="bold", color="#0F172A", pad=23)
    axis.annotate(
        detail,
        xy=(0.5, 1),
        xycoords="axes fraction",
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color="#475569",
        fontsize=10,
    )


def plot_llm_pareto_frontier(
    result: LLMParetoBenchmarkResult,
    *,
    method: str = "MOTPE",
    seed: int | None = None,
):
    """Show simulated CV trials and holdout results for one optimizer and seed."""

    selected_seed = result.config.seeds[0] if seed is None else seed
    matching = [
        run
        for run in result.runs
        if run.method == method and run.seed == selected_seed
    ]
    if not matching:
        raise ValueError(
            f"No run found for method={method!r} and seed={selected_seed}."
        )
    run = matching[0]
    baseline_matches = [
        item
        for item in result.runs
        if item.method == "Baseline" and item.seed == selected_seed
    ]
    baseline = baseline_matches[0] if baseline_matches else None

    figure, axis = plt.subplots(figsize=(8.6, 5.2))
    color = _METHOD_COLORS.get(method, "#059669")

    if not run.trials.empty:
        dominated = run.trials.loc[~run.trials["is_cv_pareto"]]
        if not dominated.empty:
            axis.scatter(
                dominated["cv_cost_per_1k_usd"],
                dominated["cv_accuracy"] * 100.0,
                color="#94A3B8",
                alpha=0.45,
                s=36,
                zorder=2,
                label="Dominated trials (CV)",
            )

    frontier = run.holdout_pareto.sort_values("holdout_cost_per_1k_usd")
    axis.plot(
        frontier["holdout_cost_per_1k_usd"],
        frontier["holdout_accuracy"] * 100.0,
        color=color,
        linewidth=2.3,
        marker="o",
        markersize=6.5,
        zorder=4,
        label=f"Holdout frontier (n={len(frontier)})",
    )

    knee_x = run.knee_holdout_cost
    knee_y = run.knee_holdout_accuracy * 100.0
    axis.scatter(
        [knee_x],
        [knee_y],
        marker="*",
        s=250,
        color="#F59E0B",
        edgecolor="#1E293B",
        linewidth=0.9,
        zorder=6,
        label=f"CV-selected knee on holdout: {knee_y:.1f}% at ${knee_x:.2f}",
    )

    if baseline is not None:
        base_x = baseline.knee_holdout_cost
        base_y = baseline.knee_holdout_accuracy * 100.0
        axis.scatter(
            [base_x],
            [base_y],
            marker="D",
            s=85,
            color=_METHOD_COLORS["Baseline"],
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
            label=f"Baseline on holdout: {base_y:.1f}% at ${base_x:.2f}",
        )

    _panel_title(
        axis,
        f"LLM simulation: {method} Pareto frontier (seed {selected_seed})",
        f"Hypervolume: {run.cv_hypervolume:.3f} on CV, "
        f"{run.holdout_hypervolume:.3f} on holdout  /  "
        f"Modeled VRAM at the knee: {run.knee_holdout_vram_gib:.1f} GiB",
    )
    axis.set(xlabel=_MODELED_COST, ylabel="Expected accuracy (%)")
    axis.margins(x=0.07, y=0.10)
    _style_clean_axis(axis)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    figure.tight_layout()
    return figure, axis


def plot_llm_hypervolume_ci(result: LLMParetoBenchmarkResult):
    """Plot simulated holdout hypervolume per seed and, when available, 95% t CIs."""

    summary = result.summary.reset_index(drop=True)
    runs = result.runs_frame
    n_seeds = len(result.config.seeds)

    figure, axis = plt.subplots(figsize=(8.8, 4.8))
    y_positions = np.arange(len(summary))
    means = summary["holdout_hv_mean"].to_numpy(dtype=float)
    cis = summary["holdout_hv_ci95"].to_numpy(dtype=float)
    has_ci = np.isfinite(cis)
    colors = [
        _METHOD_COLORS.get(method, "#3B82F6")
        for method in summary["method"]
    ]

    axis.barh(
        y_positions,
        means,
        height=0.56,
        color=colors,
        alpha=0.82,
        edgecolor="#1E293B",
        linewidth=0.6,
        zorder=2,
    )
    if n_seeds > 1 and has_ci.any():
        axis.errorbar(
            means[has_ci],
            y_positions[has_ci],
            xerr=cis[has_ci],
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.6,
            capsize=4,
            zorder=4,
        )

    for idx, row in summary.iterrows():
        method_runs = runs.loc[
            runs["method"] == row["method"], "holdout_hypervolume"
        ].to_numpy(dtype=float)
        axis.scatter(
            method_runs,
            idx + _seed_offsets(len(method_runs)),
            edgecolor="#0F172A",
            facecolor="white",
            s=28,
            linewidth=1.1,
            zorder=5,
        )
        label = f"{means[idx]:.3f}"
        if n_seeds > 1 and has_ci[idx]:
            label += f" ± {cis[idx]:.3f}"
        axis.text(
            1.02,
            idx,
            label,
            transform=axis.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=10,
            color="#0F172A",
        )

    axis.set_yticks(y_positions, summary["method"])
    axis.invert_yaxis()
    detail = (
        f"Mean ± 95% Student-t CI across {n_seeds} split seeds, one dot per seed"
        if n_seeds > 1
        else f"One split (seed {result.config.seeds[0]})"
    )
    _panel_title(
        axis,
        "LLM simulation: holdout hypervolume (higher is better)",
        detail,
    )
    axis.set_xlabel(
        f"Hypervolume relative to error {result.config.hv_ref_error:g} "
        f"and modeled USD {result.config.hv_ref_cost:g} per 1k requests"
    )
    _style_clean_axis(axis, grid_axis="x")
    figure.tight_layout()
    return figure, axis


def plot_llm_workload_decomposition(
    workload_df: pd.DataFrame,
    lora_df: pd.DataFrame,
):
    """Show the simulator's workload and backend assumptions on selection items."""

    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    figure.suptitle(
        "LLM simulation on selection items",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
    )

    left = axes[0]
    for workload, style in _WORKLOAD_STYLES.items():
        subset = workload_df.loc[workload_df["workload"] == workload]
        if subset.empty:
            continue
        subset = subset.set_index("reasoning_effort").reindex(REASONING_EFFORTS)
        left.plot(
            subset["cost_per_1k_usd"],
            subset["accuracy"] * 100.0,
            linewidth=2.2,
            markersize=6.5,
            label=_WORKLOAD_LABELS[workload],
            **style,
        )

    _panel_title(
        left,
        "Reasoning effort by workload (Unsloth bf16)",
        "Effort from left to right: " + " → ".join(REASONING_EFFORTS),
    )
    left.set(xlabel=_MODELED_COST, ylabel="Expected accuracy (%)")
    left.margins(x=0.08, y=0.10)
    _style_clean_axis(left)
    left.legend(loc="lower right", frameon=False, fontsize=9.5)

    right = axes[1]
    quant_order = [q for q in QUANTIZATIONS if q in lora_df["quantization"].values]
    x_idx = np.arange(len(quant_order))
    width = 0.36
    for backend, label, color, shift in (
        ("hf_peft", "HF PEFT", "#64748B", -width / 2),
        ("unsloth", "Unsloth", "#047857", width / 2),
    ):
        subset = lora_df.loc[lora_df["backend"] == backend]
        if subset.empty:
            continue
        subset = subset.set_index("quantization").reindex(quant_order)
        bars = right.bar(
            x_idx + shift, subset["vram_gib"], width=width, color=color, label=label
        )
        right.bar_label(bars, fmt="%.1f", label_type="center", color="white")
        right.bar_label(
            bars,
            labels=[
                f"{row.accuracy:.1%}\n${row.cost_per_1k_usd:.2f}"
                for row in subset.itertuples()
            ],
            padding=3,
            fontsize=9,
        )

    _panel_title(
        right,
        "LoRA backend and quantization (rank 16, low effort)",
        "Above each bar: expected accuracy and modeled USD per 1k requests",
    )
    right.set_ylabel("Modeled peak training VRAM (GiB)")
    right.set_xticks(x_idx, quant_order)
    right.margins(y=0.22)
    _style_clean_axis(right, grid_axis="y")
    right.legend(loc="upper right", frameon=False, fontsize=9.5)

    figure.tight_layout(w_pad=2.4)
    return figure, axes


def plot_headline_summary(
    tabular_runs: pd.DataFrame,
    llm_runs: pd.DataFrame,
    llm_pareto: pd.DataFrame,
):
    """Compare measured LightGBM runs with a separate synthetic LLM simulation.

    The frontiers share the split nearest the focus method's median holdout
    hypervolume. The legend summarizes all splits, not just the example.
    """

    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    left, right = axes

    n_tab_seeds = int(tabular_runs["seed"].nunique()) if "seed" in tabular_runs else 1
    tab_summary = (
        tabular_runs.groupby("method", sort=False)["holdout_loss"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    tab_summary["untuned"] = tab_summary["method"] == "Baseline"
    tab_summary = tab_summary.sort_values(["untuned", "mean"], ignore_index=True)
    for idx, row in enumerate(tab_summary.itertuples()):
        color = _METHOD_COLORS.get(row.method, "#2563EB")
        label = f"{row.mean:,.0f}"
        if n_tab_seeds > 1:
            left.hlines(idx, row.min, row.max, color=color, linewidth=4, alpha=0.4)
            left.scatter([row.min, row.max], [idx, idx], color=color, s=28, zorder=3)
            label += f"\n({row.min:,.0f}–{row.max:,.0f})"
        left.scatter(
            row.mean,
            idx,
            color=color,
            edgecolor="#0F172A",
            linewidth=0.8,
            s=78,
            zorder=4,
        )
        left.text(
            1.03,
            idx,
            label,
            transform=left.get_yaxis_transform(),
            va="center",
            fontsize=9.5,
            color="#0F172A",
        )

    left.set_yticks(
        np.arange(len(tab_summary)),
        tab_summary["method"].replace("Baseline", "Baseline\n(untuned)"),
    )
    left.set_ylim(len(tab_summary) - 0.5, -0.5)
    left.margins(x=0.08)
    left.xaxis.set_major_locator(MaxNLocator(nbins=5))
    _panel_title(
        left,
        "LightGBM: measured holdout MSE",
        "Equal trial counts per optimizer, not equal compute",
    )
    left.set_xlabel(
        f"Mean and range across {n_tab_seeds} seeds (lower is better)"
        if n_tab_seeds > 1
        else "One split (lower is better)"
    )
    _style_clean_axis(left)

    hv_summary = (
        llm_runs.groupby("method", sort=False)["holdout_hypervolume"]
        .agg(mean="mean", ci95=_ci95_half_width)
        .sort_values("mean", ascending=False)
    )
    opt_methods = [m for m in hv_summary.index if m != "Baseline"]
    focus_method = (
        "MOTPE" if "MOTPE" in opt_methods else next(iter(opt_methods), "Baseline")
    )
    focus_runs = llm_runs.loc[llm_runs["method"] == focus_method]
    focus_hv = focus_runs.set_index("seed")["holdout_hypervolume"]
    rep_seed = int((focus_hv - focus_hv.median()).abs().idxmin())

    seed_pareto = llm_pareto.loc[llm_pareto["seed"] == rep_seed]
    line_styles = {
        "MOTPE": {"linestyle": "-", "linewidth": 2.3, "marker": "o", "ms": 5.8, "zorder": 4},
        "Grid": {"linestyle": "--", "linewidth": 1.7, "marker": "s", "ms": 4.8, "zorder": 3},
        "NSGA-II": {"linestyle": "-.", "linewidth": 1.5, "marker": "^", "ms": 4.8, "zorder": 3},
        "Random": {"linestyle": ":", "linewidth": 1.5, "marker": "v", "ms": 4.4, "zorder": 2},
    }

    for method in opt_methods:
        sub = seed_pareto.loc[seed_pareto["method"] == method].sort_values(
            "holdout_cost_per_1k_usd"
        )
        if sub.empty:
            continue
        right.plot(
            sub["holdout_cost_per_1k_usd"],
            sub["holdout_accuracy"] * 100.0,
            color=_METHOD_COLORS.get(method),
            label=method,
            **line_styles.get(method, {"marker": "o"}),
        )

    seed_runs = llm_runs.loc[llm_runs["seed"] == rep_seed].set_index("method")
    if "Baseline" in seed_runs.index:
        right.scatter(
            seed_runs.at["Baseline", "knee_holdout_cost"],
            seed_runs.at["Baseline", "knee_holdout_accuracy"] * 100.0,
            marker="D",
            s=82,
            color=_METHOD_COLORS["Baseline"],
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
            label="Baseline",
        )

    # A CV-selected knee need not remain non-dominated on the holdout.
    if focus_method != "Baseline":
        right.scatter(
            seed_runs.at[focus_method, "knee_holdout_cost"],
            seed_runs.at[focus_method, "knee_holdout_accuracy"] * 100.0,
            marker="*",
            s=220,
            color="#F59E0B",
            edgecolor="#0F172A",
            linewidth=0.85,
            zorder=6,
            label=f"{focus_method} CV knee (seed {rep_seed})",
        )

    n_llm_seeds = int(llm_runs["seed"].nunique())
    hv_labels = {}
    for row in hv_summary.itertuples():
        label = f"{row.Index:<8} {row.mean:.3f}"
        if np.isfinite(row.ci95):
            label += f" ± {row.ci95:.3f}"
        hv_labels[row.Index] = label
    hv_detail = (
        f"Mean ± 95% CI over {n_llm_seeds} seeds"
        if n_llm_seeds > 1
        else f"Seed {rep_seed}"
    )
    seed_label = "representative seed" if n_llm_seeds > 1 else "seed"
    _panel_title(
        right,
        "LLM simulation on synthetic items",
        f"Holdout Pareto frontiers ({seed_label} {rep_seed})",
    )
    right.set(xlabel=_MODELED_COST, ylabel="Expected accuracy (%)")
    right.margins(x=0.08, y=0.10)
    _style_clean_axis(right)
    handles, labels = right.get_legend_handles_labels()
    right.legend(
        handles,
        [hv_labels.get(label, label) for label in labels],
        title=f"Holdout hypervolume\n{hv_detail}",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        prop={"family": "monospace", "size": 9.5},
        labelspacing=1.3,
    )

    figure.tight_layout(w_pad=1.5)
    return figure, axes
