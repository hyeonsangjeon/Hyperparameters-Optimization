"""Matplotlib visualizations designed for honest HPO comparison."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from hpo_lab.advanced import MultifidelityResult, MultiObjectiveResult
from hpo_lab.llm_pareto import LLMParetoBenchmarkResult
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

_EFFORT_SHORT = {
    "none": "none",
    "low": "low",
    "medium": "med",
    "high": "high",
}


def plot_convergence(result: BenchmarkResult):
    """Plot mean best-so-far loss with a 95% interval across seeds."""

    history = result.history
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
        mean = pivot.mean(axis=1)
        axis.plot(mean.index, mean, label=method, linewidth=2)
        if pivot.shape[1] > 1:
            critical_value = t.ppf(0.975, df=pivot.shape[1] - 1)
            ci = (
                critical_value
                * pivot.std(axis=1, ddof=1)
                / np.sqrt(pivot.shape[1])
            )
            axis.fill_between(mean.index, mean - ci, mean + ci, alpha=0.12)

    baseline = result.runs_frame.query("method == 'Baseline'")["best_cv_loss"].mean()
    axis.axhline(baseline, color="black", linestyle="--", label="Baseline")
    axis.set(
        xlabel="Completed trials",
        ylabel=f"Best CV {result.dataset.loss_name} (lower is better)",
        title="Convergence under an equal trial budget",
    )
    axis.grid(alpha=0.2)
    axis.legend(ncol=2)
    figure.tight_layout()
    return figure, axis


def plot_quality_vs_time(result: BenchmarkResult):
    """Show the quality/cost trade-off instead of reporting a winner alone."""

    summary = result.summary
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.scatter(
        summary["search_seconds_mean"],
        summary["holdout_loss_mean"],
        s=90,
    )
    for row in summary.itertuples():
        axis.annotate(
            row.method,
            (row.search_seconds_mean, row.holdout_loss_mean),
            xytext=(6, 5),
            textcoords="offset points",
        )
    axis.set(
        xlabel="Mean search time (seconds)",
        ylabel=f"Mean holdout {result.dataset.loss_name} (lower is better)",
        title="Optimization quality versus search cost",
    )
    axis.grid(alpha=0.2)
    figure.tight_layout()
    return figure, axis


def plot_seed_stability(result: BenchmarkResult):
    """Expose sensitivity to data splits and random seeds."""

    frame = result.runs_frame
    methods = frame["method"].drop_duplicates().tolist()
    values = [
        frame.loc[frame["method"] == method, "holdout_loss"].to_numpy()
        for method in methods
    ]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.boxplot(values, tick_labels=methods, showmeans=True)
    axis.set(
        ylabel=f"Holdout {result.dataset.loss_name} (lower is better)",
        title="Stability across data splits and random seeds",
    )
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    return figure, axis


def plot_pruning_budget(result: MultifidelityResult):
    """Compare resource consumption and completed/pruned trials."""

    summary = result.summary
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].bar(summary["strategy"], summary["resource_units"])
    axes[0].set(
        ylabel="Tree-fit resource units",
        title="Compute consumed",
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
    axes[1].legend()
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    return figure, axes


def plot_pareto_front(result: MultiObjectiveResult):
    """Plot all trials and highlight the non-dominated frontier."""

    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.scatter(
        result.trials["complexity"],
        result.trials["cv_loss"],
        alpha=0.45,
        label="Dominated",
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
        xlabel="Model complexity proxy (estimators x leaves, log scale)",
        ylabel="CV loss (lower is better)",
        title="Accuracy/complexity Pareto frontier",
    )
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    return figure, axis


def _ci95_array(values: np.ndarray) -> float:
    if len(values) < 2:
        return float("nan")
    critical_value = t.ppf(0.975, df=len(values) - 1)
    return float(critical_value * np.std(values, ddof=1) / np.sqrt(len(values)))


def _style_clean_axis(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(alpha=0.22)


def plot_llm_pareto_frontier(
    result: LLMParetoBenchmarkResult,
    *,
    method: str = "MOTPE",
    seed: int | None = None,
):
    """Plot CV search trials, holdout Pareto frontier, knee, and Baseline."""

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
        label=f"{method} holdout Pareto ({len(frontier)} pts)",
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
        label="Selected knee (CV -> holdout)",
    )
    axis.annotate(
        f"Knee ({knee_y:.1f}%, ${knee_x:.2f})",
        (knee_x, knee_y),
        xytext=(10, -14),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
    )

    all_x = list(frontier["holdout_cost_per_1k_usd"]) + [knee_x]
    all_y = list(frontier["holdout_accuracy"] * 100.0) + [knee_y]
    if not run.trials.empty:
        all_x.extend(run.trials["cv_cost_per_1k_usd"].tolist())
        all_y.extend((run.trials["cv_accuracy"] * 100.0).tolist())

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
            label="Baseline (holdout)",
        )
        axis.annotate(
            f"Baseline ({base_y:.1f}%, ${base_x:.2f})",
            (base_x, base_y),
            xytext=(9, -12),
            textcoords="offset points",
            fontsize=8.5,
            color="#334155",
        )
        all_x.append(base_x)
        all_y.append(base_y)

    x_span = max(max(all_x) - min(all_x), 0.5)
    y_span = max(max(all_y) - min(all_y), 8.0)
    axis.set_xlim(max(0.0, min(all_x) - 0.12 * x_span), max(all_x) + 0.18 * x_span)
    axis.set_ylim(min(all_y) - 0.16 * y_span, max(all_y) + 0.22 * y_span)

    axis.text(
        0.97,
        0.05,
        (
            f"Holdout HV = {run.holdout_hypervolume:.3f}\n"
            f"CV HV      = {run.cv_hypervolume:.3f}\n"
            f"Knee VRAM  = {run.knee_holdout_vram_gib:.1f} GiB"
        ),
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        multialignment="left",
        fontsize=8.5,
        family="monospace",
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#F8FAFC",
            "edgecolor": "#CBD5E1",
            "alpha": 0.94,
        },
    )
    axis.set(
        xlabel="Cost per 1k requests (USD, lower is better)",
        ylabel="Accuracy (%, higher is better)",
        title=f"LLM Pareto frontier: {method} (seed {selected_seed})",
    )
    _style_clean_axis(axis)
    axis.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.5)
    figure.tight_layout()
    return figure, axis


def plot_llm_hypervolume_ci(result: LLMParetoBenchmarkResult):
    """Plot multi-seed holdout Pareto hypervolume means with 95% Student-t CIs."""

    summary = result.summary.reset_index(drop=True)
    runs = result.runs_frame
    n_seeds = len(result.config.seeds)

    figure, axis = plt.subplots(figsize=(8.8, 4.8))
    y_positions = np.arange(len(summary))
    means = summary["holdout_hv_mean"].to_numpy(dtype=float)
    cis = summary["holdout_hv_ci95"].to_numpy(dtype=float)
    safe_cis = np.where(np.isfinite(cis), cis, 0.0)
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
    if n_seeds > 1:
        axis.errorbar(
            means,
            y_positions,
            xerr=safe_cis,
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.6,
            capsize=4,
            zorder=4,
        )

    max_right = 0.0
    for idx, row in summary.iterrows():
        method_runs = runs.loc[runs["method"] == row["method"], "holdout_hypervolume"].to_numpy(dtype=float)
        if len(method_runs) > 1:
            offsets = np.linspace(-0.14, 0.14, len(method_runs))
        else:
            offsets = np.zeros(len(method_runs))
        axis.scatter(
            method_runs,
            np.full_like(method_runs, float(idx)) + offsets,
            color="#0F172A",
            facecolor="white",
            s=28,
            linewidth=1.1,
            zorder=5,
        )
        right_edge = max(
            float(row["holdout_hv_mean"]) + float(safe_cis[idx]),
            float(np.max(method_runs)) if len(method_runs) else 0.0,
        )
        max_right = max(max_right, right_edge)
        label = (
            f"{row['holdout_hv_mean']:.3f} ± {row['holdout_hv_ci95']:.3f}"
            if np.isfinite(row["holdout_hv_ci95"])
            else f"{row['holdout_hv_mean']:.3f}"
        )
        axis.text(
            right_edge + 0.08,
            idx,
            label,
            va="center",
            ha="left",
            fontsize=8.8,
            color="#0F172A",
        )

    baseline_rows = summary.loc[summary["method"] == "Baseline", "holdout_hv_mean"]
    if not baseline_rows.empty:
        axis.axvline(
            float(baseline_rows.iloc[0]),
            color="#475569",
            linestyle="--",
            linewidth=1.2,
            zorder=1,
            label="Baseline mean HV",
        )

    axis.set_yticks(y_positions)
    axis.set_yticklabels(summary["method"])
    axis.invert_yaxis()
    axis.set_xlim(0.0, max_right * 1.24 + 0.2)
    axis.set(
        xlabel="Holdout 2D hypervolume (higher is better)",
        title=f"LLM Pareto hypervolume across {n_seeds} seeds (mean ± 95% CI)",
    )
    _style_clean_axis(axis)
    figure.tight_layout()
    return figure, axis


def plot_llm_workload_decomposition(
    workload_df: pd.DataFrame,
    lora_df: pd.DataFrame,
):
    """Decompose workload x reasoning effort and backend x quantization regimes."""

    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

    # Left panel: Workload x Reasoning Effort.
    left = axes[0]
    effort_order = ("none", "low", "medium", "high")
    offset_map = {
        "short_factual": {
            "none": (0, 8, "center"),
            "low": (0, 8, "center"),
            "medium": (0, 8, "center"),
            "high": (-8, -14, "center"),
        },
        "multi_step_reasoning": {
            "none": (8, -3, "left"),
            "low": (8, -4, "left"),
            "medium": (4, -13, "center"),
            "high": (-10, 8, "center"),
        },
        "domain_adaptation_mcqa": {
            "none": (0, -14, "center"),
            "low": (0, -14, "center"),
            "medium": (0, -14, "center"),
            "high": (0, -14, "center"),
        },
    }
    for workload in ("short_factual", "multi_step_reasoning", "domain_adaptation_mcqa"):
        subset = workload_df.loc[workload_df["workload"] == workload].copy()
        if subset.empty:
            continue
        subset["_order"] = subset["reasoning_effort"].map(
            {name: i for i, name in enumerate(effort_order)}
        )
        subset = subset.sort_values("_order")
        style = _WORKLOAD_STYLES[workload]
        xs = subset["cost_per_1k_usd"].to_numpy(dtype=float)
        ys = subset["accuracy"].to_numpy(dtype=float) * 100.0
        left.plot(
            xs,
            ys,
            color=style["color"],
            marker=style["marker"],
            linewidth=2.2,
            markersize=6.5,
            label=_WORKLOAD_LABELS[workload],
        )
        for x_val, y_val, effort in zip(xs, ys, subset["reasoning_effort"]):
            dx, dy, align = offset_map[workload].get(str(effort), (0, 7, "center"))
            left.annotate(
                _EFFORT_SHORT.get(str(effort), str(effort)),
                (x_val, y_val),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                fontsize=7.8,
                color=style["color"],
            )

    min_x = float(workload_df["cost_per_1k_usd"].min())
    max_x = float(workload_df["cost_per_1k_usd"].max())
    min_y = float(workload_df["accuracy"].min() * 100.0)
    max_y = float(workload_df["accuracy"].max() * 100.0)
    left.set_xlim(max(0.0, min_x - 0.25), max_x + 0.40)
    left.set_ylim(min_y - 6.0, max_y + 8.0)
    left.set(
        xlabel="Cost per 1k requests (USD, lower is better)",
        ylabel="Holdout accuracy (%, higher is better)",
        title="Workload × reasoning effort (Unsloth bf16)",
    )
    _style_clean_axis(left)
    left.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)

    # Right panel: Backend x Quantization VRAM + accuracy/cost summary.
    right = axes[1]
    quant_order = [
        q for q in ("bf16", "int4_ptq", "int4_qat")
        if q in set(lora_df["quantization"])
    ]
    x_idx = np.arange(len(quant_order))
    width = 0.35
    hf_vals = []
    unsloth_vals = []
    tick_labels = []
    for quant in quant_order:
        hf_row = lora_df.loc[
            (lora_df["backend"] == "hf_peft") & (lora_df["quantization"] == quant)
        ]
        us_row = lora_df.loc[
            (lora_df["backend"] == "unsloth") & (lora_df["quantization"] == quant)
        ]
        hf_vram = float(hf_row["vram_gib"].iloc[0]) if not hf_row.empty else 0.0
        us_vram = float(us_row["vram_gib"].iloc[0]) if not us_row.empty else 0.0
        hf_vals.append(hf_vram)
        unsloth_vals.append(us_vram)
        ref_row = us_row if not us_row.empty else hf_row
        acc_pct = float(ref_row["accuracy"].iloc[0]) * 100.0
        cost_usd = float(ref_row["cost_per_1k_usd"].iloc[0])
        tick_labels.append(f"{quant}\n{acc_pct:.1f}% · ${cost_usd:.2f}")

    bars_hf = right.bar(
        x_idx - width / 2,
        hf_vals,
        width=width,
        color="#64748B",
        alpha=0.88,
        edgecolor="#1E293B",
        linewidth=0.6,
        label="HF PEFT",
    )
    bars_us = right.bar(
        x_idx + width / 2,
        unsloth_vals,
        width=width,
        color="#059669",
        alpha=0.88,
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Unsloth (same acc)",
    )
    for bar in (*bars_hf, *bars_us):
        height = bar.get_height()
        right.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1.5,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#0F172A",
        )

    max_vram = max(*hf_vals, *unsloth_vals, 1.0)
    right.set_ylim(0.0, max_vram * 1.18)
    right.set_xticks(x_idx)
    right.set_xticklabels(tick_labels, fontsize=8.8)
    right.set(
        ylabel="Peak training VRAM (GiB, lower is better)",
        title="LoRA backend × quantization (rank=16, low effort)",
    )
    _style_clean_axis(right)
    right.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)

    figure.tight_layout(w_pad=2.4)
    return figure, axes


def plot_headline_summary(
    tabular_runs: pd.DataFrame,
    llm_runs: pd.DataFrame,
    llm_pareto: pd.DataFrame,
):
    """Render a two-panel publication summary: Tabular HPO + LLM Pareto frontier."""

    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # --- Left Panel: Tabular HPO Equal-Budget Holdout MSE ---
    left = axes[0]
    tab_rows: list[dict[str, float | str]] = []
    for method, group in tabular_runs.groupby("method", sort=False):
        vals = group["holdout_loss"].to_numpy(dtype=float)
        tab_rows.append(
            {
                "method": str(method),
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        )
    tab_summary = pd.DataFrame(tab_rows).sort_values(
        by="mean",
        ascending=True,
        key=lambda col: col,
    )
    # Place Baseline at the bottom as a visual reference row.
    non_base = tab_summary.loc[tab_summary["method"] != "Baseline"]
    base_df = tab_summary.loc[tab_summary["method"] == "Baseline"]
    tab_summary = pd.concat([non_base, base_df], ignore_index=True)

    y_pos = np.arange(len(tab_summary))
    for idx, row in tab_summary.iterrows():
        method_name = str(row["method"])
        color = _METHOD_COLORS.get(method_name, "#2563EB")
        left.hlines(
            idx,
            row["min"],
            row["max"],
            color=color,
            linewidth=4.0,
            alpha=0.35,
            zorder=2,
        )
        left.scatter(
            [row["min"], row["max"]],
            [idx, idx],
            color=color,
            s=28,
            alpha=0.75,
            zorder=3,
        )
        left.scatter(
            [row["mean"]],
            [idx],
            color=color,
            edgecolor="#0F172A",
            linewidth=0.8,
            s=78,
            zorder=4,
        )

    if not base_df.empty:
        base_mean = float(base_df["mean"].iloc[0])
        left.axvline(
            base_mean,
            color="#475569",
            linestyle="--",
            linewidth=1.2,
            zorder=1,
        )
        if len(non_base) > 0:
            left.axhline(
                len(non_base) - 0.5,
                color="#CBD5E1",
                linestyle=":",
                linewidth=1.0,
            )

    min_mse = float(tab_summary["min"].min())
    max_mse = float(tab_summary["max"].max())
    mse_span = max(max_mse - min_mse, 100.0)
    for idx, row in tab_summary.iterrows():
        left.text(
            float(row["max"]) + 0.03 * mse_span,
            idx,
            f"{row['mean']:.0f} ({row['min']:.0f}–{row['max']:.0f})",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#0F172A",
        )

    n_tab_seeds = int(tabular_runs["seed"].nunique()) if "seed" in tabular_runs else 1
    left.set_yticks(y_pos)
    left.set_yticklabels(tab_summary["method"], fontsize=9.0)
    left.invert_yaxis()
    left.set_xlim(min_mse - 0.08 * mse_span, max_mse + 0.44 * mse_span)
    left.set(
        xlabel=f"Holdout MSE (mean & range across {n_tab_seeds} seeds, lower is better)",
        title="Tabular HPO: Equal-Budget Holdout MSE (↓)",
    )
    _style_clean_axis(left)

    # --- Right Panel: LLM Decoding / Reasoning / LoRA Pareto Frontier ---
    right = axes[1]
    hv_rows: list[dict[str, float | str]] = []
    for method, group in llm_runs.groupby("method", sort=False):
        hvs = group["holdout_hypervolume"].to_numpy(dtype=float)
        hv_rows.append(
            {
                "method": str(method),
                "mean": float(np.mean(hvs)),
                "ci95": _ci95_array(hvs),
            }
        )
    hv_summary = pd.DataFrame(hv_rows).sort_values(
        "mean",
        ascending=False,
        ignore_index=True,
    )

    opt_methods = [m for m in hv_summary["method"] if m != "Baseline"]
    focus_method = "MOTPE" if "MOTPE" in opt_methods else (opt_methods[0] if opt_methods else "Baseline")
    focus_runs = llm_runs.loc[llm_runs["method"] == focus_method]
    if not focus_runs.empty:
        median_hv = float(focus_runs["holdout_hypervolume"].median())
        rep_idx = (focus_runs["holdout_hypervolume"] - median_hv).abs().idxmin()
        rep_seed = int(focus_runs.loc[rep_idx, "seed"])
    else:
        rep_seed = int(llm_runs["seed"].iloc[0])

    seed_pareto = llm_pareto.loc[llm_pareto["seed"] == rep_seed]
    line_styles = {
        "MOTPE": {"linestyle": "-", "linewidth": 2.3, "marker": "o", "ms": 5.8, "zorder": 4},
        "Grid": {"linestyle": "--", "linewidth": 1.7, "marker": "s", "ms": 4.8, "zorder": 3},
        "NSGA-II": {"linestyle": "-.", "linewidth": 1.5, "marker": "^", "ms": 4.8, "zorder": 3},
        "Random": {"linestyle": ":", "linewidth": 1.5, "marker": "v", "ms": 4.4, "zorder": 2},
    }

    plotted_x: list[float] = []
    plotted_y: list[float] = []
    for method in ("MOTPE", "Grid", "NSGA-II", "Random"):
        sub = seed_pareto.loc[seed_pareto["method"] == method].sort_values(
            "holdout_cost_per_1k_usd"
        )
        if sub.empty:
            continue
        style = line_styles[method]
        xs = sub["holdout_cost_per_1k_usd"].to_numpy(dtype=float)
        ys = sub["holdout_accuracy"].to_numpy(dtype=float) * 100.0
        right.plot(
            xs,
            ys,
            color=_METHOD_COLORS[method],
            label=method,
            **style,
        )
        plotted_x.extend(xs.tolist())
        plotted_y.extend(ys.tolist())

    # Plot Baseline and focus-method Knee from llm_runs on rep_seed.
    base_run = llm_runs.loc[
        (llm_runs["method"] == "Baseline") & (llm_runs["seed"] == rep_seed)
    ]
    if not base_run.empty:
        bx = float(base_run["knee_holdout_cost"].iloc[0])
        by = float(base_run["knee_holdout_accuracy"].iloc[0]) * 100.0
        right.scatter(
            [bx],
            [by],
            marker="D",
            s=82,
            color=_METHOD_COLORS["Baseline"],
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
            label="Baseline",
        )
        right.annotate(
            f"Baseline ({by:.1f}%)",
            (bx, by),
            xytext=(-10, -2),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8.0,
            color="#334155",
        )
        plotted_x.append(bx)
        plotted_y.append(by)

    focus_seed_run = llm_runs.loc[
        (llm_runs["method"] == focus_method) & (llm_runs["seed"] == rep_seed)
    ]
    if not focus_seed_run.empty and focus_method != "Baseline":
        kx = float(focus_seed_run["knee_holdout_cost"].iloc[0])
        ky = float(focus_seed_run["knee_holdout_accuracy"].iloc[0]) * 100.0
        right.scatter(
            [kx],
            [ky],
            marker="*",
            s=220,
            color="#F59E0B",
            edgecolor="#0F172A",
            linewidth=0.85,
            zorder=6,
            label=f"{focus_method} knee",
        )
        plotted_x.append(kx)
        plotted_y.append(ky)

    n_llm_seeds = int(llm_runs["seed"].nunique())
    hv_lines = [f"Holdout HV ({n_llm_seeds} seeds, ±95% CI)"]
    for row in hv_summary.itertuples():
        if np.isfinite(row.ci95):
            hv_lines.append(f"{row.method:<8} {row.mean:.2f} ± {row.ci95:.2f}")
        else:
            hv_lines.append(f"{row.method:<8} {row.mean:.2f}")

    right.text(
        0.97,
        0.04,
        "\n".join(hv_lines),
        transform=right.transAxes,
        ha="right",
        va="bottom",
        multialignment="left",
        fontsize=7.8,
        family="monospace",
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#F8FAFC",
            "edgecolor": "#CBD5E1",
            "alpha": 0.94,
        },
    )

    if plotted_x and plotted_y:
        x_lo, x_hi = min(plotted_x), max(plotted_x)
        y_lo, y_hi = min(plotted_y), max(plotted_y)
        x_span = max(x_hi - x_lo, 0.6)
        y_span = max(y_hi - y_lo, 10.0)
        right.set_xlim(max(0.0, x_lo - 0.12 * x_span), x_hi + 0.18 * x_span)
        right.set_ylim(y_lo - 0.24 * y_span, y_hi + 0.30 * y_span)

    right.set(
        xlabel="Holdout cost per 1k requests (USD, lower is better)",
        ylabel="Holdout accuracy (%, higher is better)",
        title=f"LLM Decoding / LoRA Pareto Frontier (seed {rep_seed})",
    )
    _style_clean_axis(right)
    right.legend(
        loc="upper left",
        ncol=3,
        frameon=True,
        framealpha=0.92,
        fontsize=7.8,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    figure.tight_layout(w_pad=2.6)
    return figure, axes
