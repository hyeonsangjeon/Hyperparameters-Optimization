from __future__ import annotations

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from hpo_lab.plots import plot_convergence, plot_seed_stability


def _small_benchmark(n_seeds: int):
    history = pd.DataFrame(
        [
            ("Random", 17, 1, 8.0),
            ("Random", 17, 2, 2.0),
            ("Random", 42, 1, 12.0),
            ("Random", 42, 2, 1.0),
        ],
        columns=["method", "seed", "trial", "best_cv_loss"],
    )
    runs = pd.DataFrame(
        [
            ("Baseline", 17, 6.0, 4.0),
            ("Random", 17, 2.0, 3.0),
            ("Baseline", 42, 9.0, 4.0),
            ("Random", 42, 1.0, 5.0),
        ],
        columns=["method", "seed", "best_cv_loss", "holdout_loss"],
    )
    seeds = (17, 42)[:n_seeds]
    return SimpleNamespace(
        config=SimpleNamespace(methods=("Random",), seeds=seeds),
        dataset=SimpleNamespace(loss_name="MSE"),
        history=history[history["seed"].isin(seeds)],
        runs_frame=runs[runs["seed"].isin(seeds)],
    )


def test_convergence_band_tracks_observed_extremes_at_each_trial() -> None:
    figure, axis = plot_convergence(_small_benchmark(2))
    try:
        mean = next(line for line in axis.lines if line.get_label() == "Random")
        np.testing.assert_allclose(mean.get_ydata(), [10, 1.5])
        vertices = axis.collections[0].get_paths()[0].vertices
        assert set(vertices[vertices[:, 0] == 1, 1]) == {8, 12}
        assert set(vertices[vertices[:, 0] == 2, 1]) == {1, 2}
        assert "observed" in axis.get_title().lower()
    finally:
        plt.close(figure)


def test_convergence_with_one_seed_has_no_interval() -> None:
    figure, axis = plot_convergence(_small_benchmark(1))
    try:
        assert not axis.collections
        assert "seed 17" in axis.get_title().lower()
        assert "95%" not in axis.get_title()
    finally:
        plt.close(figure)


@pytest.mark.parametrize("n_seeds", [1, 2])
def test_stability_shows_each_seed_even_when_values_tie(n_seeds: int) -> None:
    result = _small_benchmark(n_seeds)
    figure, axis = plot_seed_stability(result)
    try:
        dots = {group.get_label(): group.get_offsets() for group in axis.collections}
        assert len(dots) == n_seeds
        np.testing.assert_allclose(dots["Seed 17"][:, 1], [4, 3])
        if n_seeds == 2:
            np.testing.assert_allclose(dots["Seed 42"][:, 1], [4, 5])
            assert dots["Seed 17"][0, 0] != dots["Seed 42"][0, 0]
    finally:
        plt.close(figure)
