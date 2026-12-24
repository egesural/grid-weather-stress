"""SHAP: which inputs push the net load forecast up or down.

Pipeline step 2c. SHAP splits every prediction into one contribution per feature (in MW).
The average size of a feature's contributions ranks how important it is overall.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, never open a window

import matplotlib.pyplot as plt  # noqa: E402 (backend must be chosen first)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from grid_stress.config import ModelConfig  # noqa: E402
from grid_stress.models.linear import linear_contributions  # noqa: E402
from grid_stress.models.regression import QuantileModels  # noqa: E402


def explain(
    models: QuantileModels, features: pd.DataFrame, config: ModelConfig
) -> shap.Explanation:
    """MW per feature for the P50 forecast: starting points plus tree corrections, averaged."""
    recent_trees, linear_trees = (
        shap.TreeExplainer(trees[0.5])(features)
        for trees in (models.from_recent, models.from_linear)
    )
    # What the two starting points add, compared with the average training hour.
    starts = linear_contributions(models.linear, features, config.linear)
    average = models.linear[0].mean_[config.linear.features.index("net_load_recent")]
    starts["net_load_recent"] += features["net_load_recent"] - average
    starts = starts.reindex(columns=features.columns, fill_value=0).to_numpy()
    base = (
        recent_trees.base_values + average + linear_trees.base_values + models.linear[1].intercept_
    ) / 2
    return shap.Explanation(
        values=(recent_trees.values + linear_trees.values + starts) / 2,
        base_values=base,
        data=features.to_numpy(),
        feature_names=list(features.columns),
    )


def mean_abs_shap(explanation: shap.Explanation) -> pd.Series:
    """Average size of each feature's contribution in MW, largest first."""
    sizes = np.abs(explanation.values).mean(axis=0)
    importance = pd.Series(sizes, index=explanation.feature_names, name="mean_abs_shap_mw")
    return importance.sort_values(ascending=False)


def save_shap_plot(explanation: shap.Explanation, path: Path) -> None:
    """Beeswarm plot: one dot per forecast hour and feature; colour = feature value."""
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("What drives the P50 net load forecast (MW)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close("all")
