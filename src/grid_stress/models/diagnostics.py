"""SHAP: which inputs push the net load forecast up or down.

Pipeline step 2c. SHAP splits every prediction into one contribution per feature (in MW).
The average size of a feature's contributions ranks how important it is overall.
"""

from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")  # draw to files, never open a window

import matplotlib.pyplot as plt  # noqa: E402 (backend must be chosen first)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402


def explain(model: lgb.LGBMRegressor, features: pd.DataFrame) -> shap.Explanation:
    return shap.TreeExplainer(model)(features)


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
