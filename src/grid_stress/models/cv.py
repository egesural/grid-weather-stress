"""Expanding-window cross-validation: always train on the past, test on the future.

Pipeline step 2 (model training). The last `n_folds * test_days` of data are cut into
consecutive test blocks. For each block, the model trains on everything before it (so the training
window grows, or "expands", fold after fold) and is tested on that block only.
Random splits would let the model peek at neighbouring future hours, so they are
never used here.

    data:   |------------------------------------------------------|
    fold 1: |== train ==| gap |test|
    fold 2: |======= train ======| gap |test|
    fold 3: |=========== train ===========| gap |test|
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from grid_stress.config import CV


class Fold(NamedTuple):
    number: int
    train_rows: np.ndarray  # row positions in the dataset
    test_rows: np.ndarray
    test_start: pd.Timestamp


def expanding_window_folds(issue_times: pd.Series, cv: CV) -> list[Fold]:
    """Split rows into expanding-window folds by issue time.

    The gap drops training rows whose target (issue time + horizon) would fall inside
    the test block. config.py ensures gap_h >= the longest horizon.
    """
    # Cut at midnight, so a daily forecast never falls exactly on a block edge (the 10:00
    # Central issue time moves by one hour in UTC when clocks change).
    data_end = issue_times.max().normalize() + pd.Timedelta(days=1)
    test_length = pd.Timedelta(days=cv.test_days)
    gap = pd.Timedelta(hours=cv.gap_h)
    first_test_start = data_end - cv.n_folds * test_length

    available_training = first_test_start - gap - issue_times.min()
    if available_training < pd.Timedelta(days=cv.min_train_days):
        raise ValueError(
            f"Only {available_training} of training data before the first test block, "
            f"need {cv.min_train_days} days. Download more data or reduce n_folds/test_days."
        )

    folds = []
    for number in range(1, cv.n_folds + 1):
        test_start = first_test_start + (number - 1) * test_length
        test_end = test_start + test_length
        train_rows = np.flatnonzero(issue_times < test_start - gap)
        test_rows = np.flatnonzero((issue_times >= test_start) & (issue_times < test_end))
        folds.append(Fold(number, train_rows, test_rows, test_start))
    return folds
