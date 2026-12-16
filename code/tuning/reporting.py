"""Print the tuning results as ordinary notebook tables."""

import numpy as np

from main.helpers import position_labels, select_folds


def print_table(headings, rows):
    widths = [max(map(len, column)) for column in zip(headings, *rows)]
    for row in [headings, *rows]:
        print("  ".join(value.rjust(width) for value, width in zip(row, widths)))


def print_held_out_summary(results, recordings, setup):
    """Pool absolute errors in cm across five folds for each held-out recording.

    Each frame appears once in the test pool and four times in the training
    pool. The baseline predicts the most frequently occupied training bin.
    """
    headings = ["Recording", "Train median", "Test median", "Test MAE", "Test p95", "Baseline median"]
    rows = []

    for recording in recordings:
        fits = select_folds(results, recording, setup, (1, 2, 3, 4, 5))
        if any(fit.training_errors is None for fit in fits):
            raise ValueError("Set score_training=True when training to report training errors.")

        training_errors = np.concatenate([fit.training_errors for fit in fits])
        test_errors = np.concatenate([fit.errors for fit in fits])

        baseline_errors_by_fold = []
        for fit in fits:
            # This fold trains on the four blocks tested by the other fits.
            training_positions = np.concatenate([other.measured for other in fits if other.fold != fit.fold])
            training_bins = position_labels(training_positions, fit.edges).numpy()
            most_frequent_bin = np.bincount(training_bins).argmax()
            baseline_position = fit.edges[most_frequent_bin:most_frequent_bin + 2].mean()
            baseline_errors_by_fold.append(np.abs(fit.measured - baseline_position))

        baseline_errors = np.concatenate(baseline_errors_by_fold)
        rows.append([
            recording,
            f"{np.median(training_errors):.2f}",
            f"{np.median(test_errors):.2f}",
            f"{np.mean(test_errors):.2f}",
            f"{np.percentile(test_errors, 95):.2f}",
            f"{np.median(baseline_errors):.2f}",
        ])

    print_table(headings, rows)
