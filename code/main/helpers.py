"""Convert positions to bins and summarise predictions from fitted folds."""

import numpy as np
import torch


def position_edges(positions, bins):
    """Divide this fold's training position range into equal intervals in cm."""
    lower = positions.min()
    upper = positions.max()
    if upper <= lower:
        raise ValueError("Training positions need a positive span.")
    return np.linspace(lower, upper, bins + 1)


def position_labels(positions, edges):
    # Use internal boundaries so positions outside the span enter the nearest end bin.
    bins = np.searchsorted(edges[1:-1], positions, side="right")
    return torch.from_numpy(bins)


def predicted_positions(probabilities, edges):
    # Report the centre of the highest-probability bin (MAP) for each frame.
    centers = (edges[:-1] + edges[1:]) / 2
    return centers[probabilities.argmax(axis=1)]


def select_folds(results, recording, setup, folds):
    """Find exactly one fit for each requested fold."""
    chosen = [
        result for result in results
        if result.recording == recording and result.setup == setup and result.fold in folds
    ]
    # Missing or repeated fits would change which frames contribute to the result.
    if sorted(result.fold for result in chosen) != sorted(folds):
        raise ValueError(f"{recording}: expected exactly one result per requested fold.")
    return chosen


def print_test_errors(results, recording_names, setup):
    """Pool all five test folds, then print one median and mean per recording."""
    print(f"{'Recording':<22} {'Test median (cm)':>16} {'Test MAE (cm)':>14}")

    for recording_name in recording_names:
        fits = select_folds(results, recording_name, setup, (1, 2, 3, 4, 5))
        errors = np.concatenate([fit.errors for fit in fits])

        median_error = np.median(errors)
        mean_error = np.mean(errors)
        print(f"{recording_name:<22} {median_error:>16.2f} {mean_error:>14.2f}")
