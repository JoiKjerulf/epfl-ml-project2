"""Average activity by position within each trial, then train the existing classifier."""

from dataclasses import dataclass

import numpy as np
import torch

from main.data import load_recording, make_trial_folds, trials_in_order
from main.training import Result, Scaler, evaluate, fit_model, position_edges, position_labels


@dataclass
class SpatialSamples:
    # Each row represents one occupied position bin during one trial.
    activity: np.ndarray
    positions: np.ndarray
    trials: np.ndarray
    frame_groups: list[np.ndarray]


def average_trial_bins(recording, raw_rows, edges):
    """Build one equally weighted example per occupied trial–bin pair."""
    positions = recording.positions[raw_rows]
    trials = recording.trials[raw_rows]
    labels = np.searchsorted(edges[1:-1], positions, side="right")

    activity_means = []
    position_means = []
    trial_labels = []
    frame_groups = []

    # Work trial by trial so averaging cannot mix training and test trials.
    for trial in trials_in_order(trials):
        trial_rows = np.flatnonzero(trials == trial)

        # Skip bins that this trial never visited. Each occupied bin gets one vote,
        # regardless of how long the mouse spent there.
        for bin_label in np.unique(labels[trial_rows]):
            selected = trial_rows[labels[trial_rows] == bin_label]
            frames = raw_rows[selected]
            activity = recording.activity[frames]

            activity_means.append(activity.mean(axis=0, dtype=np.float64))
            position_means.append(recording.positions[frames].mean())
            trial_labels.append(trial)
            frame_groups.append(frames)

    return SpatialSamples(
        np.asarray(activity_means, dtype=np.float32),
        np.asarray(position_means),
        np.asarray(trial_labels),
        frame_groups,
    )


def train_spatial(recording, setups, settings, progress=True):
    """Return frame results and spatial-average results from the same fitted models."""
    # This method averages the loaded activity itself. With binary activity, the
    # average is the fraction of frames above threshold for each neuron.
    if any(setup.history for setup in setups):
        raise ValueError("Spatial training uses setups with history=().")

    folds = make_trial_folds(recording, validation=True)
    frame_results = []
    spatial_results = []

    for setup in setups:
        for fold in folds:
            if progress:
                print(f"{recording.name} · spatial averages · {setup.label()} · fold {fold.number}", flush=True)

            # Split whole trials first. Only training positions determine bin edges.
            training_frames = recording.target_rows[fold.training_indices]
            validation_frames = recording.target_rows[fold.validation_indices]
            test_frames = recording.target_rows[fold.test_indices]
            training_positions = recording.positions[training_frames]
            edges = position_edges(training_positions, setup.bins)

            training_samples = average_trial_bins(recording, training_frames, edges)
            validation_samples = average_trial_bins(recording, validation_frames, edges)

            # Fit scaling on the averaged training examples. Validation chooses the
            # saved epoch using averaged validation examples and their mean positions.
            scaler = Scaler.fit(training_samples.activity)
            training = torch.from_numpy(scaler.transform(training_samples.activity))
            validation = torch.from_numpy(scaler.transform(validation_samples.activity))
            model, edges, epochs, saved_epoch, _ = fit_model(
                training, training_samples.positions, training_samples.trials, setup, settings,
                edges=edges, validation=(validation, validation_samples.positions),
            )

            # First test on individual frames, for a comparison with the frame-trained
            # method on exactly the same observations.
            test_values = scaler.transform(recording.activity[test_frames])
            labels = position_labels(recording.positions[test_frames], edges)
            _, probabilities = evaluate(
                model, torch.from_numpy(test_values), labels, settings.batch_size,
            )
            frame_results.append(Result(
                recording.name, setup, fold.number, test_frames, recording.times[test_frames],
                recording.trials[test_frames], recording.positions[test_frames],
                probabilities, edges, model, scaler, epochs, saved_epoch,
                training_samples="Trial-bin averages", test_samples="Frames",
            ))

            # Then test the same weights on one average per test trial and occupied bin.
            # Keep every contributing frame index so each average can be traced back.
            test_samples = average_trial_bins(recording, test_frames, edges)
            test_values = scaler.transform(test_samples.activity)
            labels = position_labels(test_samples.positions, edges)
            _, probabilities = evaluate(
                model, torch.from_numpy(test_values), labels, settings.batch_size,
            )
            average_times = np.array([
                recording.times[frames].mean() for frames in test_samples.frame_groups
            ])
            spatial_results.append(Result(
                recording.name, setup, fold.number, test_samples.frame_groups, average_times,
                test_samples.trials, test_samples.positions, probabilities,
                edges, model, scaler, epochs, saved_epoch,
                training_samples="Trial-bin averages", test_samples="Trial-bin averages",
            ))

    return frame_results, spatial_results


def train_spatial_recordings(
    data_folder, names, setup, settings, trim_fraction=0.05, *, binarize=False, mad_multiplier=3.0,
):
    frame_results = []
    spatial_results = []

    # Use the same loading options for every recording in this comparison.
    for name in names:
        recording = load_recording(
            data_folder, name, trim_fraction, binarize=binarize, mad_multiplier=mad_multiplier,
        )
        frames, averages = train_spatial(recording, [setup], settings)
        frame_results.extend(frames)
        spatial_results.extend(averages)
        del recording

    return frame_results, spatial_results
