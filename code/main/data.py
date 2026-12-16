"""Load one recording and construct the inputs used to predict position."""

import csv
import json
from dataclasses import dataclass, asdict
from itertools import islice
from pathlib import Path

import numpy as np

from main.setups import Setup


@dataclass
class Recording:
    # Activity and behavior use the original CSV row order.
    # target_rows identifies the frames where we will train or score predictions.
    name: str
    times: np.ndarray
    positions: np.ndarray
    trials: np.ndarray
    activity: np.ndarray
    neuron_ids: tuple
    target_rows: np.ndarray
    segment_edges: np.ndarray


def load_recording(data_folder, name, trim_fraction=0.05, *, binarize=False, mad_multiplier=3.0):
    """Align behaviour and activity, then identify which frames to predict.

    trim_fraction excludes that fraction of the position range at each end.
    Pass 0.0 for the full track, as in the main notebooks.
    """
    folder = Path(data_folder) / name
    with (folder / "behavior_data.csv").open() as source:
        rows = list(csv.DictReader(source))

    # Convert CSV text into numerical arrays so we can calculate with whole columns.
    times = np.array([float(row["imaging_frames_times"]) for row in rows])
    positions = np.array([float(row["position"]) for row in rows])

    # Some sessions start before the first labelled trial. Keep those rows
    # aligned with the neural CSV, but exclude them from targets and histories.
    trial_labels = [row["trials"].strip() for row in rows]
    first_trial_row = next(
        (index for index, label in enumerate(trial_labels) if label),
        len(rows),
    )
    if first_trial_row == len(rows):
        raise ValueError(f"{name}: no labelled trials.")

    trials = np.full(len(rows), -1.0)
    trials[first_trial_row:] = [
        float(label) for label in trial_labels[first_trial_row:]
    ]

    # Normalize the spelling before converting the exported reward flags to booleans.
    flags = [row["reward_zones"].strip().lower() for row in rows]

    # The set difference leaves any values outside the two accepted spellings.
    if set(flags) - {"true", "false"}:
        raise ValueError("Reward flags must be True or False.")
    reward_zones = np.array(flags) == "true"

    activity, neuron_ids = read_activity(folder, times)
    if not all(np.isfinite(values).all() for values in (times, positions, trials, activity)):
        raise ValueError("The recording contains nonfinite times, positions, trials or activity.")

    if binarize:
        binarize_activity(folder, activity, neuron_ids, mad_multiplier)

    # Find breaks in imaging. History averages will restart after each break.
    intervals = np.diff(times)
    if np.any(intervals <= 0):
        raise ValueError("Imaging times must increase.")

    # The first frame starts a segment. A gap longer than three median intervals
    # starts another one. Each pair of segment edges marks a start and stop row.
    starts_segment = np.r_[True, intervals > 3 * np.median(intervals)]
    starts_segment[first_trial_row] = True

    # Splitting by whole trials is safe only if history also stops at trial boundaries.
    if np.any((trials[1:] != trials[:-1]) & ~starts_segment[1:]):
        raise ValueError("A trial boundary has no imaging gap, so history would cross trials.")

    segment_edges = np.r_[np.flatnonzero(starts_segment), len(times)]

    # Keep prediction targets inside the trimmed track and outside reward zones.
    # np.ptp gives the distance between the smallest and largest observed positions.
    trim = trim_fraction * np.ptp(positions)
    keep = (positions >= positions.min() + trim) & (positions <= positions.max() - trim)
    keep[:first_trial_row] = False
    target_rows = np.flatnonzero(keep & ~reward_zones)

    return Recording(
        name, times, positions, trials, activity, neuron_ids, target_rows, segment_edges,
    )


def read_activity(folder, times):
    """Read the neural CSV and check it lines up with the behavior timestamps."""
    # Read a few hundred neural rows at a time because these CSVs can be several GB.
    with (folder / "spikes_data.csv").open() as source:
        # The first column is time. The remaining headers identify the neurons.
        neuron_ids = tuple(next(csv.reader(source))[1:])

        # Allocate the final array once. Float32 keeps the activity matrix smaller.
        activity = np.empty((len(times), len(neuron_ids)), dtype=np.float32)

        # Each block fills the next stretch of rows in that array.
        start = 0
        # Read up to 512 lines. The loop ends when the file returns an empty list.
        while lines := list(islice(source, 512)):
            block = np.loadtxt(lines, delimiter=",", ndmin=2)
            stop = start + len(block)

            # A neural row must describe the same imaging frame as its behavior row.
            # The tolerance allows differences of up to one microsecond in the exports.
            if stop > len(times) or np.any(np.abs(block[:, 0] - times[start:stop]) > 1e-6):
                raise ValueError("Behavior and neural imaging rows do not align.")

            activity[start:stop] = block[:, 1:]
            start = stop

    # Stop here if the input arrays cannot support meaningful position predictions.
    if start != len(times):
        raise ValueError("Behavior and neural files have different frame counts.")
    return activity, neuron_ids


def binarize_activity(folder, activity, neuron_ids, mad_multiplier):
    """Replace activity with threshold crossings using each neuron’s MAD."""
    # Match MAD values to the activity columns by neuron ID, then threshold each frame.
    with (folder / "mad_data.csv").open() as source:
        mad_rows = csv.reader(source)
        next(mad_rows)
        mad_by_id = dict(mad_rows)
    mad = np.array([float(mad_by_id.get(neuron_id, "nan")) for neuron_id in neuron_ids])
    if not np.isfinite(mad).all() or np.any(mad < 0):
        raise ValueError("Binarization needs a finite, nonnegative MAD for every recorded neuron.")
    if not np.isfinite(mad_multiplier) or mad_multiplier < 0:
        raise ValueError("The MAD multiplier must be finite and nonnegative.")
    activity[:] = activity > mad_multiplier * mad


def build_features(recording, history):
    """Build one row per target frame, with one column per neuron for each time window.

    Start with current activity. For each history duration in seconds, append
    each neuron's mean from that far back through the current frame. Windows
    stop at the start of the current uninterrupted imaging segment.
    """
    target_rows = recording.target_rows
    neuron_count = len(recording.neuron_ids)

    # Each group contains one column per neuron. Current activity comes first,
    # followed by the history windows in the order supplied by the setup.
    features = np.empty((len(target_rows), neuron_count * (1 + len(history))), dtype=np.float32)

    # Translate segment boundaries from raw CSV rows into rows of the feature array.
    target_edges = np.searchsorted(target_rows, recording.segment_edges)

    # Work on each uninterrupted stretch of imaging separately.
    for segment, (start, stop) in enumerate(
        zip(recording.segment_edges[:-1], recording.segment_edges[1:])
    ):
        output_rows = slice(target_edges[segment], target_edges[segment + 1])

        # Subtract the segment start so these indices address the arrays below.
        local_rows = target_rows[output_rows] - start
        times = recording.times[start:stop]
        activity = recording.activity[start:stop]

        features[output_rows, :neuron_count] = activity[local_rows]
        if not history:
            continue

        # sums[k] holds the total activity in the first k frames of this segment.
        # Subtracting two totals gives a window sum without summing its frames again.
        # Use all raw frames here, so excluded targets can still inform later averages.
        sums = np.zeros((len(activity) + 1, neuron_count), dtype=np.float64)
        np.cumsum(activity, axis=0, dtype=np.float64, out=sums[1:])
        ends = local_rows + 1

        for group, seconds in enumerate(history, start=1):
            # Find the first timestamp inside each window, including its left boundary.
            starts = np.searchsorted(times, times[local_rows] - seconds, side="left")

            # Divide by the number of available frames. A window near the start of
            # a segment can be shorter than requested. [:, None] shares each frame
            # count across every neuron column in that row.
            means = (sums[ends] - sums[starts]) / (ends - starts)[:, None]

            columns = slice(group * neuron_count, (group + 1) * neuron_count)
            features[output_rows, columns] = means

    return features


@dataclass
class TrialFold:
    """One training/test split, using indices into the retained feature rows."""

    number: int
    training_indices: np.ndarray
    test_indices: np.ndarray
    validation_indices: np.ndarray | None = None


def trials_in_order(trials):
    """Return distinct trial labels in the order they first appear."""
    _, first_indices = np.unique(trials, return_index=True)
    return trials[np.sort(first_indices)]


def make_trial_folds(recording, *, validation=False):
    """Test on each of five consecutive trial blocks once and train on the other four.

    Only the spatial comparison sets validation=True. It reserves some of
    the remaining trials to choose an epoch without using the test block.
    """
    trials = recording.trials[recording.target_rows]
    ordered_trials = trials_in_order(trials)
    if len(ordered_trials) < 5:
        raise ValueError("Five test folds require at least five retained trials.")

    # Split whole trials into five consecutive groups. If the count is not divisible
    # by five, the earlier groups receive one extra trial. Frame counts may differ.
    test_groups = np.array_split(ordered_trials, 5)
    folds = []
    for number, test_trials in enumerate(test_groups, start=1):
        is_test = np.isin(trials, test_trials)
        is_training = ~is_test
        validation_indices = None
        if validation:
            # The spatial comparison keeps its original validation rule: take
            # the middle trials from evenly spaced parts of the training block.
            remaining_trials = ordered_trials[~np.isin(ordered_trials, test_trials)]
            count = max(1, len(remaining_trials) // 5)
            midpoints = (np.arange(count) + 0.5) * len(remaining_trials) / count
            validation_trials = remaining_trials[midpoints.astype(int)]
            is_validation = np.isin(trials, validation_trials)
            validation_indices = np.flatnonzero(is_validation)
            is_training &= ~is_validation

        # Keep frames in chronological order inside each group.
        training_indices = np.flatnonzero(is_training)
        test_indices = np.flatnonzero(is_test)
        folds.append(TrialFold(number, training_indices, test_indices, validation_indices))

    return folds


def reference_frames(recording, clip_rows):
    """Use retained frames from trials that do not appear in this clip."""
    clip_trials = np.unique(recording.trials[clip_rows])
    retained_trials = recording.trials[recording.target_rows]
    other_trials = ~np.isin(retained_trials, clip_trials)
    return recording.target_rows[other_trials]


def activity_profile(recording, raw_rows, neuron_columns, edges):
    """Average within each trial and bin first, then give each trial equal weight."""
    positions = recording.positions[raw_rows]
    trials = recording.trials[raw_rows]
    bins = np.searchsorted(edges[1:-1], positions, side="right")
    profiles = np.full((len(edges) - 1, len(neuron_columns)), np.nan)

    # An unvisited position stays NaN, leaving a gap in the plotted line.
    for bin_number in range(len(profiles)):
        trial_means = []
        in_bin = bins == bin_number
        for trial in np.unique(trials[in_bin]):
            frames = raw_rows[in_bin & (trials == trial)]
            activity = recording.activity[np.ix_(frames, neuron_columns)]
            trial_means.append(activity.mean(axis=0, dtype=np.float64))
        if trial_means:
            profiles[bin_number] = np.mean(trial_means, axis=0)

    return profiles


def save_development_ranking(ranking, path):
    """Save every setup, its score and the per-recording medians as JSON."""
    records = []
    for rank, row in enumerate(ranking, start=1):
        record = {**row, "rank": rank, "setup": asdict(row["setup"])}
        records.append(record)

    Path(path).write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


def load_development_ranking(path):
    """Restore the saved order and rebuild Setup objects for the plotting functions."""
    ranking = json.loads(Path(path).read_text())
    for row in ranking:
        setup_values = row["setup"]
        setup_values["history"] = tuple(setup_values["history"])
        row["setup"] = Setup(**setup_values)

    return ranking
