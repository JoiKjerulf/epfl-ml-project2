"""Prepare a short interval for an interactive, self-contained notebook viewer."""

import base64
import html
import json
from pathlib import Path

from IPython.display import HTML
import matplotlib
import numpy as np

from main.data import activity_profile, reference_frames


def encode_array(values):
    # Browser Float32Arrays read this compact binary representation directly.
    values = np.ascontiguousarray(values, dtype="<f4")
    return base64.b64encode(values.tobytes()).decode("ascii")


def viewer_data(recording, setup, time_range, sample_hz, smoothing_seconds, neuron_ids):
    elapsed = recording.times - recording.times[0]
    start, stop = time_range
    if not 0 <= start < stop <= elapsed[-1]:
        raise ValueError("Choose a time range within the recording, in seconds from its first frame.")
    if sample_hz <= 0 or smoothing_seconds <= 0:
        raise ValueError("Sampling frequency and averaging duration must be positive.")

    times = np.arange(start, stop, 1 / sample_hz)
    ends = np.searchsorted(elapsed, times, side="right") - 1
    valid = times - elapsed[ends] <= 1.5 * np.median(np.diff(elapsed))
    if not valid.any():
        raise ValueError("This interval contains an imaging gap. Choose an interval with recorded frames.")

    # Restart averages at acquisition gaps. Each value uses all available raw
    # frames inside its trailing window, including frames excluded as model targets.
    segment_starts = np.zeros(len(elapsed), dtype=int)
    segment_starts[recording.segment_edges[:-1]] = recording.segment_edges[:-1]
    segment_starts = np.maximum.accumulate(segment_starts)
    starts = np.searchsorted(elapsed, elapsed[ends] - smoothing_seconds, side="left")
    starts = np.maximum(starts, segment_starts[ends])
    neuron_count = len(recording.neuron_ids)
    activity = np.empty((len(times), neuron_count), dtype=np.float32)

    # Calculate sums only over the requested interval and a small amount of history.
    # A few columns at a time keep temporary memory bounded for large recordings.
    first_row = starts.min()
    last_row = ends.max() + 1
    for first_column in range(0, neuron_count, 64):
        columns = slice(first_column, first_column + 64)
        values = recording.activity[first_row:last_row, columns]
        sums = np.zeros((len(values) + 1, values.shape[1]), dtype=np.float64)
        np.cumsum(values, axis=0, dtype=np.float64, out=sums[1:])
        activity[:, columns] = (
            (sums[ends - first_row + 1] - sums[starts - first_row])
            / (ends - starts + 1)[:, None]
        )
    activity[~valid] = np.nan

    # Reference curves describe other trials whenever the interval leaves some
    # available. A full-recording view uses all retained trials as its reference.
    clip_rows = np.flatnonzero((elapsed >= start) & (elapsed <= stop))
    reference_rows = reference_frames(recording, clip_rows)
    reference_name = "Other trials"
    if len(reference_rows) == 0:
        reference_rows = recording.target_rows
        reference_name = "All retained trials"
    edges = np.linspace(recording.positions.min(), recording.positions.max(), setup.bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    profiles = activity_profile(recording, reference_rows, np.arange(neuron_count), edges)
    profile_peaks = np.nanmax(profiles, axis=0)
    peak_positions = centers[np.nanargmax(profiles, axis=0)]
    activity_peaks = np.nanmax(activity, axis=0)

    if neuron_ids is None:
        # Start with strong examples from four parts of the track.
        chosen = []
        for region in np.array_split(np.arange(setup.bins), min(4, setup.bins)):
            candidates = np.flatnonzero(
                (peak_positions >= centers[region[0]]) & (peak_positions <= centers[region[-1]])
            )
            if len(candidates):
                chosen.append(int(candidates[np.argmax(profile_peaks[candidates])]))
    else:
        chosen = [recording.neuron_ids.index(str(neuron_id)) for neuron_id in neuron_ids]
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) > 6:
        raise ValueError("Choose up to six neurons for the detailed view.")

    positions = recording.positions[ends].astype(np.float32)
    trials = recording.trials[ends].astype(np.float32)
    positions[~valid] = np.nan
    trials[~valid] = np.nan
    colors = matplotlib.colormaps["magma"](np.linspace(0, 1, 256))[:, :3]
    return {
        "name": recording.name, "ids": list(recording.neuron_ids),
        "samples": len(times), "neurons": neuron_count, "bins": setup.bins,
        "start": float(start), "stop": float(stop), "sampleHz": sample_hz,
        "smoothing": smoothing_seconds, "referenceName": reference_name,
        "trackStart": float(edges[0]), "trackEnd": float(edges[-1]),
        "activity": encode_array(activity), "profiles": encode_array(profiles),
        "positions": encode_array(positions), "trials": encode_array(trials),
        "activityPeaks": encode_array(activity_peaks), "profilePeaks": encode_array(profile_peaks),
        "peakPositions": encode_array(peak_positions), "selected": chosen,
        "colors": np.rint(colors * 255).astype(int).tolist(),
    }


def activity_viewer(
    recording, setup, *, time_range=(0, 60), neuron_ids=None,
    sample_hz=10, smoothing_seconds=0.25,
):
    """Return an interactive notebook display containing every neuron in this interval.

    Choose a short time_range to keep the notebook output small. The browser holds
    all neuron activity for that interval, so selection and playback are immediate.
    """
    data = viewer_data(recording, setup, time_range, sample_hz, smoothing_seconds, neuron_ids)
    template = Path(__file__).with_name("viewer.html").read_text()
    source = template.replace("__VIEWER_DATA__", json.dumps(data).replace("</", "<\\/"))
    return HTML(
        '<div><iframe title="Neural activity viewer" sandbox="allow-scripts" '
        'style="width:100%;height:1160px;border:0;border-radius:8px" '
        f'srcdoc="{html.escape(source, quote=True)}"></iframe></div>'
    )
