"""Animate recorded position and activity using symbolic neuron markers."""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from main.data import activity_profile, build_features, reference_frames


def save_activity_movie(
    recording, output, *, neuron_ids, time_range, playback_speed=2.0,
    fps=10, smoothing_seconds=0.25,
):
    """Save a GIF with position, activity indicators, reference profiles and traces.

    time_range is in seconds since the first raw imaging frame. The movie uses all
    raw frames in that interval. Indicators show a short trailing average, reset
    at imaging gaps. Their brightness is relative to each neuron's peak in the clip.
    """
    start_time, stop_time = time_range
    if stop_time <= start_time or playback_speed <= 0 or fps < 1:
        raise ValueError("Choose an increasing time range, positive speed and positive fps.")
    if smoothing_seconds <= 0:
        raise ValueError("Choose a positive activity averaging window.")

    columns = [recording.neuron_ids.index(str(neuron_id)) for neuron_id in neuron_ids]
    if not columns:
        raise ValueError("Choose at least one neuron.")
    elapsed = recording.times - recording.times[0]
    clip_rows = np.flatnonzero((elapsed >= start_time) & (elapsed <= stop_time))
    if len(clip_rows) < 2:
        raise ValueError("Choose a time range containing at least two imaging frames.")

    # Use the existing causal averaging code on just the displayed neurons.
    # Every raw frame is eligible for display, including reward-zone frames.
    selected = replace(
        recording, activity=recording.activity[:, columns],
        neuron_ids=tuple(str(neuron_id) for neuron_id in neuron_ids),
        target_rows=np.arange(len(elapsed)),
    )
    features = build_features(selected, (smoothing_seconds,))
    activity = features[:, len(columns):]
    peaks = activity[clip_rows].max(axis=0)
    brightness_scales = np.where(peaks > 0, peaks, 1.0)

    # Reference profiles come from trials outside the clip. Each trial has equal
    # weight within a position bin, as in the static neuron activity plots.
    reference_rows = reference_frames(recording, clip_rows)
    if len(reference_rows) == 0:
        raise ValueError("Leave some trials outside the clip to calculate reference profiles.")
    track_start, track_end = recording.positions.min(), recording.positions.max()
    edges = np.linspace(track_start, track_end, 101)
    centers = (edges[:-1] + edges[1:]) / 2
    profiles = activity_profile(recording, reference_rows, columns, edges)
    preferred_positions = centers[np.nanargmax(profiles, axis=0)]

    colors = plt.get_cmap("tab10")(np.arange(len(columns)) % 10)
    figure = plt.figure(figsize=(11.2, 7.2), facecolor="#f7f8fa", layout="constrained")
    grid = figure.add_gridspec(
        len(columns) + 1, 3, width_ratios=[1.1, 3.3, 4.2],
        height_ratios=[1.4] + [1] * len(columns),
    )
    track = figure.add_subplot(grid[0, :])
    track.set(xlim=(track_start, track_end), ylim=(-0.75, 1.3))
    track.set_yticks([])
    track.set_xlabel("Mouse position on the track (cm)", fontsize=10)
    track.plot([track_start, track_end], [0, 0], color="#cbd0d8", linewidth=9, solid_capstyle="round")
    for color, position in zip(colors, preferred_positions):
        track.axvline(position, ymin=0.2, ymax=0.48, color=color, alpha=0.6, linewidth=2)
    mouse, = track.plot([], [], "o", color="#26344a", markersize=13)
    status = track.text(0.01, 0.88, "", transform=track.transAxes, fontsize=12, weight="bold")
    track.text(
        0.99, 0.88, f"{playback_speed:g}× playback", transform=track.transAxes,
        ha="right", fontsize=10,
    )
    track.set_title(f"{recording.name} · recorded position and neural activity", fontsize=14, pad=12)

    indicators = []
    profile_cursors = []
    trace_cursors = []
    traces = []
    trace_axes = []
    activity_limit = max(float(activity[clip_rows].max()) * 1.08, 1e-6)
    profile_limit = max(float(np.nanmax(profiles)) * 1.1, 1e-6)

    for index, (neuron_id, color) in enumerate(zip(neuron_ids, colors)):
        indicator_axis = figure.add_subplot(grid[index + 1, 0])
        indicator_axis.set(xlim=(0, 1), ylim=(0, 1))
        indicator_axis.axis("off")
        indicator_axis.text(0.5, 0.95, f"Neuron {neuron_id}", ha="center", va="top", fontsize=11)
        indicator = indicator_axis.scatter(
            [0.5], [0.47], s=950, color=[color], edgecolor="#bfc5ce", linewidth=1.2,
        )
        indicator_axis.text(
            0.5, 0.02, f"Peak near {preferred_positions[index]:.0f} cm",
            ha="center", va="bottom", fontsize=9,
        )
        indicators.append(indicator)

        profile_axis = figure.add_subplot(grid[index + 1, 1])
        profile_axis.plot(centers, profiles[:, index], color=color, linewidth=1.6)
        profile_axis.set(xlim=(track_start, track_end), ylim=(0, profile_limit))
        profile_axis.set_ylabel("Mean activity", fontsize=8)
        profile_cursor = profile_axis.axvline(track_start, color="#26344a", linewidth=1, alpha=0.65)
        profile_cursors.append(profile_cursor)

        trace_axis = figure.add_subplot(grid[index + 1, 2])
        trace, = trace_axis.plot([], [], color=color, linewidth=1.2)
        trace_cursor = trace_axis.axvline(start_time, color="#26344a", linewidth=1, alpha=0.65)
        trace_axis.set(xlim=(start_time, stop_time), ylim=(0, activity_limit))
        trace_axis.set_ylabel("Activity", fontsize=8)
        trace_axes.append(trace_axis)
        trace_cursors.append(trace_cursor)
        traces.append(trace)

        for axis in (profile_axis, trace_axis):
            axis.grid(axis="y", color="#dce0e6", alpha=0.6)
            axis.tick_params(labelsize=8)
            axis.spines[["top", "right"]].set_visible(False)
        if index == 0:
            profile_axis.set_title("Typical activity by position · other trials", fontsize=10)
            trace_axis.set_title(f"This clip · trailing {smoothing_seconds:g} s mean", fontsize=10)
        if index == len(columns) - 1:
            profile_axis.set_xlabel("Position (cm)", fontsize=9)
            trace_axis.set_xlabel("Seconds since recording began", fontsize=9)

    figure.supxlabel(
        "Symbolic neuron markers · brightness relative to each neuron's clip peak · "
        "trace axes share one activity scale",
        fontsize=9,
    )

    # Insert NaNs in traces at imaging gaps so a line cannot suggest measured
    # activity during a break. The animation also hides the position marker there.
    clip_times = elapsed[clip_rows]
    gap_starts = np.isin(clip_rows, recording.segment_edges[:-1])
    trace_activity = activity[clip_rows].copy()
    trace_activity[gap_starts] = np.nan
    median_interval = np.median(np.diff(recording.times))
    frame_times = np.arange(start_time, stop_time, playback_speed / fps)

    def update(frame_number):
        time = frame_times[frame_number]
        raw_row = np.searchsorted(elapsed, time, side="right") - 1
        has_frame = raw_row >= 0 and time - elapsed[raw_row] <= 1.5 * median_interval
        trial = recording.trials[raw_row]
        position = recording.positions[raw_row]
        status.set_text(f"{time:6.1f} s  ·  trial {trial:g}  ·  position {position:.0f} cm")
        if not has_frame:
            status.set_text(f"{time:6.1f} s  ·  gap in imaging")
        mouse.set_data([position] if has_frame else [], [0] if has_frame else [])

        stop = np.searchsorted(clip_times, time, side="right")
        for index, color in enumerate(colors):
            strength = activity[raw_row, index] / brightness_scales[index] if has_frame else 0
            strength = np.clip(strength, 0, 1)
            # A pale marker means little activity. Its position is a display choice.
            fill = np.array([0.93, 0.94, 0.96]) * (1 - strength) + color[:3] * strength
            indicators[index].set_facecolor([fill])
            profile_cursors[index].set_xdata([position, position])
            profile_cursors[index].set_visible(has_frame)
            traces[index].set_data(clip_times[:stop], trace_activity[:stop, index])
            trace_cursors[index].set_xdata([time, time])
            # Scroll an eight-second window while keeping the timestamp in recording units.
            right = min(stop_time, max(start_time + 8, time + 1))
            trace_axes[index].set_xlim(max(start_time, right - 8), right)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(figure, update, frames=len(frame_times), interval=1000 / fps)
    animation.save(output, writer=PillowWriter(fps=fps))
    plt.close(figure)
    return output
