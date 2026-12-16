"""Plot saved results. Each call selects its recording, setup and folds explicitly."""

from dataclasses import replace
from math import ceil

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, PowerNorm
from matplotlib.lines import Line2D
import numpy as np

from main.helpers import select_folds
from main.recordings import development_recordings
from main.data import build_features, load_recording

def sample_description(results):
    # Keep the observation type visible, since averaging changes what one error measures.
    descriptions = {(result.training_samples, result.test_samples) for result in results}
    if len(descriptions) != 1:
        raise ValueError("Plot one training method and one test observation type at a time.")
    training, testing = descriptions.pop()
    return f"Training on {training.lower()} · testing on {testing.lower()}"


def confusion_counts(results, edges):
    size = len(edges) - 1
    counts = np.zeros((size, size), dtype=int)

    # Rebin physical positions using display edges shared by every selected fold.
    for result in results:
        measured = np.searchsorted(edges[1:-1], result.measured, side="right")
        predicted = np.searchsorted(edges[1:-1], result.predicted, side="right")
        # Each frame adds one count, even when many frames hit the same cell.
        np.add.at(counts, (measured, predicted), 1)
    return counts


def draw_confusion(axis, results, edges, normalize):
    counts = confusion_counts(results, edges)
    values = counts

    # Divide by the number of frames measured in each row. Empty rows stay zero.
    if normalize:
        totals = counts.sum(axis=1, keepdims=True)
        values = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)

    # A normalized cell is a proportion between zero and one. Raw counts use
    # their observed maximum so the color scale covers this panel's frame counts.
    maximum = 1 if normalize else max(1, counts.max())
    return axis.imshow(
        values, origin="lower", extent=[edges[0], edges[-1], edges[0], edges[-1]],
        cmap="magma", vmin=0, vmax=maximum, interpolation="nearest",
    )


def confusion_grid(results, recording, setups, folds=(1, 2, 3, 4, 5), normalize=True):
    chosen = [select_folds(results, recording, setup, folds) for setup in setups]
    description = sample_description([result for fits in chosen for result in fits])

    # Use all retained test positions to set the display range, even when the plot
    # shows just one fold. This keeps its physical position scale consistent.
    full_recording = [result for result in results if result.recording == recording]
    lower = min(result.measured.min() for result in full_recording)
    upper = max(result.measured.max() for result in full_recording)

    # Lay out panels in the same order as the supplied setups.
    columns = min(4, len(setups))
    rows = ceil(len(setups) / columns)
    figure, axes = plt.subplots(
        rows, columns, squeeze=False, figsize=(3.8 * columns, 3.3 * rows), layout="constrained",
    )

    # axes.flat lets the same loop fill a single row or a grid of subplot rows.
    for axis, setup, fits in zip(axes.flat, setups, chosen):
        edges = np.linspace(lower, upper, setup.bins + 1)
        image = draw_confusion(axis, fits, edges, normalize)
        axis.set_title(setup.label(), fontsize=9)
        if not normalize:
            figure.colorbar(image, ax=axis, label="Test examples")

    # Hide unused cells when the number of setups does not fill the final row.
    for axis in list(axes.flat)[len(setups):]:
        axis.set_visible(False)

    # Proportions share one scale. Raw counts get their own scale in each panel.
    if normalize:
        figure.colorbar(
            image, ax=axes, label="Share of test examples\nin each measured bin", shrink=0.7,
        )

    figure.supxlabel("Estimated position (cm)")
    figure.supylabel("Measured position (cm)")
    figure.suptitle(f"{recording} · test folds {list(folds)} · MAP\n{description}", fontsize=11)
    return figure


def confusion_matrix(results, recording, setup, folds=(1, 2, 3, 4, 5), normalize=True):
    """Plot one setup's test predictions, pooled across the requested folds."""
    folds = tuple(folds)
    fits = select_folds(results, recording, setup, folds)

    # Use the full recording's position range even when showing one fold.
    recording_fits = [fit for fit in results if fit.recording == recording]
    lower = min(fit.measured.min() for fit in recording_fits)
    upper = max(fit.measured.max() for fit in recording_fits)
    edges = np.linspace(lower, upper, setup.bins + 1)

    if set(folds) == {1, 2, 3, 4, 5}:
        fold_label = "all folds"
    elif len(folds) == 1:
        fold_label = f"fold {folds[0]}"
    else:
        fold_label = "folds " + ", ".join(str(number) for number in folds)

    history = "Current only"
    if setup.history:
        history = " + ".join(f"{seconds:g} s" for seconds in setup.history)

    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    heatmap = draw_confusion(axis, fits, edges, normalize)
    axis.set(
        xlabel="Estimated position (cm)",
        ylabel="Measured position (cm)",
        title=(
            f"{recording}\n"
            f"Measured vs. estimated bins ({fold_label})\n"
            f"{setup.bins} bins · {history}\n"
            f"Weight decay {setup.weight_decay:g} · Spatial strength {setup.spatial_strength:g}"
        ),
    )

    label = "Share of test frames in each row" if normalize else "Number of test frames"
    figure.colorbar(heatmap, ax=axis, label=label)
    return figure


def trial_error_percentages(fit, threshold_cm):
    """Return the large-error percentage for each trial in its recorded order."""
    labels, first_frames = np.unique(fit.trials, return_index=True)
    trial_ids = labels[np.argsort(first_frames)]
    errors = fit.errors
    percentages = [
        100 * np.mean(errors[fit.trials == trial] > threshold_cm)
        for trial in trial_ids
    ]
    return trial_ids, percentages


def plot_trial_errors(results, recording, setup, threshold_cm=50, recording_name = None):
    """Show how often the absolute position error exceeds a threshold in each test trial."""
    fits = select_folds(results, recording, setup, (1, 2, 3, 4, 5))
    trial_ids = []
    error_percentages = []
    fold_ranges = []

    # The folds are consecutive blocks of trials. Within a fit, the test
    # frames are already in time order, so first appearances order the trials.
    for fit in sorted(fits, key=lambda fit: fit.fold):
        first_trial = len(trial_ids) + 1
        labels, percentages = trial_error_percentages(fit, threshold_cm)
        trial_ids.extend(labels)
        error_percentages.extend(percentages)

        fold_ranges.append((fit.fold, first_trial, len(trial_ids)))

    # Give every trial equal space on the axis, even if some trial IDs were skipped.
    trial_numbers = np.arange(1, len(trial_ids) + 1)
    figure, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    for fold, first_trial, last_trial in fold_ranges:
        if first_trial > 1:
            axis.axvline(first_trial - 0.5, color="0.75", linewidth=1)
        center = (first_trial + last_trial) / 2
        axis.text(center, 1.02, f"Fold {fold}", transform=axis.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=9, color="0.3")

    axis.scatter(trial_numbers, error_percentages, s=15, color="#256e9b", clip_on=False, zorder=3)
    tick_step = max(1, ceil(len(trial_ids) / 12))
    axis.set_xticks(trial_numbers[::tick_step], [f"{trial:g}" for trial in trial_ids[::tick_step]])
    axis.set_yticks(np.arange(0, 101, 20))
    axis.set(
        xlim=(0.5, len(trial_ids) + 0.5), ylim=(0, 100),
        xlabel="Trial ID",
        ylabel=f"Test frames with error > {threshold_cm:g} cm (%)",
    )
    if recording_name:
        axis.set_title(f"{recording_name} · {setup.label()}", fontsize=10, pad=28)
    else:
        axis.set_title(f"{recording} · {setup.label()}", fontsize=10, pad=28)
    axis.grid(axis="y", alpha=0.25)
    return figure


def _recordings_for_mice(results, setup, mouse_groups):
    """Find the recordings for each requested mouse and setup."""
    if not mouse_groups or any(not mice for mice in mouse_groups.values()):
        raise ValueError("Supply at least one mouse per group.")
    mouse_ids = [mouse for mice in mouse_groups.values() for mouse in mice]
    if len(set(mouse_ids)) != len(mouse_ids):
        raise ValueError("List each mouse only once.")

    recordings_by_mouse = {mouse_id: set() for mouse_id in mouse_ids}
    for fit in results:
        mouse_id = fit.recording.split("_", 1)[0]
        if fit.setup == setup and mouse_id in recordings_by_mouse:
            recordings_by_mouse[mouse_id].add(fit.recording)

    for mouse_id, recordings in recordings_by_mouse.items():
        if not recordings:
            raise ValueError(f"No results for {mouse_id} with this setup.")

    return recordings_by_mouse


def plot_group_trial_errors(
    results, setup, mouse_groups, *, threshold_cm=50, session_blocks=10, spread="mice",
):
    """Compare group medians with mouse lines, a min-to-max band, or trial dots."""
    if spread not in ("mice", "range", "dots"):
        raise ValueError('Choose spread="mice", "range", or "dots".')
    if session_blocks < 1:
        raise ValueError("Choose at least one block per recording.")
    recordings_by_mouse = _recordings_for_mice(results, setup, mouse_groups)

    # First average trial percentages within a block. Then average repeat
    # recordings within a mouse, so each mouse contributes one curve.
    group_profiles = {}
    group_trials = {}
    for group, mice in mouse_groups.items():
        profiles = []
        group_trials[group] = []
        for mouse_id in mice:
            recording_profiles = []
            for recording in sorted(recordings_by_mouse[mouse_id]):
                fits = select_folds(results, recording, setup, (1, 2, 3, 4, 5))
                trial_percentages = []
                for fit in sorted(fits, key=lambda fit: fit.fold):
                    _, percentages = trial_error_percentages(fit, threshold_cm)
                    trial_percentages.extend(percentages)

                if len(trial_percentages) < session_blocks:
                    raise ValueError(f"{recording} has fewer trials than requested blocks.")
                if spread == "dots":
                    group_trials[group].append(trial_percentages)

                blocks = np.array_split(trial_percentages, session_blocks)
                recording_profiles.append([np.mean(block) for block in blocks])

            profiles.append(np.mean(recording_profiles, axis=0))
        group_profiles[group] = profiles

    # Use the midpoint of each block on an axis running from first to last trial.
    progress = (np.arange(session_blocks) + 0.5) * 100 / session_blocks
    figure, axis = plt.subplots(figsize=(7.2, 4), layout="constrained")

    for group, profiles in group_profiles.items():
        median_profile = np.median(profiles, axis=0)
        median_line, = axis.plot(
            progress, median_profile, linewidth=2.5, marker="o", markersize=4,
            label=f"{group} (n={len(profiles)})", zorder=3,
        )
        color = median_line.get_color()

        if spread == "mice":
            for profile in profiles:
                axis.plot(progress, profile, color=color, linewidth=1, alpha=0.25, zorder=2)
        elif spread == "range":
            # The band spans the lowest and highest mouse values in each block.
            lower = np.min(profiles, axis=0)
            upper = np.max(profiles, axis=0)
            axis.fill_between(progress, lower, upper, color=color, alpha=0.18, linewidth=0)
        else:
            # Keep the original trials and align each recording by trial order.
            for trial_percentages in group_trials[group]:
                trial_count = len(trial_percentages)
                trial_progress = (np.arange(trial_count) + 0.5) * 100 / trial_count
                axis.scatter(
                    trial_progress, trial_percentages, s=8, color=color,
                    alpha=0.28, linewidths=0, zorder=2,
                )

    ylabel = f"Test frames with error > {threshold_cm:g} cm (%)"
    if spread != "dots":
        ylabel += "\nMean across trials"
    axis.set(
        xlim=(0, 100), ylim=(0, 100),
        xlabel="Progress through recording (% of trials)",
        ylabel=ylabel,
    )
    axis.set_xticks(np.arange(0, 101, 20))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper left", frameon=False)
    return figure


def plot_mouse_error_rates(results, setup, mouse_groups, *, threshold_cm=50):
    """Plot the percentage of test frames above the error threshold for each mouse."""
    recordings_by_mouse = _recordings_for_mice(results, setup, mouse_groups)
    percentages_by_mouse = {}

    for mouse_id, recordings in recordings_by_mouse.items():
        recording_percentages = []
        for recording in sorted(recordings):
            fits = select_folds(results, recording, setup, (1, 2, 3, 4, 5))
            errors = np.concatenate([fit.errors for fit in fits])
            recording_percentages.append(100 * np.mean(errors > threshold_cm))

        # Give each recording from this mouse equal weight.
        percentages_by_mouse[mouse_id] = np.mean(recording_percentages)

    highest_percentage = max(percentages_by_mouse.values())
    y_limit = min(100, max(5, 1.16 * highest_percentage))

    # Centre the dots and fan out neighbours whose labels would overlap.
    ordered_mice = sorted(percentages_by_mouse, key=lambda mouse_id: percentages_by_mouse[mouse_id])
    ordered_percentages = [percentages_by_mouse[mouse_id] for mouse_id in ordered_mice]
    label_spacing = 0.065 * y_limit
    gaps = np.flatnonzero(np.diff(ordered_percentages) > label_spacing) + 1

    positions_by_mouse = {}
    for nearby_mice in np.split(ordered_mice, gaps):
        offsets = np.arange(len(nearby_mice)) - (len(nearby_mice) - 1) / 2
        positions_by_mouse.update(zip(nearby_mice, offsets))

    figure, axis = plt.subplots(figsize=(4.8, 4.5), layout="constrained")

    for group, mice in mouse_groups.items():
        percentages = [percentages_by_mouse[mouse_id] for mouse_id in mice]
        positions = [positions_by_mouse[mouse_id] for mouse_id in mice]
        axis.scatter(
            positions, percentages, s=45, label=f"{group} (n={len(mice)})",
            zorder=3, clip_on=False,
        )
        for mouse_id, position, percentage in zip(mice, positions, percentages):
            # Put labels below dots near the top of the percentage scale.
            label_offset = -7 if percentage > 95 else 7
            alignment = "top" if percentage > 95 else "bottom"
            axis.annotate(
                mouse_id, (position, percentage), xytext=(0, label_offset),
                textcoords="offset points", ha="center", va=alignment, fontsize=9,
            )

    half_width = max(2.5, max(abs(position) for position in positions_by_mouse.values()) + 0.7)
    axis.set(
        xlim=(-half_width, half_width), ylim=(0, y_limit), xticks=[],
        ylabel=f"Test frames with error > {threshold_cm:g} cm (%)",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1),
        ncols=min(2, len(mouse_groups)), frameon=False, borderaxespad=0,
    )
    return figure


def plot_trial_error_heatmap(results, setup, mouse_groups, *, threshold_cm=50):
    """Show consecutive test trials in one heatmap row per recording."""
    recordings_by_mouse = _recordings_for_mice(results, setup, mouse_groups)
    row_labels = []
    rows = []
    group_rows = []

    for group, mice in mouse_groups.items():
        first_row = len(rows)
        for mouse_id in mice:
            recordings = sorted(recordings_by_mouse[mouse_id])
            for session, recording in enumerate(recordings, start=1):
                fits = select_folds(results, recording, setup, (1, 2, 3, 4, 5))
                trial_percentages = []
                for fit in sorted(fits, key=lambda fit: fit.fold):
                    _, percentages = trial_error_percentages(fit, threshold_cm)
                    trial_percentages.extend(percentages)

                label = f"{mouse_id} ({session})" if len(recordings) > 1 else mouse_id
                row_labels.append(label)
                rows.append(trial_percentages)

        group_rows.append((group, first_row, len(rows) - 1))

    figure, axis = plt.subplots(
        figsize=(9, max(3, 1.45 + 0.31 * len(rows))), layout="constrained",
    )
    for row, percentages in enumerate(rows):
        # Each tile spans one trial. Each recording spans 0–100% of its own trials.
        progress_edges = np.linspace(0, 100, len(percentages) + 1)
        heatmap = axis.pcolormesh(
            progress_edges, [row - 0.5, row + 0.5], [percentages],
            cmap="Blues", vmin=0, vmax=100,
        )
    axis.hlines(np.arange(1, len(rows)) - 0.5, 0, 100, color="white", linewidth=0.8)

    for group, first_row, last_row in group_rows:
        if first_row > 0:
            axis.axhline(first_row - 0.5, color="0.35", linewidth=0.9)
        axis.annotate(
            group, (0, (first_row + last_row) / 2),
            xycoords=axis.get_yaxis_transform(), xytext=(-69, 0), textcoords="offset points",
            ha="right", va="center",
        )

    axis.set_yticks(range(len(rows)), row_labels)
    axis.set(
        xlim=(0, 100), ylim=(len(rows) - 0.5, -0.5),
        xlabel="Progress through recording (% of trials)",
    )
    axis.tick_params(axis="y", length=0)
    figure.colorbar(
        heatmap, ax=axis, ticks=np.arange(0, 101, 20),
        label=f"Test frames with error > {threshold_cm:g} cm (%)",
    )
    return figure


def setup_table(results, recording, setups):
    """Summarize absolute error across all test examples for each exact setup."""
    rows = []
    for setup in setups:
        fits = select_folds(results, recording, setup, (1, 2, 3, 4, 5))
        # Pool example errors before calculating statistics. Folds with more examples
        # contribute more to this table.
        errors = np.concatenate([result.errors for result in fits])
        rows.append([
            setup.bins, str(setup.history), setup.weight_decay, len(errors),
            f"{np.mean(errors):.2f}", f"{np.median(errors):.2f}",
            f"{np.std(errors):.2f}", f"{np.percentile(errors, 95):.2f}",
        ])

    # The figure contains a table, so the usual plot axes are unnecessary.
    figure, axis = plt.subplots(figsize=(10, max(2, 0.4 * len(rows) + 1.1)), layout="constrained")
    axis.axis("off")
    table = axis.table(
        cellText=rows, colLabels=["Bins", "History (s)", "Weight decay", "Test examples",
                                 "Mean (cm)", "Median (cm)", "SD (cm)", "95th percentile (cm)"],
        loc="center", cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    selected = [result for result in results if result.recording == recording and result.setup in setups]
    axis.set_title(f"{recording} · absolute error across test examples\n{sample_description(selected)}")
    return figure


def annotate_errors(axis, image, errors, *, brightness_cutoff=0.52):
    """Write error values in a colour that stays legible on each cell."""
    for (row, column), error in np.ndenumerate(errors):
        red, green, blue, _ = image.cmap(image.norm(error))
        brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        color = "white" if brightness < brightness_cutoff else "black"
        axis.text(column, row, f"{error:.2f}", ha="center", va="center", color=color)


def plot_development_ranking(ranking):
    """Plot each ranked setup's pooled test median for each development recording."""
    if not ranking:
        raise ValueError("Supply at least one ranked setup to plot.")

    errors = np.array([[row[name] for name in development_recordings] for row in ranking])
    setups = [row["setup"] for row in ranking]
    settings = {
        (setup.bins, setup.weight_decay, setup.learning_rate, setup.spatial_strength)
        for setup in setups
    }

    # In a history sweep, put the shared settings above the plot so the row
    # labels can show just the part that changes.
    title = "Combined test error medians"
    row_heading = "Setup"
    if len(settings) == 1:
        bins, decay, rate, strength = next(iter(settings))
        shared = [f"{bins} bins", f"weight decay {decay:g}"]
        if rate is not None:
            shared.append(f"learning rate {rate:g}")
        if strength is not None:
            shared.append(f"spatial strength {strength:g}")
        title += "\n" + " · ".join(shared)
        row_heading = "History windows"
        row_labels = [
            " + ".join(f"{seconds:g} s" for seconds in setup.history) or "Current only"
            for setup in setups
        ]
    else:
        row_labels = [setup.label().replace(" · learning rate", "\nlearning rate") for setup in setups]

    figure, axis = plt.subplots(figsize=(10, max(3, 1.7 + 0.45 * len(setups))), layout="constrained")
    # Give the lower errors more colour resolution when a setup has a large error.
    scale = PowerNorm(gamma=0.5, vmin=0, vmax=max(1, errors.max()))
    image = axis.imshow(errors, cmap="viridis", norm=scale, aspect="auto", interpolation="nearest")
    annotate_errors(axis, image, errors)

    recording_labels = [name.replace("_", "\n", 1) for name in development_recordings]
    axis.set_xticks(np.arange(len(recording_labels)), recording_labels, fontsize=9)
    axis.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=9)
    axis.set_ylabel(row_heading)
    axis.set_title(title, pad=12)
    axis.set_xticks(np.arange(len(recording_labels) + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(row_labels) + 1) - 0.5, minor=True)
    axis.grid(which="minor", color="white", linewidth=0.8)
    axis.tick_params(which="both", length=0, pad=6)
    figure.colorbar(image, ax=axis, label="Median absolute test error (cm)")
    return figure



# yoooo



def plot_paired_changes(ranking, parameter, *, ax=None, panel_label=None):
    """Plot matched changes from the winning value of one hyperparameter."""
    titles = {
        "history": "History windows",
        "weight_decay": "Weight decay",
        "learning_rate": "Learning rate",
        "spatial_strength": "Spatial strength",
    }
    if parameter not in titles:
        raise ValueError(f"Choose a parameter from {tuple(titles)}.")
    if not ranking:
        raise ValueError("Supply the full development ranking.")

    reference_value = getattr(ranking[0]["setup"], parameter)
    scores = {row["setup"]: row["development_score_cm"] for row in ranking}

    changes_by_value = {}
    for setup, score in scores.items():
        value = getattr(setup, parameter)
        if value == reference_value:
            continue

        # Find the setup with the reference value and the same other settings.
        reference_setup = replace(setup, **{parameter: reference_value})
        if reference_setup in scores:
            change = score - scores[reference_setup]
            changes_by_value.setdefault(value, []).append(change)

    if not changes_by_value:
        raise ValueError(f"No matched comparisons for {parameter}.")

    def label(value):
        if parameter == "history":
            if not value:
                return "Current only"
            return " + ".join(f"{seconds:g}" for seconds in value) + " s"
        return "Run default" if value is None else f"{value:g}"

    if parameter == "history":
        values = sorted(changes_by_value, key=lambda windows: (len(windows), windows))
    else:
        values = sorted(changes_by_value, key=lambda value: (value is None, value))

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")

    lower_error = "C0"
    higher_error = "C1"
    no_change = "#8b9499"
    median_color = "#20343f"

    # Offset the points vertically so overlapping changes are easier to see.
    random = np.random.default_rng(0)
    tick_labels = []
    for row, value in enumerate(values):
        changes = np.array(changes_by_value[value])
        median_change = np.median(changes)
        offsets = random.uniform(-0.18, 0.18, len(changes))

        colors = np.full(len(changes), no_change)
        colors[changes < 0] = lower_error
        colors[changes > 0] = higher_error

        ax.scatter(changes, row + offsets, s=18, alpha=0.5, c=colors)
        ax.scatter(median_change, row, marker="D", s=44, color=median_color, zorder=3)

        # Keep the numbers aligned in a column just to the right of the axes.
        ax.text(
            1.02, row, f"{median_change:+.2f}",
            transform=ax.get_yaxis_transform(), va="center", color=median_color,
        )
        tick_labels.append(f"{label(value)}  (n={len(changes)})")

    ax.axvline(0, color="0.4", linestyle="--", linewidth=1, zorder=1)
    ax.set_yticks(range(len(values)), tick_labels)
    ax.set_ylim(len(values) - 0.5, -0.5)

    if panel_label is None:
        ax.text(
            1.02, 1.02, "Median (cm)",
            transform=ax.transAxes, va="bottom", color=median_color,
        )
        ax.set_title(f"{titles[parameter]} · reference {label(reference_value)}")
        ax.set_xlabel("Change in development score (cm)")
    else:
        ax.set_title(f"({panel_label}) {titles[parameter]}")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    legend_items = [
        Line2D([], [], marker="o", linestyle="none", color=lower_error, label="Lower error"),
        Line2D([], [], marker="o", linestyle="none", color=higher_error, label="Higher error"),
        Line2D([], [], marker="D", linestyle="none", color=median_color, label="Median change"),
    ]
    ax.legend(
        handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.18),
        ncols=3, frameon=False,
    )

    return ax


def plot_paired_changes_grid(ranking):
    """Draw the four matched comparisons together with one legend and x-axis label."""
    parameters = ("history", "spatial_strength", "learning_rate", "weight_decay")
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8}):
        figure, axes = plt.subplots(2, 2, figsize=(7.2, 4.2), layout="constrained")
        for axis, parameter, letter in zip(axes.flat, parameters, "abcd"):
            plot_paired_changes(ranking, parameter, ax=axis, panel_label=letter)

        panel_legend = axes[0, 0].get_legend()
        labels = [text.get_text() for text in panel_legend.get_texts()]
        figure.legend(
            panel_legend.legend_handles, labels, loc="outside upper center", ncols=3, frameon=False,
        )
        for axis in axes.flat:
            axis.get_legend().remove()

        figure.supxlabel("Change in score (cm)")
    return figure


def recording_overview(results, names, setup, statistic="mean", *, sample="test"):
    """Show one error statistic per recording and fold for training or test frames."""
    if sample not in ("training", "test"):
        raise ValueError("Choose 'training' or 'test' for sample.")

    # Choose which statistic to apply to the frame errors within each fold.
    statistics = {"mean": np.mean, "median": np.median, "std": np.std}
    calculate = statistics[statistic]
    errors = np.empty((len(names), 5))

    # Build one row per recording and one column per test fold.
    for row, name in enumerate(names):
        for column, fold in enumerate(range(1, 6)):
            result, = select_folds(results, name, setup, (fold,))
            frame_errors = result.errors
            if sample == "training":
                frame_errors = result.training_errors
                if frame_errors is None:
                    raise ValueError("Set score_training=True when training to plot training errors.")
            errors[row, column] = calculate(frame_errors)

    figure, axis = plt.subplots(figsize=(9, max(3, len(names) * 0.5)), layout="constrained")
    # Skip the near-white end of Blues while keeping the data scale linear.
    blues = plt.get_cmap("viridis")
    palette = ListedColormap(blues(np.linspace(0, 1, 256)), name="overview_blues")
    image = axis.imshow(errors, cmap=palette, aspect="auto", interpolation="nearest")
    annotate_errors(axis, image, errors, brightness_cutoff=0.43)

    short_names = [name[0:5] for name in names]
    short_names = [
        f"{name} ({short_names[:i + 1].count(name)})" if short_names.count(name) > 1 else name
        for i, name in enumerate(short_names)
        ]
    axis.set_yticks(range(len(short_names)), short_names)
    axis.set_xticks(range(5), [f"Fold {fold}" for fold in range(1, 6)])
    axis.xaxis.tick_top()
    axis.tick_params(which="both", length=0)
    axis.spines[:].set_visible(False)

    # Draw thin dividers along the cell boundaries.
    # axis.set_xticks(np.arange(6) - 0.5, minor=True)
    # axis.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
    # axis.grid(which="minor", color=figure.get_facecolor(), linewidth=0.8)

    figure.suptitle(f"{statistic.capitalize()} absolute error · {sample.capitalize()}", fontsize=14)
    figure.supxlabel(setup.label())

    colorbar = figure.colorbar(image, ax=axis, label="Error (cm)")
    # Label both ends and the intervals between them on the linear scale.
    colorbar.set_ticks(np.linspace(*image.get_clim(), 5))
    return figure



def _neuron_subset_errors(fit, test_inputs, neuron_order, neuron_counts):
    """Score nested subsets, holding all other inputs at their training means."""
    weights = fit.model.weight.detach().cpu().numpy()
    bias = fit.model.bias.detach().cpu().numpy()
    centers = (fit.edges[:-1] + fit.edges[1:]) / 2

    neuron_count = len(neuron_order)
    feature_groups = 1 + len(fit.setup.history)
    group_offsets = np.arange(feature_groups)[:, None] * neuron_count

    # A zero scaled input contributes nothing beyond the model's fitted bias.
    scores = np.broadcast_to(bias, (len(test_inputs), len(bias))).copy()
    errors = np.empty((len(neuron_counts), len(test_inputs)))
    previous_count = 0
    for index, count in enumerate(neuron_counts[:-1]):
        # Add only the newly included neurons, using all history inputs for each.
        added_neurons = neuron_order[previous_count:count]
        columns = (group_offsets + added_neurons).ravel()
        added_weights = weights[:, columns].T
        for first in range(0, len(test_inputs), 2048):
            rows = slice(first, first + 2048)
            scores[rows] += test_inputs[rows, columns] @ added_weights

        estimates = centers[scores.argmax(axis=1)]
        errors[index] = np.abs(estimates - fit.measured)
        previous_count = count

    # The final point uses the saved predictions for the full model.
    errors[-1] = fit.errors
    return errors


def _recording_neuron_curves(
    recording, fits, setup, neuron_percentages, weight_percentages,
):
    """Summarize squared weights and held-out median errors for one recording."""
    fits.sort(key=lambda fit: fit.fold)
    if any(fit.training_samples != "Frames" or fit.test_samples != "Frames" for fit in fits):
        raise ValueError("This plot uses models trained and tested on individual frames.")

    neuron_count = len(recording.neuron_ids)
    if neuron_count < 1:
        raise ValueError("The recording must contain at least one neuron.")
    neuron_positions = np.linspace(0, 100, neuron_count + 1)
    counts = np.ceil(neuron_percentages / 100 * neuron_count).astype(int)
    counts, percentage_columns = np.unique(counts, return_inverse=True)
    features = build_features(recording, setup.history)
    cumulative_shares = []
    fold_errors = []

    for fit in fits:
        # A weight shared by every bin affects each bin score by the same amount.
        weights = fit.model.weight.detach().cpu().numpy().astype(float)
        weights -= weights.mean(axis=0, keepdims=True)
        weights = weights.reshape(setup.bins, 1 + len(setup.history), neuron_count)
        strength = (weights ** 2).sum(axis=(0, 1))
        if strength.sum() == 0:
            raise ValueError(f"Fold {fit.fold} has no weight differences across bins.")

        # Rank within each fold using only the weights fitted on that fold's training data.
        ranked_neurons = np.argsort(-strength, kind="stable")
        cumulative = np.cumsum(strength[ranked_neurons])
        share = np.r_[0, 100 * cumulative / cumulative[-1]]
        cumulative_shares.append(np.interp(weight_percentages, neuron_positions, share))

        # Saved test rows refer to the original recording. Restore their inputs
        # in the same order and scale them using that fold's training statistics.
        test_rows = np.searchsorted(recording.target_rows, fit.raw_rows)
        if (
            np.any(test_rows >= len(features))
            or np.any(recording.target_rows[test_rows] != fit.raw_rows)
        ):
            raise ValueError("Pass the same recording and retained frames used to fit the model.")
        test_inputs = fit.scaler.transform(features[test_rows])
        fold_errors.append(_neuron_subset_errors(fit, test_inputs, ranked_neurons, counts))

    # Pool the held-out frames, giving each frame equal weight in the median.
    errors = np.concatenate(fold_errors, axis=1)
    median_errors = np.median(errors, axis=1)
    weight_curve = np.median(cumulative_shares, axis=0)
    return weight_curve, median_errors[percentage_columns]


def plot_neuron_importance(
    results, setup, data_folder, mouse_groups, *, trim_fraction=0.05,
    neuron_percentages=(1, 2.5, 5, 10, 20, 40, 60, 80),
):
    """Compare cumulative weights and test errors for individual recordings."""
    recordings_by_mouse = _recordings_for_mice(results, setup, mouse_groups)

    neuron_percentages = np.asarray(sorted(set(neuron_percentages) | {100}))
    if not np.all((neuron_percentages > 0) & (neuron_percentages <= 100)):
        raise ValueError("Neuron percentages must be greater than 0 and at most 100.")
    weight_percentages = np.arange(101)
    weights_by_recording = {}
    errors_by_recording = {}

    # Reload one recording at a time to rebuild the test inputs for its saved fits.
    for names in recordings_by_mouse.values():
        for name in sorted(names):
            fits = select_folds(results, name, setup, (1, 2, 3, 4, 5))
            recording = load_recording(data_folder, name, trim_fraction=trim_fraction)
            weights, errors = _recording_neuron_curves(
                recording, fits, setup, neuron_percentages, weight_percentages,
            )
            weights_by_recording[name] = weights
            errors_by_recording[name] = errors
            del recording

    # The 90% reference gives each mouse equal weight, even across repeat recordings.
    mouse_weights = [
        np.mean([weights_by_recording[name] for name in sorted(names)], axis=0)
        for names in recordings_by_mouse.values()
    ]
    median_weights = np.median(mouse_weights, axis=0)

    figure, (weight_axis, error_axis) = plt.subplots(
        1, 2, figsize=(11, 4), sharex=True, layout="constrained",
    )
    group_handles = []
    for group_index, (group, mice) in enumerate(mouse_groups.items()):
        color = f"C{group_index % 10}"
        names = [name for mouse_id in mice for name in sorted(recordings_by_mouse[mouse_id])]
        for name in names:
            weight_axis.plot(
                weight_percentages, weights_by_recording[name], color=color, alpha=0.75, label=name,
            )
            error_axis.plot(
                neuron_percentages, errors_by_recording[name], color=color,
                marker="o", markersize=3, alpha=0.75, label=name,
            )
        group_handles.append(Line2D([], [], color=color, label=group))

    percent_at_90 = np.interp(90, median_weights, weight_percentages)
    reference_line = weight_axis.axhline(
        90, color="0.55", linestyle=":", label=f"90% of weight at {percent_at_90:.1f}% of neurons",
    )
    weight_axis.scatter(percent_at_90, 90, color="tab:blue", s=24, zorder=3)
    weight_axis.set(title="Concentration of learned weights", ylabel="Squared weight retained (%)", ylim=(0, 102))
    weight_axis.legend(handles=[*group_handles, reference_line], loc="lower right", frameon=False)

    error_label = "Median absolute test error (cm)"
    if all(errors.min() > 0 for errors in errors_by_recording.values()):
        # Keep errors of a few centimetres visible when very small subsets perform poorly.
        error_axis.set_yscale("log")
        lower, upper = error_axis.get_ylim()
        ticks = [tick for tick in (0.5, 1, 2, 5, 10, 20, 50, 100, 200) if lower <= tick <= upper]
        if len(ticks) >= 2:
            error_axis.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
        error_label = "Median absolute test error (cm, log scale)"
    error_axis.set(title="Decoding with fewer neurons", ylabel=error_label)
    error_axis.legend(handles=group_handles, frameon=False)

    for axis in (weight_axis, error_axis):
        axis.set(xlim=(0, 100), xlabel="Neurons kept (%)")
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Cumulative weight and neuron usage in decoding")
    # figure.suptitle(f"{len(recordings_by_mouse)} mice · {len(errors_by_recording)} recordings")
    return figure
