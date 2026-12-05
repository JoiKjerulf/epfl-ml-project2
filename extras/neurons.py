"""Inspect a few neurons by comparing observed activity with fitted position weights."""

import matplotlib.pyplot as plt
import numpy as np

from main.data import activity_profile
from main.helpers import select_folds


def centered_weights(result, centers, neuron_count):
    # Softmax ignores a contribution shared by all bins. Remove it per input.
    weights = result.model.weight.detach().numpy().astype(np.float64)
    weights -= weights.mean(axis=0, keepdims=True)
    model_centers = (result.edges[:-1] + result.edges[1:]) / 2

    # Each fold learns its own bin edges. Align the curves by physical position
    # before averaging. Beyond an end centre, np.interp uses the nearest end value.
    aligned = np.empty((len(centers), weights.shape[1]))
    for feature in range(weights.shape[1]):
        aligned[:, feature] = np.interp(centers, model_centers, weights[:, feature])
    return aligned.reshape(len(centers), 1 + len(result.setup.history), neuron_count)


def neuron_profiles(
    recording, results, setup, fold=None, *, neuron_ids=None, count=4,
    position_range=None, profile_bins=None,
):
    """Inspect all five folds by default, or specify a single fold.

    Activity bins follow setup.bins unless profile_bins is explicitly supplied.
    Use the same loaded recording that supplied the training inputs. Neuron IDs
    can be chosen manually. Otherwise ranking uses absolute weights, averaged
    across the selected models, optionally within position_range.
    """
    fold_numbers = (1, 2, 3, 4, 5) if fold is None else (fold,)
    fits = select_folds(results, recording.name, setup, fold_numbers)
    neuron_count = len(recording.neuron_ids)
    retained_positions = recording.positions[recording.target_rows]

    # A single fold uses its fitted boundaries. The all-fold view spans the full
    # retained track, with the number of bins requested by the setup.
    bin_count = setup.bins if profile_bins is None else profile_bins
    lower, upper = retained_positions.min(), retained_positions.max()
    if fold is not None:
        lower, upper = fits[0].edges[[0, -1]]
    display_edges = np.linspace(lower, upper, bin_count + 1)
    centers = (display_edges[:-1] + display_edges[1:]) / 2

    fold_weights = np.stack([centered_weights(fit, centers, neuron_count) for fit in fits])
    weights = fold_weights.mean(axis=0)

    # Ranking uses the selected models' coefficients. A position range lets us ask
    # which neurons have the strongest positive or negative weights in that region.
    ranked_bins = np.ones(bin_count, dtype=bool)
    if position_range is not None:
        lower, upper = position_range
        ranked_bins = (centers >= lower) & (centers <= upper)
        if not ranked_bins.any():
            raise ValueError("The position range must contain at least one model bin centre.")

    if neuron_ids is None:
        if count < 1:
            raise ValueError("Choose at least one neuron.")
        mean_magnitude = np.abs(fold_weights).mean(axis=0)
        strength = mean_magnitude[ranked_bins].max(axis=(0, 1))
        columns = np.argsort(-strength, kind="stable")[:count]
        selection = f"{len(columns)} neurons with largest mean absolute weights"
    else:
        columns = np.array([recording.neuron_ids.index(str(neuron_id)) for neuron_id in neuron_ids])
        if len(columns) == 0:
            raise ValueError("Choose at least one neuron ID.")
        selection = "Manually selected neurons"

    # Across all folds, every retained trial contributes once to the activity
    # profile. Pooling overlapping training sets would count the same trials again.
    if fold is None:
        profile_rows = [recording.target_rows]
        profile_names = ["All trials"]
    else:
        fit = fits[0]
        profile_rows = [fit.training_rows, fit.raw_rows]
        profile_names = ["Training", "Test"]

    profiles = [activity_profile(recording, rows, columns, display_edges) for rows in profile_rows]
    trial_counts = [len(np.unique(recording.trials[rows])) for rows in profile_rows]

    figure, axes = plt.subplots(
        len(columns), 2, squeeze=False, sharex=True,
        figsize=(11, 1.9 * len(columns) + 1.5), layout="constrained",
    )
    input_labels = ["Current activity"] + [f"{seconds:g} s average" for seconds in setup.history]
    # A shared weight scale allows the magnitude of effects to be compared across neurons.
    weight_limit = np.abs(fold_weights[:, :, :, columns]).max() or 1.0

    for row, column in enumerate(columns):
        activity_axis, weight_axis = axes[row]
        neuron_id = recording.neuron_ids[column]
        for profile, name, trial_count in zip(profiles, profile_names, trial_counts):
            activity_axis.plot(centers, profile[:, row], label=f"{name} ({trial_count} trials)")
        activity_axis.set_ylabel(f"Neuron {neuron_id}\nMean activity")

        for group, label in enumerate(input_labels):
            line, = weight_axis.plot(centers, weights[:, group, column], label=label)
            if fold is None:
                # Show variation between fitted models without adding five lines.
                values = fold_weights[:, :, group, column]
                weight_axis.fill_between(
                    centers, values.min(axis=0), values.max(axis=0),
                    color=line.get_color(), alpha=0.15,
                )
        weight_axis.axhline(0, color="gray", linewidth=0.8)
        weight_axis.set_ylabel("Relative score change")
        weight_axis.set_ylim(-1.05 * weight_limit, 1.05 * weight_limit)

        # Show the whole track, and highlight the region used for ranking.
        for axis in (activity_axis, weight_axis):
            axis.set_xlim(display_edges[0], display_edges[-1])
            axis.grid(axis="y", alpha=0.2)
            if position_range is not None:
                axis.axvspan(*position_range, color="gray", alpha=0.12)

    axes[0, 0].set_title("Where this neuron was active")
    weight_title = "How its inputs affect the model's bin scores"
    if fold is None:
        weight_title = "Mean weights across folds (band shows fold range)"
    axes[0, 1].set_title(weight_title)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8, ncols=2)
    figure.supxlabel("Position along the track (cm)")
    scope = "all five folds" if fold is None else f"fold {fold}"
    figure.suptitle(
        f"{recording.name} · {scope} · {setup.label()}\n"
        f"{selection} · model trained on {fits[0].training_samples.lower()}",
        fontsize=11,
    )
    return figure


def neuron_activity_map(
    recording, setup, *, sections=12, neurons_per_section=2, neuron_ids=None,
):
    """Show track coverage and compare selected neurons on shared and individual scales."""
    if sections < 1 or neurons_per_section < 1:
        raise ValueError("Choose positive section and neuron counts.")

    positions = recording.positions[recording.target_rows]
    edges = np.linspace(positions.min(), positions.max(), setup.bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    columns = np.arange(len(recording.neuron_ids))
    profiles = activity_profile(recording, recording.target_rows, columns, edges)

    # Find where each neuron has its largest mean activity. Flat or entirely
    # nonpositive profiles have no positive position preference to display.
    peaks = np.nanmax(profiles, axis=0)
    peak_bins = np.nanargmax(profiles, axis=0)
    varying = (peaks > 0) & (np.nanmax(profiles, axis=0) > np.nanmin(profiles, axis=0))
    peak_positions = centers[peak_bins]
    section_edges = np.linspace(edges[0], edges[-1], sections + 1)

    if neuron_ids is None:
        # Choose a few strong examples from each part of the track, so a single
        # region with large amplitudes cannot occupy the entire display.
        peak_sections = np.searchsorted(section_edges[1:-1], peak_positions, side="right")
        chosen = []
        for section in range(sections):
            candidates = np.flatnonzero(varying & (peak_sections == section))
            strongest = candidates[np.argsort(-peaks[candidates], kind="stable")]
            chosen.extend(strongest[:neurons_per_section])
        chosen = np.asarray(chosen, dtype=int)
        selection = f"Up to {neurons_per_section} strongest peaks per track section"
    else:
        chosen = np.array([recording.neuron_ids.index(str(neuron_id)) for neuron_id in neuron_ids])
        selection = "Manually selected neurons"

    if len(chosen) == 0:
        raise ValueError("No neurons with positive, nonconstant activity profiles were selected.")

    # Keep exactly the same rows and order in both heatmaps.
    chosen = chosen[np.argsort(peak_positions[chosen], kind="stable")]
    displayed = profiles[:, chosen].T
    relative = np.divide(
        displayed, peaks[chosen, None],
        out=np.zeros_like(displayed), where=peaks[chosen, None] > 0,
    )
    relative[~np.isfinite(displayed)] = np.nan
    labels = [recording.neuron_ids[column] for column in chosen]

    figure = plt.figure(figsize=(12, 3.5 + len(chosen) * 0.25), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=[1, max(2, len(chosen) * 0.28)])
    coverage = figure.add_subplot(grid[0, :])
    shared_axis = figure.add_subplot(grid[1, 0])
    relative_axis = figure.add_subplot(grid[1, 1], sharey=shared_axis)

    # The histogram uses all varying neurons. Selection for the heatmaps is
    # deliberately balanced across sections, so its rows alone cannot show density.
    coverage.hist(peak_positions[varying], bins=section_edges, color="steelblue", edgecolor="white")
    coverage.set(
        xlim=(edges[0], edges[-1]), ylabel="Neurons",
        title=f"Location of the largest mean activity · all {varying.sum()} varying neurons",
    )
    coverage.grid(axis="y", alpha=0.2)

    color_map = plt.get_cmap("magma").copy()
    color_map.set_bad("lightgray")
    extent = [edges[0], edges[-1], len(chosen) - 0.5, -0.5]
    shared_image = shared_axis.imshow(
        displayed, aspect="auto", extent=extent, interpolation="nearest",
        cmap=color_map, vmin=min(0, np.nanmin(displayed)), vmax=np.nanmax(displayed) or 1.0,
    )
    relative_image = relative_axis.imshow(
        relative, aspect="auto", extent=extent, interpolation="nearest",
        cmap=color_map, vmin=0, vmax=1,
    )
    shared_axis.set_title("Compare activity between neurons")
    relative_axis.set_title("See where each neuron is most active")
    shared_axis.set_ylabel("Neuron ID · ordered by peak position")
    shared_axis.set_yticks(np.arange(len(chosen)), labels)
    relative_axis.tick_params(labelleft=False)
    figure.colorbar(shared_image, ax=shared_axis, label="Mean loaded activity")
    figure.colorbar(relative_image, ax=relative_axis, label="Fraction of this neuron's peak")

    figure.supxlabel("Position along the track (cm)")
    figure.suptitle(
        f"{recording.name} · {setup.bins} position bins · all retained trials\n"
        f"{len(chosen)} of {len(recording.neuron_ids)} neurons shown · {selection}",
        fontsize=11,
    )
    return figure
