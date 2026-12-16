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
        activity_axis.set_ylabel(f"Neuron {neuron_id}")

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

    axes[0, 0].set_title("Mean neuron activity")
    weight_title = "How the inputs affect the model's bin scores"
    if fold is None:
        weight_title = "Mean weights across folds (band shows fold range)"
    axes[0, 1].set_title(weight_title)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8, ncols=2)
    figure.supxlabel("Position along the track (cm)")
    scope = "all five folds" if fold is None else f"fold {fold}"
    figure.suptitle(
        f"{recording.name} · {scope} · {setup.label()}",
        # f"{selection} · model trained on {fits[0].training_samples.lower()}",
        fontsize=11,
    )
    figure.suptitle(
        f"{recording.name[0:5]} (2) · {scope} · {setup.label()}",
        # f"{selection} · model trained on {fits[0].training_samples.lower()}",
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




# Crazy plot


import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc

from main.helpers import select_folds


def average_bin_weights(fits):
    """Average the fitted weights at matching positions along the track."""
    fold_centres = [(fit.edges[:-1] + fit.edges[1:]) / 2 for fit in fits]

    # The bins can differ slightly between folds. Make a shared grid
    # within the range covered by every fold.
    lower = max(centres[0] for centres in fold_centres)
    upper = min(centres[-1] for centres in fold_centres)
    positions = np.linspace(lower, upper, fits[0].setup.bins)

    aligned_weights = []
    for fit, centres in zip(fits, fold_centres):
        # PyTorch stores one row per bin. Transpose to get one row per input.
        weights = fit.model.weight.detach().cpu().numpy().T.astype(float)

        # Give each input's weights a mean of zero across bins.
        # This subtracts the same number from every bin for that input.
        weights -= weights.mean(axis=1, keepdims=True)

        aligned_weights.append([
            np.interp(positions, centres, input_weights)
            for input_weights in weights
        ])

    return positions, np.mean(aligned_weights, axis=0)


def render_strands(angles, colours, radii, span, *, jump_fades=None):
    """Draw the strands, adding light wherever they overlap."""
    size = 3000
    pixels_per_unit = (size - 1) / (2 * span)
    light = np.zeros((size, size, 3), dtype=np.float32)

    progress = np.linspace(0, 1, 280)

    # Change angle slowly near each ring so the curves join smoothly.
    angle_progress = 0.5 - 0.5 * np.cos(np.pi * progress)

    # Fade the middle of a long jump. Both ring endpoints retain full brightness.
    middle = np.sin(np.pi * progress) ** 2
    if jump_fades is None:
        jump_fades = np.zeros((len(angles), len(radii) - 1))

    for neuron_angles, colour, fades in zip(angles, colours, jump_fades):
        sections = []
        section_brightness = []
        for ring in range(len(radii) - 1):
            radius = radii[ring] + (radii[ring + 1] - radii[ring]) * progress
            angle_change = neuron_angles[ring + 1] - neuron_angles[ring]
            theta = neuron_angles[ring] + angle_change * angle_progress
            sections.append(np.column_stack((
                radius * np.cos(theta),
                radius * np.sin(theta),
            )))
            section_brightness.append(1 - fades[ring] * middle)
        curve = np.concatenate(sections)

        # Space the drawing points evenly along the curve so a sharp
        # bend and a straight section have the same brightness per unit length.
        lengths = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        distances = np.r_[0, np.cumsum(lengths)]
        sample_count = max(2, int(distances[-1] * pixels_per_unit * 1.55))
        samples = np.linspace(0, distances[-1], sample_count)
        brightness = np.interp(samples, distances, np.concatenate(section_brightness))

        x = (np.interp(samples, distances, curve[:, 0]) + span) * pixels_per_unit
        y = (span - np.interp(samples, distances, curve[:, 1])) * pixels_per_unit

        # Split each point's light among its four nearest pixels.
        # This avoids jagged edges when a strand runs diagonally.
        col, row = x.astype(int), y.astype(int)
        right, down = x - col, y - row
        for dx, x_share in ((0, 1 - right), (1, right)):
            for dy, y_share in ((0, 1 - down), (1, down)):
                pixel_light = (x_share * y_share * brightness)[:, None] * colour
                np.add.at(light, (row + dy, col + dx), pixel_light)

    # Blur a copy of each colour channel and mix it back in for the glow.
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None, :]
    blur = np.exp(-2 * np.pi**2 * 5**2 * (fy**2 + fx**2))
    for channel in range(3):
        sharp = light[:, :, channel]
        glow = np.fft.irfft2(np.fft.rfft2(sharp) * blur, s=sharp.shape)
        sharp[:] = 0.65 * sharp + 0.82 * np.maximum(glow, 0)

    return light


def plot_decoder_strands(results, recording, setup, *, recording_label=None, fade_long_jumps=True):
    """Draw one strand per neuron through current activity and three histories."""
    if len(setup.history) != 3:
        raise ValueError("This figure uses current activity and three history windows.")

    fits = select_folds(results, recording, setup, (1, 2, 3, 4, 5))
    positions, weights = average_bin_weights(fits)

    # Inputs come in blocks. First come all neurons' current activities,
    # then all neurons' averages for each history window in turn.
    weights_by_input = weights.reshape(4, -1, setup.bins)
    strongest_bins = weights_by_input.argmax(axis=2)
    strongest_positions = positions[strongest_bins].T  # One row per neuron.

    # Map position to angle. The gap keeps the two ends of the track apart.
    track_fraction = (strongest_positions - positions[0]) / np.ptp(positions)
    start_angle, arc_width = np.deg2rad([-123, 294])
    angles = start_angle - arc_width * track_fraction
    radii = (1.0, 0.78, 0.55, 0.32)

    palette = LinearSegmentedColormap.from_list(
        "strands",
        ["#ffc079", "#f47876", "#b17cf0", "#647fef", "#53c9de", "#a4efce", "#f2e1a1"],
    )
    colours = palette(track_fraction[:, 0])[:, :3]

    jump_fades = None
    if fade_long_jumps:
        # Start fading past a quarter of the track. At half the track or more,
        # the midpoint gets one tenth of the original brightness.
        jump_distances = np.abs(np.diff(track_fraction, axis=1))
        jump_fades = 0.9 * np.clip((jump_distances - 0.25) / 0.25, 0, 1)

    span = 1.12
    light = render_strands(angles, colours, radii, span, jump_fades=jump_fades)
    background = np.array([0.032, 0.037, 0.069])

    # Let dense bundles brighten gradually towards white.
    image = background + (1 - background) * (1 - np.exp(-0.27 * light))

    figure = plt.figure(figsize=(9.1, 10.2), facecolor=background)
    axis = figure.add_axes([0.012, 0.129, 0.976, 0.799])
    axis.imshow(image, extent=(-span, span, -span, span), interpolation="none")
    axis.set_axis_off()

    for radius in radii:
        axis.add_patch(Arc(
            (0, 0), 2 * radius, 2 * radius, theta1=-57, theta2=237,
            lw=0.58, color="#bfcae8", alpha=0.25,
        ))

    # These labels are for the roughly 400 cm track in the original figure.
    for position in (0, 100, 200, 300, 400):
        fraction = np.clip((position - positions[0]) / np.ptp(positions), 0, 1)
        theta = start_angle - arc_width * fraction
        x, y = np.cos(theta), np.sin(theta)
        axis.plot(
            [1.01 * x, 1.027 * x], [1.01 * y, 1.027 * y],
            color="#b7c3e2", lw=0.7,
        )
        label = f"{position} cm" if position in (0, 400) else str(position)
        axis.text(
            1.06 * x, 1.06 * y, label,
            color="#a0abc9", fontsize=8, ha="center", va="center",
        )

    labels = ["Current activity"] + [f"{seconds:g} s average" for seconds in setup.history]
    for radius, label in zip(radii, labels):
        axis.plot(
            [-0.056, 0.056], [-radius, -radius],
            color="#64708d", alpha=0.72, lw=0.62,
        )
        axis.text(
            0, -radius - 0.028, label,
            color="#ecedfb", fontsize=8.2, ha="center", va="top",
        )

    neuron_count = len(angles)
    name = recording_label or recording
    figure.text(
        0.061, 0.95, "Where the model's weights peak",
        fontsize=24, weight="bold", color="#ecedfb",
    )
    figure.text(
        0.063, 0.916, f"{neuron_count} neurons",
        fontsize=9.9, color="#a0abc9",
    )
    figure.text(
        0.063, 0.071, "Each ring corresponds to one input type.\nA neuron’s strand crosses each ring at the position bin where that input has its largest weight.",
        fontsize=9, color="#ecedfb",
    )
    figure.text(
        0.063, 0.047,
        f"{name}  |  Weights averaged across five fits  |  Each strand’s colour is set by its position on the outer ring.",
        fontsize=7.8, color="#a0abc9",
    )

    return figure


