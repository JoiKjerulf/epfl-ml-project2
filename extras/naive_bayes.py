"""Naive Bayes position decoding on the team pipeline.

Frames and folds come from main/data.py (load_recording, build_features, make_trial_folds), so they are identical
to the other models. Bin edges, labels and bin-centre predictions follow main/helpers.py, copied here with NumPy
because that file imports PyTorch. Used by notebooks/naive_bayes.ipynb.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.naive_bayes import BernoulliNB

from main.data import binarize_activity, make_trial_folds, trials_in_order


# ---------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------

def smooth_within_trials(recording, sigma):
    """Copy of the recording with activity Gaussian-smoothed in time (sigma in frames).

    Smoothing runs inside each uninterrupted imaging segment (one trial), so it never crosses a trial boundary.
    It uses all frames, including reward-zone frames.
    """
    activity = np.empty_like(recording.activity)
    for start, stop in zip(recording.segment_edges[:-1], recording.segment_edges[1:]):
        activity[start:stop] = gaussian_filter1d(recording.activity[start:stop], sigma=sigma, axis=0)
    return replace(recording, activity=activity)


def binarised(recording, data_folder, mad_multiplier=1.5):
    """Copy of the recording with activity replaced by 1 (fired) or 0.

    A neuron fires when its activity is above mad_multiplier x its own MAD (mad_data.csv), using the team's
    binarize_activity so the threshold is the same as for the other models.
    """
    activity = recording.activity.astype(np.float32, copy=True)
    binarize_activity(Path(data_folder) / recording.name, activity, recording.neuron_ids, mad_multiplier)
    return replace(recording, activity=activity)


def trial_bin_averages(recording, rows, edges):
    """One sample per occupied (trial, bin) pair: mean activity and mean position of its frames.

    Same construction as average_trial_bins in extras/spatial.py. Returns activity, positions and trials.
    """
    positions = recording.positions[rows]
    trials = recording.trials[rows]
    labels = np.searchsorted(edges[1:-1], positions, side="right")
    activity_means, position_means, trial_labels = [], [], []
    for trial in trials_in_order(trials):
        in_trial = np.flatnonzero(trials == trial)
        for bin_label in np.unique(labels[in_trial]):
            frames = rows[in_trial[labels[in_trial] == bin_label]]
            activity_means.append(recording.activity[frames].mean(axis=0, dtype=np.float64))
            position_means.append(recording.positions[frames].mean())
            trial_labels.append(trial)
    return np.asarray(activity_means, dtype=np.float32), np.asarray(position_means), np.asarray(trial_labels)


# ---------------------------------------------------------------------------------------------------------------
# Position bins (as main/helpers.py)
# ---------------------------------------------------------------------------------------------------------------

def position_edges(positions, bins):
    """Equal-width bin edges between the min and max of the given (training) positions."""
    lower, upper = positions.min(), positions.max()
    if upper <= lower:
        raise ValueError("Training positions need a positive span.")
    return np.linspace(lower, upper, bins + 1)


def position_labels(positions, edges):
    """Bin index of each position. Positions outside the span go to the nearest end bin."""
    return np.searchsorted(edges[1:-1], positions, side="right")


def bin_centres(edges):
    """Centre of each position bin; a predicted bin is turned into this position (cm)."""
    return (edges[:-1] + edges[1:]) / 2


# ---------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------

class PoissonNB:
    """Poisson naive Bayes over position bins with a uniform prior.

    The rate of neuron n in bin k is its mean training activity in that bin (floored at min_rate).
    Log-likelihood of bin k for a sample x: sum_n (x_n log rate_nk - rate_nk).
    """

    def __init__(self, bins, min_rate=1e-4):
        self.bins = bins
        self.min_rate = min_rate

    def fit(self, X, y):
        """X: samples x neurons (activity), y: position bin of each sample (0 .. bins-1)."""
        self.classes_ = np.arange(self.bins)
        rates = np.full((X.shape[1], self.bins), self.min_rate)
        for k in range(self.bins):
            if (y == k).any():
                rates[:, k] = np.maximum(X[y == k].mean(axis=0), self.min_rate)
        self.log_rates_ = np.log(rates)          # neurons x bins
        self.total_rates_ = rates.sum(axis=0)    # sum of rates per bin
        return self

    def predict_proba(self, X):
        """Posterior probability of each position bin for each sample (samples x bins)."""
        scores = X @ self.log_rates_ - self.total_rates_
        scores -= scores.max(axis=1, keepdims=True)        # avoid overflow in exp
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)


def make_model(model_name, bins, min_rate=1e-4):
    """'poisson' for continuous inputs, 'bernoulli' for binary inputs. Both use a uniform prior."""
    if model_name == "poisson":
        return PoissonNB(bins, min_rate)
    if model_name == "bernoulli":
        return BernoulliNB(alpha=1.0, fit_prior=False)
    raise ValueError(f"Unknown model: {model_name}")


def predict_bins(model, X, bins):
    """Most probable bin per sample (maximum of the posterior). Bins without training samples get probability 0."""
    probabilities = np.zeros((len(X), bins))
    probabilities[:, model.classes_] = model.predict_proba(X)
    return probabilities.argmax(axis=1)


# ---------------------------------------------------------------------------------------------------------------
# Cross-validation (5 consecutive blocks of trials, from main/data.py)
# ---------------------------------------------------------------------------------------------------------------

def fold_record(fold, trials, actual, edges, predicted_bin, train_actual, train_predicted_bin):
    """Results of one fold.

    Test samples: actual and predicted positions (bin centres) and bins, kept for plots.
    Training samples (scored with the same fitted model): only their errors and bin differences.
    """
    centres = bin_centres(edges)
    return {"fold": fold.number, "trials": trials, "actual": actual,
            "predicted": centres[predicted_bin],
            "true_bin": position_labels(actual, edges), "predicted_bin": predicted_bin,
            "train_errors": np.abs(centres[train_predicted_bin] - train_actual),
            "train_bin_diff": np.abs(position_labels(train_actual, edges) - train_predicted_bin)}


def decode_frames(recording, features, model_name, bins=100, min_rate=1e-4):
    """Train and test on frames. `features` has one row per target frame (recording.target_rows)."""
    positions = recording.positions[recording.target_rows]
    trials = recording.trials[recording.target_rows]
    records = []
    for fold in make_trial_folds(recording):
        train, test = fold.training_indices, fold.test_indices
        edges = position_edges(positions[train], bins)
        model = make_model(model_name, bins, min_rate).fit(features[train], position_labels(positions[train], edges))
        records.append(fold_record(fold, trials[test], positions[test], edges,
                                   predict_bins(model, features[test], bins),
                                   positions[train], predict_bins(model, features[train], bins)))
    return records


def decode_trial_bins(recording, model_name, bins=100, min_rate=1e-4):
    """Train and test on per-trial position-bin averages. Bin edges come from the training frames of each fold."""
    records = []
    for fold in make_trial_folds(recording):
        train_rows = recording.target_rows[fold.training_indices]
        test_rows = recording.target_rows[fold.test_indices]
        edges = position_edges(recording.positions[train_rows], bins)
        X_train, positions_train, _ = trial_bin_averages(recording, train_rows, edges)
        X_test, positions_test, trials_test = trial_bin_averages(recording, test_rows, edges)
        model = make_model(model_name, bins, min_rate).fit(X_train, position_labels(positions_train, edges))
        records.append(fold_record(fold, trials_test, positions_test, edges, predict_bins(model, X_test, bins),
                                   positions_train, predict_bins(model, X_train, bins)))
    return records


def scores(records):
    """Test errors pooled over the 5 test folds of one recording, and training errors pooled over the 5 fits.

    Test columns keep their plain names (median_cm, ...); training columns start with train_.
    Each training sample is used in 4 of the 5 fits, so it appears 4 times in the training pool
    (the same pooling as score_training in main/training.py).
    """
    errors = np.concatenate([np.abs(r["predicted"] - r["actual"]) for r in records])
    bin_diff = np.concatenate([np.abs(r["true_bin"] - r["predicted_bin"]) for r in records])
    train_errors = np.concatenate([r["train_errors"] for r in records])
    train_bin_diff = np.concatenate([r["train_bin_diff"] for r in records])
    return {"median_cm": np.median(errors), "mean_cm": errors.mean(),
            "accuracy": np.mean(bin_diff == 0), "within_1_bin": np.mean(bin_diff <= 1),
            "train_median_cm": np.median(train_errors), "train_mean_cm": train_errors.mean(),
            "train_accuracy": np.mean(train_bin_diff == 0), "train_within_1_bin": np.mean(train_bin_diff <= 1),
            "n_samples": len(errors)}


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

def set_plot_style():
    """Larger text in all figures (titles, axis labels, tick labels, legends)."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 13,
                         "ytick.labelsize": 13, "legend.fontsize": 12, "figure.titlesize": 18})


def plot_confusion(ax, records, bins, title=""):
    """Rows = actual position, columns = predicted position, rows normalised to sum to 1.

    Positions are re-binned on display edges shared by all folds (as plots/plots.py does).
    """
    actual = np.concatenate([r["actual"] for r in records])
    predicted = np.concatenate([r["predicted"] for r in records])
    edges = np.linspace(actual.min(), actual.max(), bins + 1)
    counts = np.zeros((bins, bins))
    np.add.at(counts, (position_labels(actual, edges), position_labels(predicted, edges)), 1)
    counts /= np.maximum(counts.sum(axis=1, keepdims=True), 1)
    image = ax.imshow(counts, origin="lower", extent=[edges[0], edges[-1], edges[0], edges[-1]],
                      cmap="magma", vmin=0, vmax=0.5)
    ax.set_title(title)
    ax.set_xlabel("predicted position (cm)")
    ax.set_ylabel("actual position (cm)")
    return image


def fold_medians(results, recordings, input_name, parameter, statistic=np.median):
    """Test error (cm) of every fold: one row per recording, one column per fold (1 = earliest trials).

    statistic is np.median (default) or np.mean.
    """
    table = {}
    for name in recordings:
        records = results[(name, input_name, parameter)]
        table[name] = {r["fold"]: statistic(np.abs(r["predicted"] - r["actual"])) for r in records}
    return pd.DataFrame(table).T.sort_index(axis=1)


def recording_labels(recordings):
    """Short names for plots and tables: the mouse (e.g. OU024), plus the session number in time order,
    e.g. OU032 (1) and OU032 (2), when a mouse has more than one recording."""
    mice = [name.split("_")[0] for name in recordings]
    labels = []
    for name, mouse in zip(recordings, mice):
        sessions = sorted(r for r, m in zip(recordings, mice) if m == mouse)
        labels.append(mouse if len(sessions) == 1 else f"{mouse} ({sessions.index(name) + 1})")
    return labels


def plot_fold_heatmap(ax, medians, title="", vmax=None):
    """Heatmap of fold_medians output, with the value written in each cell."""
    values = medians.to_numpy()
    vmax = np.nanmax(values) if vmax is None else vmax
    image = ax.imshow(values, cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            colour = "black" if values[i, j] > 0.6 * vmax else "white"
            ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=12, color=colour)
    ax.set_xticks(range(values.shape[1]), [f"{fold}" for fold in medians.columns])
    ax.set_yticks(range(values.shape[0]), recording_labels(list(medians.index)))
    ax.set_xlabel("test block of trials (1 = earliest)")
    ax.set_title(title)
    return image


def plot_trial_errors(ax, records, title=""):
    """Median error per trial; shading marks the 5 consecutive test blocks."""
    for record in records:
        errors = np.abs(record["predicted"] - record["actual"])
        trial_ids = np.unique(record["trials"])
        medians = [np.median(errors[record["trials"] == t]) for t in trial_ids]
        ax.axvspan(trial_ids.min() - 0.5, trial_ids.max() + 0.5, alpha=0.08 * record["fold"], color="grey")
        ax.plot(trial_ids, medians, ".-", color="tab:blue")
    ax.set_xlabel("trial")
    ax.set_ylabel("median error in trial (cm)")
    ax.set_title(title)
