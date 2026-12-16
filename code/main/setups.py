"""Model settings, per-fold results and the saved winners of previous sweeps."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from torch import nn

from main.helpers import predicted_positions


@dataclass(frozen=True)
class Setup:
    """One configuration to compare. History gives window lengths in seconds."""

    bins: int
    history: tuple
    weight_decay: float = 0.01
    # The trainer uses the run's Settings when either value is None.
    learning_rate: float | None = None
    spatial_strength: float | None = None

    def __post_init__(self):
        # Check that the requested feature groups have a clear, consistent order.
        if self.bins < 2 or tuple(sorted(set(self.history))) != self.history:
            raise ValueError("Use at least two bins and distinct history windows in increasing order.")
        if any(seconds <= 0 for seconds in self.history) or self.weight_decay < 0:
            raise ValueError("History windows must be positive and weight decay nonnegative.")

    def label(self):
        history = "current only"
        if self.history:
            history = " + ".join(f"{seconds:g} s" for seconds in self.history)
        label = f"{self.bins} bins · {history} · decay {self.weight_decay:g}"
        if self.learning_rate is not None:
            label += f" · learning rate {self.learning_rate:g}"
        if self.spatial_strength is not None:
            label += f" · spatial strength {self.spatial_strength:g}"
        return label


@dataclass
class Settings:
    """Defaults shared by fits. Setup can override learning rate and spatial strength."""

    learning_rate: float = 0.003
    batch_size: int = 1024
    max_epochs: int = 32
    patience: int = 5
    seed: int = 2211
    spatial_strength: float = 0.1
    # A tolerance of 0.001 means a change smaller than 0.1% between epochs.
    objective_tolerance: float = 0.001
    # Auto selects CUDA when available and CPU otherwise.
    device: str = "auto"


@dataclass
class Scaler:
    """Scale each neuron's current activity and each history average separately.

    Fit on the training examples of one fold and reuse those values for testing.
    """

    means: np.ndarray
    scales: np.ndarray

    @classmethod
    def fit(cls, training):
        # Estimate each feature independently, using training frames only.
        means = training.mean(axis=0, dtype=np.float64)
        deviations = np.empty(training.shape[1], dtype=np.float64)

        # Float64 improves the accumulated statistics. Small groups of columns
        # limit the temporary memory needed to calculate them.
        for first in range(0, training.shape[1], 128):
            columns = slice(first, first + 128)
            deviations[columns] = training[:, columns].std(
                axis=0, dtype=np.float64, mean=means[None, columns],
            )

        # Very small divisors would magnify tiny changes in nearly constant inputs.
        # Give every feature at least 10% of the typical nonconstant deviation.
        nonconstant = deviations[deviations >= 1e-8]
        floor = 0.1 * np.median(nonconstant) if len(nonconstant) else 0.0
        scales = np.maximum(deviations, floor)

        # Replace any remaining effectively zero divisors with one.
        scales[scales < 1e-8] = 1.0
        return cls(means, scales)

    def transform(self, values):
        # Apply the saved training statistics to whichever frames we are given.
        scaled = np.empty_like(values, dtype=np.float32)
        for first in range(0, values.shape[1], 128):
            columns = slice(first, first + 128)
            scaled[:, columns] = (values[:, columns] - self.means[columns]) / self.scales[columns]
        return scaled


@dataclass
class Result:
    """One fitted fold, including the model, bin edges and test predictions."""

    recording: str
    setup: Setup
    fold: int
    # Spatially averaged examples store a list of contributing CSV rows per example.
    raw_rows: np.ndarray | list[np.ndarray]
    times: np.ndarray
    trials: np.ndarray
    measured: np.ndarray
    probabilities: np.ndarray
    edges: np.ndarray
    model: nn.Linear
    scaler: Scaler
    epochs: list
    saved_epoch: int
    training_samples: str = "Frames"
    test_samples: str = "Frames"
    # Frame fits also store original training CSV rows and stopping flags.
    training_rows: np.ndarray | None = None
    converged: bool | None = None
    reached_epoch_cap: bool | None = None
    # Optional errors on the training frames, using this model's final weights.
    training_errors: np.ndarray | None = None

    @property
    def predicted(self):
        return predicted_positions(self.probabilities, self.edges)

    @property
    def errors(self):
        return np.abs(self.predicted - self.measured)


def fetch_saved_setup(rank_of_setup=0):
    """Read a sweep winner from the notebook directory. Rank 0 has the lowest score."""
    winners = json.loads(Path("../outputs/best_setups.json").read_text())
    params = winners[rank_of_setup]["setup"]
    params["history"] = tuple(params["history"])
    return_setup = Setup(**params)

    return return_setup


def save_setup(ranking):
    """Keep each distinct winning setup and score once, sorted by increasing error."""
    path = Path("../outputs/best_setups.json")
    winners = json.loads(path.read_text()) if path.exists() else []

    best = ranking[0]
    setup = asdict(best["setup"])
    setup["history"] = list(setup["history"])  # Match the format read from JSON.

    entry = {
        "score": best["development_score_cm"],
        "setup": setup,
    }
    if entry in winners:
        return

    winners.append(entry)
    winners.sort(key=lambda winner: winner["score"])
    path.write_text(json.dumps(winners, indent=2))
