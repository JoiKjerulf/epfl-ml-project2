"""Train each requested setup on the same five trial splits and save its test predictions."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from main.data import build_features, load_recording, make_trial_folds
from main.helpers import position_edges, position_labels, predicted_positions
from main.setups import Scaler, Result


# Scoring does not update weights, so PyTorch can skip tracking gradients here.
@torch.no_grad()
def evaluate(model, features, labels, batch_size, *, return_probabilities=True):
    """Calculate bin probabilities and, if labels are supplied, mean cross-entropy."""
    probabilities = None
    if return_probabilities:
        probabilities = np.empty((len(features), model.out_features), dtype=np.float32)

    # Accumulate losses over frames so the final partial batch has the right weight.
    total_loss = 0.0
    for first in range(0, len(features), batch_size):
        rows = slice(first, first + batch_size)
        scores = model(features[rows])
        if labels is not None:
            total_loss += F.cross_entropy(scores, labels[rows], reduction="sum").item()
        if return_probabilities:
            probabilities[rows] = scores.softmax(dim=1).cpu().numpy()

    mean_loss = total_loss / len(features) if labels is not None else None
    return mean_loss, probabilities


def training_order(training_trials, shuffle):
    """Shuffle individual training frames once per epoch, after splitting by trial."""
    return shuffle.permutation(len(training_trials))


def spatial_smoothness(model):
    # Encourage neighboring bins to use similar coefficients. Sum over
    # features and average over adjacent bin pairs, including their biases.
    weight_changes = model.weight[1:] - model.weight[:-1]
    bias_changes = model.bias[1:] - model.bias[:-1]
    return (weight_changes.square().sum(dim=1) + bias_changes.square()).mean()


def train_one_epoch(model, optimizer, training, labels, training_trials, settings, shuffle):
    """Update the model using each training frame once; return its batch cross-entropy."""
    order = training_order(training_trials, shuffle)
    order = torch.as_tensor(order, device=training.device)
    training_loss = 0.0
    for first in range(0, len(order), settings.batch_size):
        rows = order[first:first + settings.batch_size]

        # Clear the previous batch gradients before calculating this batch loss.
        optimizer.zero_grad()
        scores = model(training[rows])
        # Cross-entropy increases when the model gives the true bin less probability.
        cross_entropy = F.cross_entropy(scores, labels[rows])
        smoothness = spatial_smoothness(model)
        loss = cross_entropy + settings.spatial_strength * smoothness

        # Adam applies weight decay as part of its update, so do not add L2 again here.
        loss.backward()
        optimizer.step()

        # Report cross-entropy separately from the smoothness penalty.
        training_loss += cross_entropy.item() * len(rows)

    return training_loss / len(order)


@dataclass
class TrainingEpoch:
    """The loss terms measured on all training frames after an epoch's updates."""

    number: int
    cross_entropy: float
    spatial_penalty: float
    weight_penalty: float
    relative_change: float | None = None

    @property
    def objective(self):
        return self.cross_entropy + self.spatial_penalty + self.weight_penalty


@torch.no_grad()
def score_training_epoch(model, training, labels, setup, settings, number):
    # Recalculate cross-entropy with the current model on every training frame.
    # Batch losses collected during updates describe several different weight states.
    cross_entropy, _ = evaluate(model, training, labels, settings.batch_size, return_probabilities=False)
    spatial_penalty = settings.spatial_strength * spatial_smoothness(model).item()

    # Adam's coupled weight decay adds decay * coefficient to each gradient.
    # Its corresponding L2 objective is half the decay times the sum of squares.
    # The existing optimizer applies it to both weights and biases.
    squared_coefficients = model.weight.square().sum() + model.bias.square().sum()
    weight_penalty = 0.5 * setup.weight_decay * squared_coefficients.item()
    return TrainingEpoch(number, cross_entropy, spatial_penalty, weight_penalty)


def fit_model(training, positions, trials, setup, settings, *, edges=None, validation=None):
    """Fit a new linear classifier for one fold and return it on the CPU.

    After each epoch, compare the training objective with its previous value.
    Stop when the relative change stays below objective_tolerance for
    settings.patience epochs in a row, or when the epoch limit is reached.
    Only the spatial comparison selects an epoch by validation mean absolute error.
    """
    learning_rate = settings.learning_rate if setup.learning_rate is None else setup.learning_rate
    spatial_strength = settings.spatial_strength if setup.spatial_strength is None else setup.spatial_strength

    # The optimizer, updates and objective all use this fit's resolved settings.
    settings = replace(settings, learning_rate=learning_rate, spatial_strength=spatial_strength)
    if settings.max_epochs < 1 or settings.patience < 1 or settings.objective_tolerance < 0:
        raise ValueError("Use positive epochs and patience, and a nonnegative objective tolerance.")

    device = settings.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    training = training.to(device)

    # Spatial averaging can supply edges from the raw training positions.
    if edges is None:
        edges = position_edges(positions, setup.bins)
    labels = position_labels(positions, edges).to(device)

    # A validation checkpoint is used only for the spatial comparison.
    if validation is not None:
        validation_inputs, validation_positions = validation
        validation_inputs = validation_inputs.to(device)
        validation_labels = position_labels(validation_positions, edges).to(device)
        best_error = float("inf")

    # Zero initialization gives every setup the same starting point.
    model = nn.Linear(training.shape[1], setup.bins).to(device)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, betas=(0.9, 0.999),
        eps=1e-8, weight_decay=setup.weight_decay,
    )
    shuffle = np.random.default_rng(settings.seed)

    epochs = []
    stable_epochs = 0
    converged = False
    for number in range(1, settings.max_epochs + 1):
        training_loss = train_one_epoch(model, optimizer, training, labels, trials, settings, shuffle)

        if validation is not None:
            validation_loss, probabilities = evaluate(
                model, validation_inputs, validation_labels, settings.batch_size,
            )
            estimates = predicted_positions(probabilities, edges)
            error = np.abs(estimates - validation_positions).mean()
            epochs.append((number, training_loss, validation_loss, error))

            # Save the weights when validation position error improves.
            if best_error - error > 0.0001:
                best_error = error
                saved_epoch = number
                saved_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
                stable_epochs = 0
            else:
                stable_epochs += 1
        else:
            # Compare the full objective at the end of consecutive epochs.
            current = score_training_epoch(model, training, labels, setup, settings, number)
            if epochs:
                previous = epochs[-1].objective
                current.relative_change = abs(current.objective - previous) / max(abs(previous), 1e-12)
                if current.relative_change < settings.objective_tolerance:
                    stable_epochs += 1
                else:
                    stable_epochs = 0
            epochs.append(current)

        if stable_epochs >= settings.patience:
            converged = True
            break

    if validation is not None:
        model.load_state_dict(saved_weights)
    else:
        saved_epoch = number

    # Final predictions and plots use CPU tensors and NumPy arrays.
    return model.cpu(), edges, epochs, saved_epoch, converged


def train(recording, setups, settings, progress=True, *, folds=None, score_training=False):
    """Fit each setup and score the test frames and, optionally, the training frames."""
    if folds is None:
        folds = make_trial_folds(recording)

    positions = recording.positions[recording.target_rows]
    trials = recording.trials[recording.target_rows]
    results = []

    # Setups with the same history can share one feature matrix and fold scaler.
    setups_by_history = {}
    for setup in setups:
        setups_by_history.setdefault(setup.history, []).append(setup)

    for history, related_setups in setups_by_history.items():
        features = build_features(recording, history)
        for fold in folds:
            training_values = features[fold.training_indices]
            training_positions = positions[fold.training_indices]
            training_trials = trials[fold.training_indices]
            scaler = Scaler.fit(training_values)
            training = torch.from_numpy(scaler.transform(training_values))
            del training_values

            # Share the scaled test inputs. Each fitted model has its own bin edges.
            test_positions = positions[fold.test_indices]
            test_values = scaler.transform(features[fold.test_indices])
            test = torch.from_numpy(test_values)
            test_rows = recording.target_rows[fold.test_indices]
            training_rows = recording.target_rows[fold.training_indices]
            test_times = recording.times[test_rows]
            test_trials = trials[fold.test_indices]

            for setup in related_setups:
                if progress:
                    print(f"{recording.name} · {setup.label()} · fold {fold.number}", flush=True)

                model, edges, epochs, saved_epoch, converged = fit_model(
                    training, training_positions, training_trials, setup, settings,
                )
                reached_epoch_cap = len(epochs) == settings.max_epochs

                _, probabilities = evaluate(model, test, None, settings.batch_size)

                training_errors = None
                if score_training:
                    # Reuse these scaled inputs and score them with the final weights.
                    _, training_probabilities = evaluate(model, training, None, settings.batch_size)
                    training_estimates = predicted_positions(training_probabilities, edges)
                    training_errors = np.abs(training_estimates - training_positions)
                    del training_probabilities

                # Save original CSV row numbers for both sides of the split.
                results.append(Result(
                    recording=recording.name, setup=setup, fold=fold.number,
                    raw_rows=test_rows, times=test_times, trials=test_trials,
                    measured=test_positions, probabilities=probabilities, edges=edges,
                    model=model, scaler=scaler, epochs=epochs, saved_epoch=saved_epoch,
                    training_rows=training_rows,
                    converged=converged, reached_epoch_cap=reached_epoch_cap,
                    training_errors=training_errors,
                ))

                if progress:
                    status = "converged" if converged else "not converged"
                    if reached_epoch_cap:
                        status += "; epoch cap reached"
                    print(f"  {len(epochs)} epochs · objective {epochs[-1].objective:.4f} · {status}",
                          flush=True)

    return results


def train_recordings(
    data_folder, names, setups, settings, trim_fraction=0.05, *, progress=True,
    binarize=False, mad_multiplier=3.0, score_training=False,
):
    """Return one Result per recording, setup and fold.

    Each recording has its own neurons, so only the hyperparameters carry
    over. Set score_training=True to also measure final training errors.
    """
    results = []
    for name in names:
        if progress:
            print(f"\nLoading recording {name}", flush=True)
        recording = load_recording(
            data_folder, name, trim_fraction, binarize=binarize, mad_multiplier=mad_multiplier,
        )
        fits = train(recording, setups, settings, progress=progress, score_training=score_training)
        results.extend(fits)
        del recording

    return results
