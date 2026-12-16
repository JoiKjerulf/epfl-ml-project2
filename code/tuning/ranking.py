import numpy as np

from main.helpers import select_folds
from main.recordings import development_recordings
from tuning.reporting import print_table


def rank_development_setups(results, setups):
    """Rank setups by the mean of the development recording medians, in centimetres.

    Supply frame-level test results for all five folds of each development
    recording. Each recording's median pools its held-out frames across folds.
    """
    rows = []
    for setup in setups:
        recording_medians = {}
        cap_count = 0
        fit_count = 0

        for recording_name in development_recordings:
            fits = select_folds(results, recording_name, setup, (1, 2, 3, 4, 5))

            # Take one median across all held-out frame errors in this recording.
            # A median of five fold medians would be a different statistic.
            errors = np.concatenate([result.errors for result in fits])
            recording_medians[recording_name] = float(np.median(errors))
            cap_count += sum(bool(result.reached_epoch_cap) for result in fits)
            fit_count += len(fits)

        # Give every recording equal influence, regardless of their frame counts.
        score = np.mean(list(recording_medians.values()))
        rows.append({
            "setup": setup,
            "development_score_cm": float(score),
            "cap_count": cap_count,
            "fit_count": fit_count,
            **recording_medians,
        })

    # Smaller error ranks first. Exact ties retain the supplied setup order.
    return sorted(rows, key=lambda row: row["development_score_cm"])


def print_development_ranking(ranking):
    """Print one row per setup, with the score, recording medians and cap count."""
    headings = ["Rank", "History (s)", "Bins", "Decay", "Learning rate", "Spatial strength", "Score (cm)",
                *development_recordings, "At epoch cap"]
    rows = []
    for number, row in enumerate(ranking, start=1):
        setup = row["setup"]
        recording_medians = [f"{row[name]:.2f}" for name in development_recordings]
        learning_rate = "run default" if setup.learning_rate is None else f"{setup.learning_rate:g}"
        spatial_strength = "run default" if setup.spatial_strength is None else f"{setup.spatial_strength:g}"
        rows.append([
            str(number), str(setup.history), str(setup.bins), f"{setup.weight_decay:g}",
            learning_rate, spatial_strength, f"{row['development_score_cm']:.2f}", *recording_medians,
            f"{row['cap_count']}/{row['fit_count']}",
        ])

    print_table(headings, rows)
