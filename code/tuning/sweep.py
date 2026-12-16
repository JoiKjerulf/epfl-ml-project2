from tuning.ranking import rank_development_setups
from main.recordings import development_recordings, test_recordings
from main.training import train_recordings


def sweep_development_setups(data_folder, setups, settings, *, trim_fraction=0.05):
    """Rank setups on the development recordings and release each batch of fits."""
    ranking = []

    # Keep one small batch of probabilities and models in memory at a time.
    setups_per_batch = 5
    for start in range(0, len(setups), setups_per_batch):
        batch = setups[start:start + setups_per_batch]
        fits = train_recordings(
            data_folder, development_recordings, batch, settings, trim_fraction=trim_fraction,
        )
        rows = rank_development_setups(fits, batch)
        ranking.extend(rows)
        del fits
        print(f"Finished {min(start+setups_per_batch, len(setups))}/{len(setups)} setups")

    # Python's stable sort leaves tied setups in the original sweep order.
    ranking.sort(key=lambda row: row["development_score_cm"])
    return ranking


def evaluate_held_out_recordings(data_folder, selected_setup, settings, trim_fraction=0.05, progress=True):
    """Fit and score the single development winner within OU025 and OU038."""
    return train_recordings(
        data_folder, test_recordings, [selected_setup], settings, trim_fraction=trim_fraction,
        progress=progress, score_training=True,
    )
