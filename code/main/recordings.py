"""Session folder names under data/. Each session is fitted separately."""

# Only these recordings contribute to the hyperparameter ranking.
development_recordings = [
    "DM042_202602181519",
    "DM073_202610260958",
    "OU024_202602261556",
    "OU028_202602261707",
    "OU032_202605291541",
    "OU032_202605302001",
    "OU025_202602281408",
    "OU038_202609101617",
]


# Use the selected hyperparameters unchanged for these new mice.
test_recordings = [
    "DM038_202602180913",
    "ML045_202611241042",
]


# Keep the order used in the decoding notebook and its figures.
all_recordings = [
    "DM042_202602181519",
    "DM073_202610260958",
    "OU024_202602261556",
    "OU025_202602281408",
    "OU028_202602261707",
    "OU032_202605291541",
    "OU032_202605302001",
    "OU038_202609101617",
    "DM038_202602180913",
    "ML045_202611241042",
]
