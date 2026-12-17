# Decoding mouse position from hippocampal activity

We predict a mouse's position on a virtual track from the activity of its neurons at each imaging frame. We compare naive Bayes and multinomial logistic regression. Each session records a different set of neurons, so we fit a separate model for each recording.

**Start with [decode.ipynb](notebooks/decode.ipynb)** to train on one recording using the saved hyperparameters. To explore the 420 configurations without the raw data or a long training run, follow the saved ranking instructions below.

## Installation

We used Python 3.14.2. From the repository root, create a virtual environment and install the versions in [requirements.txt](requirements.txt).

```sh
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell, replace the activation line with `.\venv\Scripts\Activate.ps1`. Open the notebooks in VS Code with the Jupyter extension and select this environment as the kernel. For a browser interface, install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab` from the repository root.

Start each notebook with a fresh kernel **in the folder containing the notebook**. The main notebooks use `../code`, `../data` and `../outputs` relative to `notebooks/`. Training uses CUDA when PyTorch detects it and the CPU otherwise. A GPU is optional.

## Recordings

The [Priestley Lab at EPFL](https://www.epfl.ch/labs/gr-priestley/) provided the calcium imaging and behaviour data for this project. The ten extracted sessions occupy about 8 GB and are excluded from Git. For access enquiries, contact [Daniel Molinuevo Gomez](https://people.epfl.ch/daniel.molinuevogomez?lang=en) and specify the session IDs in [recordings.py](code/main/recordings.py).

Extract each session into its own folder under `data/` at the repository root. For the first example in the decoding notebook, only this session is needed.

```text
data/
└── OU032_202605302001/
    ├── behavior_data.csv
    ├── spikes_data.csv
    └── mad_data.csv
```

See the [data description](data-description.txt) for the columns in each file. The development set contains eight sessions from seven mice, including two sessions from OU032. We reserved DM038 and ML045 for evaluation after choosing the hyperparameters.

## Reproduce the analysis

| Notebook | What to run |
| --- | --- |
| [Data exploration](notebooks/data_exploration.ipynb) | Run all cells to inspect trajectories, reward zones, velocity and neural activity in the development recordings. |
| [Naive Bayes](notebooks/naive_bayes.ipynb) | Run sections 1–5 for the input comparisons and figures. Section 6 checks smoothing and the minimum firing rate. Section 4b reports the three unsmoothed inputs. This notebook takes about 10 minutes to run based on the hardware used.|
| [Tuning](notebooks/tuning.ipynb) | Use one of the two routes below to select a configuration and test it on DM038 and ML045. |
| [Decoding](notebooks/decode.ipynb) | Run through the neuron profiles for the second OU032 session. To compare all ten sessions, run the setup cell and continue from **Train and test all recordings**. |

You can either:
**1. Reuse the saved ranking.** In the tuning notebook run **Setup**, then the cell starting with `# Load the saved ranking`. Run the **Select the best setup** cell immediately above it. The comparison plots can now be drawn without the recordings. To reproduce the held-out table and heatmaps, continue from **Evaluate the selected setup** with the two held-out folders present.

or
**2. Repeat the sweep.** Run from the top through **Select the best setup**. Skip the cell that loads the saved ranking, since it would replace the new ranking used for plotting. The full sweep fits 420 configurations × 8 sessions × 5 folds and can take many hours.

### Saved results

- [ranking_super_long](outputs/ranking_super_long) contains the complete 420-row ranking in JSON. The best development score was **4.10 cm** with 100 bins, history windows of 0.2, 0.5 and 1 s, learning rate 0.0001, spatial strength 3.5 and zero weight decay.
- [best_setups.json](outputs/best_setups.json) stores the winners of previous sweeps, ordered by score. Decoding reads the first entry and fits new models. The model weights are learned again for each fold.
- The held-out test medians were **10.71 cm for DM038** and **2.76 cm for ML045**. 
- Running the notebooks can overwrite the corresponding PDFs in [outputs/figures](outputs/figures) and the [naive Bayes results](outputs/naive_bayes_results.csv).

## Some main points on highly used functions and files

1. [data.py](code/main/data.py) checks that behaviour and neural activity have matching timestamps. We exclude frames before the first labelled trial and frames in reward zones as prediction targets. The main notebooks set `trim_fraction=0` and keep both ends of the track.
2. For each neuron, `build_features` returns its current activity and a separate mean for each requested history window. Each mean includes the current frame. A gap longer than three median frame intervals restarts the history. Reward-zone frames can contribute to a later average within the same segment.
3. `make_trial_folds` divides trials in time order into five consecutive blocks. Each block is tested once, with the other four used for training. [helpers.py](code/main/helpers.py) divides the range of training positions into equal bins. For logistic regression, [Scaler](code/main/setups.py) calculates a training mean and standard deviation for each neuron’s current activity and each of its history averages. Both splits use the same training statistics, with a lower bound on the divisor for nearly constant inputs.
4. [training.py](code/main/training.py) fits a fresh linear classifier for each fold. Adam updates the weights and biases using batches of 1,024 shuffled frames (seed 2211). The loss combines cross-entropy, a penalty on differences between the weights and biases of neighbouring bins and L2 regularisation through Adam's weight decay. Training ends after five consecutive changes below 0.1% in the training objective or after 32 epochs.
5. The predicted position is the centre of the most probable bin. [ranking.py](code/tuning/ranking.py) pools absolute test errors across all five folds of each recording, takes one median per recording and averages the eight medians. [sweep.py](code/tuning/sweep.py) uses the winning settings unchanged to fit and test new models within each held-out recording.

[plots.py](code/plots/plots.py) contains the shared figures. [code/extras](code/extras) contains the naive Bayes implementation, neuron visualisations and two earlier comparisons. Run those two notebooks from `code/extras/`. Both trim 5% at each end of the tracks of the mice, which was explored early on as a preprocessing method but dropped for the main analysis.

- [Binary inputs](code/extras/position_decoding_binarised.ipynb) replace each activity value with 1 if it exceeds 1.5 times that neuron’s MAD, and 0 otherwise.
- [Spatial averages](code/extras/spatial_decoding.ipynb) use one mean per neuron for each occupied bin in each trial. This comparison reserves validation trials to choose an epoch. It evaluates individual frames as well as averages constructed using the measured test positions.

## Software used

- [PyTorch](https://pytorch.org/) for logistic regression and Adam, [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.BernoulliNB.html) for Bernoulli naive Bayes. We implemented Poisson naive Bayes in [naive_bayes.py](code/extras/naive_bayes.py).
- [NumPy](https://numpy.org/) and [pandas](https://pandas.pydata.org/) for arrays and tables, [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html) for Gaussian smoothing.
- [Matplotlib](https://matplotlib.org/) for figures, [Pillow](https://python-pillow.org/) for optional GIF export and [IPython](https://ipython.org/) with [Jupyter](https://jupyter.org/) for the notebooks.
