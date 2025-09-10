# Grokking survey
This repository reproduces several reported examples of 'grokking', and provides a simple interface to experiment with their hyperparameters.

[Quickstart](#quickstart) -- [Repository contents](#repository-contents) -- [SLURM scripts](#slurm-scripts)

## Quickstart
Required packages (beyond the standard library):
- For all experiments: `torch, tqdm`
- For LSTM-IMDB: `scikit-learn, pandas`
- For GCN-QM9: `torch_geometric`
- For MLP-MNIST: `torchvision`
- For Jupyter notebooks: `jupyter, matplotlib`

Experiments can be run **from the root directory** using either the commandline interface or the Python interface:
```bash
(root-dir) python -m src.transformer_modular_addition --arg1=val1 ...
```
or
```python
from src.transformer_modular_addition import train_tma
train_tma(<kwargs>)
```
You should see a progress bar once training begins.

You can list available arguments via (e.g.):
```bash
python -m src.transformer_modular_addition --help
```
or
```python
from src.transformer_modular_addition import default_config
print(default_config)
```
Arguments and their defaults are documented in the `default_config` definition near the top of each source file. Usually, the default arguments match those from the original paper. By default, most experiments will use CUDA or MPS if available (see `--device`).

Once the training run is complete, the learning trajectory will be saved to `results/<run_id>.pt`, where
```
<run_id> = <experiment_name>_<timestamp>_<argument_hash>
```
For example: `mlp-mnist_1745492893_17832216210890938765.pt`. This contains a dictionary with the run's train and test losses, train and test accuracies, and the epochs at which these were sampled. Hyperparameter settings will be saved to `results/<run_id>.meta.json`.

To find all saved results that match a given configuration, you can use:
```python
from src.helpers import search_runs
```
For example:
```python
search_runs(title="mlp-mnist")
```
will return a list of all `<run_id>`s for the `mlp_mnist` experiment, while
```python
search_runs(title="mlp-mnist", config={'lr':0.1})
```
will restrict to runs with learning rate 0.1. By default, this searches `path="results/"`.

You can load the learning trajectory and metadata for one or more `<run_id>`s using e.g.
```python
from src.helpers import load_runs

runs = load_runs(["mlp-mnist_1745492893_17832216210890938765"])

run = runs[0]

run.meta # Hyperparameter dictionary

run.data['train_losses'] # List of recorded training losses
run.data['train_epochs'] # Epochs at which they were recorded
```


## Repository contents
This repository reproduces the following setups:

- One-layer transformer on modular addition ([Nanda et al. 2023](https://openreview.net/forum?id=9XFSbDPmdW)): `transformer_modular_addition`
- Two-layer transformer on modular addition ([Power et al. 2022](http://arxiv.org/abs/2201.02177))
- MLP on MNIST ([Liu et al. 2023](https://openreview.net/forum?id=zDiHoIWa0q1))
- MLP student-teacher setup ([Liu et al. 2023](https://openreview.net/forum?id=zDiHoIWa0q1))
- LSTM on IMDB sentiment classification ([Liu et al. 2023](https://openreview.net/forum?id=zDiHoIWa0q1))
    - **Note**: for this experiment, you'll need to download `IMDB Dataset.csv` from [here](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) into `datasets/IMDB Dataset.csv`
- Graph convolutional network on QM9 ([Liu et al. 2023](https://openreview.net/forum?id=zDiHoIWa0q1))
- MLP on sparse parities ([Barak et al. 2022](https://openreview.net/forum?id=8XWP2ewX-im))
- MLP on modular addition ([Gromov 2023](http://arxiv.org/abs/2301.02679))
- MLP on polynomial regression ([Kumar et al. 2024](https://openreview.net/forum?id=vt5mnLVIVo))
- Linear student-teacher setup ([Levi et al. 2024](https://openreview.net/forum?id=GH2LYb9XV0&noteId=4kjID7rnuA))

The repository is structured as follows:
```
src/
  helpers.py                # Helpful functions
  <experiment_name>.py      # Defines a setup (e.g. `mlp_mnist`)

datasets/                   # Datasets will be downloaded here.

results/                    # Default location for results.

slurm/                      # SLURM scripts
```


## SLURM scripts


The `slurm/` directory contains SLURM scripts designed for the compute cluster at the Sainsbury Wellcome Centre / Gatsby Computational Neuroscience Unit.

For convenience, some of these scripts (`power, tma, mlp-sp, mlp-mnist`) will also:

1. Pass arguments to the corresponding Python script, e.g.
```bash
sbatch slurm/tma.sh --n_epochs=50000 
```

2. Expand `SLURM_ARRAY_TASK_ID` in the arguments, so you can run experiments in parallel with e.g. different seeds:
```bash
sbatch --array=1-10 slurm/tma.sh --seed=SLURM_ARRAY_TASK_ID
```

By default, these scripts write log files to `slurm_out/`; you will need to create this directory manually.

Be careful to set `--time` appropriately for your hardware and number of epochs.