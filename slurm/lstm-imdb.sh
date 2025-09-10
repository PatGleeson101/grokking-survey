#!/bin/bash

#SBATCH --job-name=lstm-imdb
#SBATCH --partition=gpu
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=slurm_out/lstm-imdb_%j.out 
#SBATCH --error=slurm_out/lstm-imdb_%j.err

# Load python
module load miniconda
source activate py3129

# Run
srun python -m src.lstm-imdb $@