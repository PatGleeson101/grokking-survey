#!/bin/bash

#SBATCH --job-name=mlp-sp
#SBATCH --partition=cpu
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=slurm_out/mlp-sp_%j.out 
#SBATCH --error=slurm_out/mlp-sp_%j.err

# Load python
module load miniconda
source activate py3129

# Expand SLURM_ARRAY_TASK_ID
expanded_args=$(echo "$@" | sed "s/SLURM_ARRAY_TASK_ID/${SLURM_ARRAY_TASK_ID}/")

# Run
srun python -m src.mlp_sparse_parities $expanded_args