#!/bin/bash

#SBATCH --job-name=tma
#SBATCH --partition=gpu
#SBATCH --exclude=gpu-sr670-20
#SBATCH --time=00:25:00 
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=slurm_out/tma_%j.out 
#SBATCH --error=slurm_out/tma_%j.err

# mkdir -p slurm_out

# Load python
module load miniconda
source activate py3129

# Expand SLURM_ARRAY_TASK_ID
expanded_args=$(echo "$@" | sed "s/SLURM_ARRAY_TASK_ID/${SLURM_ARRAY_TASK_ID}/")

# Run script
srun python -m src.transformer_modular_addition $expanded_args