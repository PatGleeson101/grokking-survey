#!/bin/bash

#SBATCH --job-name=mlp-mnist
#SBATCH --partition=a100
#SBATCH --exclude=gpu-sr670-20
#SBATCH --time=00:50:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=slurm_out/mlp-mnist_%j.out 
#SBATCH --error=slurm_out/mlp-mnist_%j.err

# Allow PyTorch to use all CPU threads
#export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Load python
module load miniconda
source activate py3129

# Expand SLURM_ARRAY_TASK_ID
expanded_args=$(echo "$@" | sed "s/SLURM_ARRAY_TASK_ID/${SLURM_ARRAY_TASK_ID}/")

# Run (with all processors)
srun python -m src.mlp_mnist $expanded_args