#!/bin/bash

#SBATCH --job-name=gcn-qm9
#SBATCH --partition=gpu
#SBATCH --exclude=gpu-sr670-20
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=slurm_out/gcn-qm9_%j.out 
#SBATCH --error=slurm_out/gcn-qm9_%j.err

# Load python
module load miniconda
source activate py3129

# Expand SLURM_ARRAY_TASK_ID
expanded_args=$(echo "$@" | sed "s/SLURM_ARRAY_TASK_ID/${SLURM_ARRAY_TASK_ID}/")

# Run (with all processors)
srun python -m src.gcn_qm9 $expanded_args