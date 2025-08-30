#!/bin/bash

#SBATCH --job-name=mlp-pr
#SBATCH --partition=cpu
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=slurm_out/mlp-pr_%j.out 
#SBATCH --error=slurm_out/mlp-pr_%j.err

# Load python
module load miniconda
source activate py3129

# Run
srun python -m src.mlp_polynomial_regression