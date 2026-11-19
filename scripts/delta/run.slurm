#!/bin/bash
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=04:00:00
#SBATCH --job-name=imitation
#SBATCH -o slurm-%x-%j.out
# Runs any command on one A40, e.g.:
#   sbatch --job-name=grpo-medium --time=12:00:00 scripts/delta/run.slurm python scripts/train_grpo.py --config configs/grpo_medium.yaml
source "$HOME/imitation-game/scripts/delta/env.sh"
echo "job $SLURM_JOB_ID on $(hostname): $*"
"$@"
