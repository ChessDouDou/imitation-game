#!/bin/bash
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=00:20:00
#SBATCH --job-name=imitation-test
#SBATCH -o slurm-%x-%j.out
source "$HOME/imitation-game/scripts/delta/env.sh"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest -q -p no:cacheprovider
python scripts/eval_movematch.py --n_games 500 --output /tmp/movematch_test_$SLURM_JOB_ID.csv
