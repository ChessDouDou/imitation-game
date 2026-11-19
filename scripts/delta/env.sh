# Sourced by every Delta job: caches and data on /work, our conda env on PATH.
export XDG_CACHE_HOME=/work/hdd/bjop/$USER/.cache
export HF_HOME=$XDG_CACHE_HOME/huggingface
export DATA_DIR=/work/hdd/bjop/$USER/imitation-game-data
export PATH=$HOME/envs/imitation/bin:$PATH
cd "$HOME/imitation-game" || exit 1
