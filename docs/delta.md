# Running on NCSA Delta

The course gives us free GPUs on NCSA Delta (Ed #426; course quickstart guide linked there). We
use **Delta** (x86, A40/A100 GPUs), not DeltaAI: DeltaAI's GH200 nodes have ARM CPUs, and our
pinned packages may have no ARM builds. Course account: `bjop-delta-gpu` (shared by the class;
run `accounts` to see what is left).

## One-time setup
1. Account: get your NCSA username from `https://account.access-ci.org/ssh-keys`, set a password
   at `https://identity.ncsa.illinois.edu/reset`, and enroll Duo.
2. On your laptop, add to `~/.ssh/config` so one login (one Duo push) is reused for 8 hours:
   ```
   Host delta
       HostName login.delta.ncsa.illinois.edu
       User YOUR_NCSA_USERNAME
       ControlMaster auto
       ControlPath ~/.ssh/cm-%r@%h-%p
       ControlPersist 8h
   ```
   Then `ssh delta` once (password and Duo). Later `ssh delta <cmd>` and `scp`/`rsync` reuse it.
3. GitHub access on Delta (the repo is private): on Delta, run
   `ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519_github` and add
   `Host github.com / IdentityFile ~/.ssh/id_ed25519_github / IdentitiesOnly yes` to
   `~/.ssh/config`, and add the public key to **your own GitHub account** (Settings, SSH keys).
   Only the repo owner can add deploy keys; Andrew's Delta account uses a read-only one.
4. `git clone --recurse-submodules git@github.com:ChessDouDou/imitation-game.git ~/imitation-game`
5. `bash ~/imitation-game/scripts/delta/setup.sh`: conda env with Python 3.11 and installs, then
   your `DATA_DIR` (`/work/hdd/bjop/$USER/imitation-game-data`) gets symlinks to the team's data
   in Andrew's folder (models, test split, positions, Stockfish cache, checkpoints). Nothing is
   copied; your own runs write into your own folder.
6. Check: `cd ~/logs && sbatch ~/imitation-game/scripts/delta/test_gpu.slurm` (GPU visible, tests
   pass, 500-game move-match on CUDA).

## Running experiments
Never run code on the login node. Submit batch jobs from `~/logs` (output lands there as
`slurm-<name>-<jobid>.out`):
```bash
cd ~/logs
sbatch --job-name=grpo-medium --time=12:00:00 ~/imitation-game/scripts/delta/run.slurm \
  python scripts/train_grpo.py --config configs/grpo_medium.yaml
# methods round-robin (independent check), small and medium in parallel
sbatch --job-name=rr-small --time=04:00:00 ~/imitation-game/scripts/delta/run.slurm \
  python scripts/run_roundrobin.py --config configs/roundrobin_methods.yaml
sbatch --job-name=rr-medium --time=08:00:00 ~/imitation-game/scripts/delta/run.slurm \
  python scripts/run_roundrobin.py --config configs/roundrobin_methods_medium.yaml
# GRPO seeds 1 and 2 (seed 0 is the existing run), then evaluate them on test
for c in grpo_small_seed1 grpo_small_seed2 grpo_medium_seed1 grpo_medium_seed2; do
  sbatch --job-name=$c --time=12:00:00 ~/imitation-game/scripts/delta/run.slurm \
    python scripts/train_grpo.py --config configs/$c.yaml
done
sbatch --job-name=rq3-seeds --time=04:00:00 ~/imitation-game/scripts/delta/run.slurm \
  python scripts/eval_calibration.py --models --output results/rq3_seeds.csv --grpo_configs \
  configs/grpo_small_seed1.yaml configs/grpo_small_seed2.yaml configs/grpo_medium_seed1.yaml configs/grpo_medium_seed2.yaml
squeue -u $USER          # PD = waiting, R = running
scancel <jobid>
```
`run.slurm` asks for one A40 (0.5x cost, the cheapest; 16 CPUs and 62GB per GPU, 4 hours unless
`--time` says otherwise; batch jobs can run up to 48 hours). Results go to `results/` and
`$DATA_DIR/checkpoints/` on Delta; copy them back to a laptop with `scripts/delta/fetch_results.sh` and commit them by PR as usual
(the deploy key is read-only, so Delta cannot push).

If the A40s are full (`sinfo -p gpuA40x4 -o %F` shows 0 idle; on Nov 21 about 2,500 jobs were
waiting), submit with `--partition=gpuA100x4` or move a pending job with
`scontrol update JobId=<id> Partition=gpuA100x4`. A100s are charged 1x instead of 0.5x, which does
not matter at our usage (14 of 3,000 hours used by Nov 21). Short `--time` limits start sooner
through backfill.

Jobs under 1 hour can use `--partition=gpuA100x4-interactive` (or `gpuA40x4-interactive`) with `srun`; these start
far sooner (priority factor 10000 vs 100), but allow only one job per user at a time.

## Shared data
The team's data lives in `/work/hdd/bjop/apeng5/imitation-game-data`, readable by the whole
course group (`delta_bjop`), not just our team, and not backed up. Read inputs from it through
your symlinks; never write into it. For your own GRPO runs, use a new config `name`, so the
checkpoint goes into your folder instead of following a symlink into Andrew's (that write would
fail). The shared Google Drive folder is a frozen backup of the generated files from Nov 19.

## Storage
| Path | Size | Use |
|---|---|---|
| `~` | 100GB per person | code, conda env |
| `/work/hdd/bjop/$USER` | shared course quota | `DATA_DIR`, caches, checkpoints |
Neither is backed up; keep code in git.
