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
   `~/.ssh/config`. Add the public key to the repo as a **read-only deploy key**
   (`gh repo deploy-key add key.pub --title "Delta <user> (read-only)"`) or ask Andrew to.
4. `git clone --recurse-submodules git@github.com:ChessDouDou/imitation-game.git ~/imitation-game`
5. `bash ~/imitation-game/scripts/delta/setup.sh` (conda env with Python 3.11, installs, public
   data into `/work/hdd/bjop/$USER/imitation-game-data`).
6. Copy our generated files into that folder (from your laptop:
   `rsync -a calib_dev.parquet calib_test.parquet sf_cache_v1.parquet checkpoints delta:/work/hdd/bjop/YOUR_NCSA_USERNAME/imitation-game-data/`).
7. Check: `cd ~/logs && sbatch ~/imitation-game/scripts/delta/test_gpu.slurm` (GPU visible, tests
   pass, 500-game move-match on CUDA).

## Running experiments
Never run code on the login node. Submit batch jobs from `~/logs` (output lands there as
`slurm-<name>-<jobid>.out`):
```bash
cd ~/logs
sbatch --job-name=grpo-medium --time=12:00:00 ~/imitation-game/scripts/delta/run.slurm \
  python scripts/train_grpo.py --config configs/grpo_medium.yaml
squeue -u $USER          # PD = waiting, R = running
scancel <jobid>
```
`run.slurm` asks for one A40 (0.5x cost, the cheapest; 16 CPUs and 62GB per GPU, 4 hours unless
`--time` says otherwise; batch jobs can run up to 48 hours). Results go to `results/` and
`$DATA_DIR/checkpoints/` on Delta; copy them back to a laptop and commit them by PR as usual
(the deploy key is read-only, so Delta cannot push).

## Storage
| Path | Size | Use |
|---|---|---|
| `~` | 100GB per person | code, conda env |
| `/work/hdd/bjop/$USER` | shared course quota | `DATA_DIR`, caches, checkpoints |
Neither is backed up; keep code in git.
