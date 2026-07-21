#!/usr/bin/env bash
#SBATCH --job-name=pusht_stage2_full
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --partition=b200-mig45
#SBATCH --mem=64G
#SBATCH --time=72:00:00

set -euo pipefail

cd ~/interactive_world_sim
mkdir -p slurm_logs

# Adjust this block for the target cluster if it does not use conda directly.
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/envs/iws310

hostname
nvidia-smi || true

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONUNBUFFERED=1

python ~/interactive_world_sim/main.py \
  +name=pusht_baseline_stage2_full \
  dataset=real_aloha_dataset \
  algorithm=latent_world_model \
  experiment=exp_latent_dyn \
  dataset.dataset_dir=data/full/pusht \
  "dataset.obs_keys=[camera_1_color]" \
  dataset.horizon=16 \
  dataset.val_horizon=16 \
  dataset.skip_idx=1 \
  algorithm.training_stage=2 \
  algorithm.action_dim=4 \
  algorithm.load_ae=outputs/pusht_cam1/checkpoints/best.ckpt \
  algorithm.val_render=True \
  "algorithm.metrics=[fvd]" \
  experiment.training.max_steps=200005 \
  experiment.training.batch_size=4 \
  experiment.training.data.num_workers=8 \
  experiment.training.log_every_n_steps=100 \
  experiment.training.checkpointing.every_n_train_steps=10000 \
  +experiment.training.checkpointing.save_top_k=-1 \
  experiment.validation.val_every_n_step=30000 \
  experiment.validation.limit_batch=1.0 \
  experiment.validation.batch_size=8 \
  experiment.validation.data.num_workers=8 \
  wandb.mode=online
