#!/usr/bin/env bash
set -euo pipefail

cd /home/posa/interactive_world_sim

conda run -n iws python main.py \
  +name=pusht_original_full_20k \
  dataset=real_aloha_dataset \
  algorithm=latent_world_model \
  dataset.dataset_dir=data/full/pusht \
  "dataset.obs_keys=[camera_1_color]" \
  dataset.horizon=16 \
  dataset.val_horizon=16 \
  dataset.skip_idx=1 \
  algorithm.training_stage=2 \
  algorithm.action_dim=4 \
  "algorithm.load_ae=outputs/pusht_cam1/checkpoints/best.ckpt" \
  algorithm.val_render=True \
  "algorithm.metrics=[]" \
  experiment.training.max_steps=20000 \
  experiment.training.batch_size=2 \
  experiment.training.data.num_workers=8 \
  experiment.training.log_every_n_steps=50 \
  experiment.training.checkpointing.every_n_train_steps=5000 \
  +experiment.training.checkpointing.save_top_k=-1 \
  experiment.validation.val_every_n_step=1000 \
  experiment.validation.limit_batch=4 \
  experiment.validation.batch_size=2 \
  experiment.validation.data.num_workers=8 \
  wandb.mode=online
