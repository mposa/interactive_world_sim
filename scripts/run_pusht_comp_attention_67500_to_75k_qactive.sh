#!/usr/bin/env bash
set -euo pipefail

cd /home/posa/interactive_world_sim

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

conda run -n iws python main.py \
  +name=pusht_comp_attention_67500_to_75k_qactive \
  dataset=real_aloha_dataset \
  algorithm=complementarity_attention_world_model \
  dataset.dataset_dir=data/full/pusht \
  "dataset.obs_keys=[camera_1_color]" \
  dataset.horizon=16 \
  dataset.val_horizon=16 \
  dataset.skip_idx=1 \
  "algorithm.load_ae=outputs/pusht_cam1/checkpoints/best.ckpt" \
  algorithm.complementarity.complementarity_weight=0.01 \
  algorithm.complementarity.violation_weight=0.01 \
  algorithm.complementarity.final_complementarity_weight=0.01 \
  algorithm.complementarity.complementarity_warmup_steps=0 \
  algorithm.complementarity.complementarity_ramp_steps=0 \
  algorithm.complementarity.q_activity_weight=0.1 \
  algorithm.complementarity.q_activity_margin=0.02 \
  algorithm.val_render=True \
  "algorithm.metrics=[]" \
  "load='outputs/2026-07-14/10-02-24/checkpoints/epoch=1-step=67500.ckpt'" \
  experiment.training.max_steps=75000 \
  experiment.training.batch_size=2 \
  experiment.training.data.num_workers=8 \
  experiment.training.log_every_n_steps=50 \
  experiment.training.checkpointing.every_n_train_steps=2500 \
  +experiment.training.checkpointing.save_top_k=-1 \
  experiment.validation.val_every_n_step=1000 \
  experiment.validation.limit_batch=4 \
  experiment.validation.batch_size=2 \
  experiment.validation.data.num_workers=8 \
  wandb.mode=online
