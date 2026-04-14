# RepCausalRep — Factorized patient representations for counterfactual queries

Purpose
-------
Prototype code for learning a factorized patient representation
`z = (z_up, z_disease, z_obs)` and a structural map `g: z_up -> z_disease`
to enable model-based counterfactual outcome estimation and ITE evaluation.

This repo contains:
- A modular PyTorch implementation of the factorized model.
- A synthetic Variant-MNIST dataset inspired by Sun et al. for controlled evaluation.
- Training + evaluation scripts and a template ADNI loader.

Quick start s
--------------------------------
1. Create environment:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   source .venv/bin/activate

2. python -m src.train --config configs/default.yaml --use_variant_mnist

3. python -m src.counterfactuals \
        --ckpt ckpts/new/factorized/ckpt_epoch99.pth \
        --model_type factorized \
        --mediation_test \
        --multi_dim \
        --out_dir results/cma_factorized

3. python -m src.counterfactuals \
        --ckpt ckpts/factorized/ckpt_epoch19.pth \
        --model_type factorized \
        --out_dir results/cf_factorized \
        --n_individuals 12 \
        --n_eps 25 \
        --eps_min -1.0 \
        --eps_max 1.0 \
        --device cpu \
        --tab_dim 64 \
        --z_dim 64


    python -m src.counterfactuals \
        --ckpt ckpts/monolithic/ckpt_epoch19.pth \
        --model_type monolithic \
        --out_dir results/cf_monolithic \
        --n_individuals 12 \
        --n_eps 25 \
        --eps_min -1.0 \
        --eps_max 1.0 \
        --device cpu \
        --tab_dim 64 \
        --z_dim 64


4. python -m src.train_cfr --n_train 10000 --epochs 20 --ckpt_dir ckpts/cfr --device cpu 

5. python -m src.eval_ite \
        --ckpt_cfr ckpts/cfr/cfr_epoch19.pth \
        --ckpt_factorized ckpts/new/factorized/ckpt_epoch49.pth \
        --ckpt_monolithic ckpts/new/monolithic/ckpt_epoch49.pth \
        --out_dir results/ite \
        --device cpu \
        --seed 42 \
        --upstream_dim 0 \
        --alpha 1.0 \
        --noise_std 0.1



python -m src.counterfactuals \
  --ckpt ckpts/2heads_factorized/ckpt_epoch149.pth \
  --model_type factorized \
  --multi_dim --mediation_test \
  --out_dir results/2heads/factorized \
  --tab_dim 64


python -m src.eval_ite \
  --ckpt_factorized ckpts/2heads_factorized/ckpt_epoch149.pth \
  --ckpt_standard ckpts/2heads_standard/ckpt_epoch79.pth \
  --out_dir results/2heads/ite_final \
  --upstream_dim 1 \   
  --scale 1.0