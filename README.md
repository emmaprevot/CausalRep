# RepCausalRep — Factorized patient representations for counterfactual queries

Purpose
-------
Prototype code for learning a factorized patient representation
`z = (z_up, z_disease)` and a structural map `g: z_up -> z_disease`
to enable model-based counterfactual outcome estimation and ITE evaluation.

This repo contains:
- A modular PyTorch implementation of the factorized model.
- A synthetic Variant-MNIST dataset inspired by Sun et al. for controlled evaluation.
- Training + evaluation scripts and a template ADNI loader.

Quick start
-----------

1. Create environment:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Train:
   ```bash
   python -m src.train --config configs/default.yaml --use_variant_mnist
   ```

3. Compute counterfactuals:
   ```bash
   python -m src.counterfactuals \
       --ckpt ckpts/new/factorized/ckpt_epoch99.pth \
       --model_type factorized \
       --mediation_test \
       --multi_dim \
       --out_dir results/cma_factorized
   ```

4. Train CFR baseline:
   ```bash
   python -m src.train_cfr --n_train 10000 --epochs 20 --ckpt_dir ckpts/cfr --device cpu
   ```

5. Evaluate ITE:
   ```bash
   python -m src.eval_ite \
       --ckpt_factorized ckpts/2heads_factorized/ckpt_epoch149.pth \
       --ckpt_standard ckpts/2heads_standard/ckpt_epoch79.pth \
       --out_dir results/ite \
       --upstream_dim 1 \
       --scale 1.0
   ```
