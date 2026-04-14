# src/eval_ite.py
"""
Evaluation of Individual Treatment Effect (ITE) using learned representations.
Computes PEHE and ATE error against ground-truth ITE from Variant MNIST.

Usage:
python -m src.eval_ite \
  --ckpt_factorized ckpts/2heads_factorized/ckpt_epoch149.pth \
  --ckpt_standard ckpts/2heads_standard/ckpt_epoch79.pth \
  --out_dir results/2heads/ite_final \
  --upstream_dim 31 \
  --scale 1.0
"""

import argparse
import json
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from src.data.variant_mnist import VariantMNIST, ToyVariantMNISTLoader
from src.models import FactorizedRepModel, StandardMultiModalModel  # your current imports

def load_model(ckpt_path, model_type, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get('cfg', {})

    model_type = model_type.lower()
    if model_type == "factorized":
        model = FactorizedRepModel(
            tab_in=cfg.get('tab_dim', 64),
            img_ch=cfg.get('img_ch', 3),
            feat_img=cfg.get('feat_img', 512),
            feat_tab=cfg.get('feat_tab', 64),
            z_dim=cfg.get('z_dim', 32),
            num_sites=cfg.get('num_sites', 4)
        )
    elif model_type == "standard":
        model = StandardMultiModalModel(
            tab_in=cfg.get('tab_dim', 64),
            img_ch=cfg.get('img_ch', 3),
            feat_img=cfg.get('feat_img', 512),
            feat_tab=cfg.get('feat_tab', 64),
            z_dim=cfg.get('z_dim', 32),
            num_sites=cfg.get('num_sites', 4)
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()
    return model


def compute_ite(model, loader, device, intervention_dim=0, scale=1.0):
    ite_pred = []
    ite_true = []

    with torch.no_grad():
        for batch in loader:
            img, tab, y, site, U, T, ite_gt = batch  # VariantMNIST returns these
            img = img.to(device)
            tab = tab.to(device)

            out = model(img=img, tab=tab, grl_lambda=0.0)

            # Factual prediction
            y_factual = out['y_hat'].detach().cpu().numpy()

            # Counterfactual: intervene on dimension
            if 'z_up' in out:
                z_up = out['z_up'].detach().cpu().numpy()
            else:
                z_up = out['z_disease'].detach().cpu().numpy()  # standard uses φ as z_up

            z_up_cf = z_up.copy()
            z_up_cf[:, intervention_dim] += scale * np.std(z_up[:, intervention_dim])

            z_up_cf_t = torch.from_numpy(z_up_cf).to(device).float()

            if hasattr(model, 'g'):
                z_disease_cf = model.g(z_up_cf_t)
            else:
                z_disease_cf = z_up_cf_t  # standard model

            y_cf = model.outcome_head(z_disease_cf).squeeze(-1).detach().cpu().numpy()

            ite_pred.append(y_cf - y_factual)
            ite_true.append(ite_gt.numpy())

    ite_pred = np.concatenate(ite_pred)
    ite_true = np.concatenate(ite_true)

    return ite_pred, ite_true


def pehe(ite_true, ite_pred):
    return np.sqrt(np.mean((ite_pred - ite_true) ** 2))


def ate_error(ite_true, ite_pred):
    return np.abs(np.mean(ite_pred) - np.mean(ite_true))


def main(args):
    device = args.device

    # Load test data
    ds_test = VariantMNIST(root=args.data_root, split='test', n_samples=args.n_test, rng_seed=args.seed)
    loader = DataLoader(ToyVariantMNISTLoader(ds_test, tab_dim=args.tab_dim, site_count=args.num_sites),
                        batch_size=args.batch_size, shuffle=False)

    results = {}

    # Factorized model
    if args.ckpt_factorized:
        model_f = load_model(args.ckpt_factorized, 'factorized', device)
        print("Evaluating factorized...")
        ite_pred_f, ite_true = compute_ite(model_f, loader, device, args.upstream_dim, args.scale)
        results['factorized'] = {
            'pehe': float(pehe(ite_true, ite_pred_f)),
            'ate_error': float(ate_error(ite_true, ite_pred_f))
        }
        print(f"Factorized - PEHE: {results['factorized']['pehe']:.4f}, ATE error: {results['factorized']['ate_error']:.4f}")

    # Standard model
    if args.ckpt_standard:
        model_s = load_model(args.ckpt_standard, 'standard', device)
        print("Evaluating standard...")
        ite_pred_s, ite_true = compute_ite(model_s, loader, device, args.upstream_dim, args.scale)
        results['standard'] = {
            'pehe': float(pehe(ite_true, ite_pred_s)),
            'ate_error': float(ate_error(ite_true, ite_pred_s))
        }
        print(f"Standard - PEHE: {results['standard']['pehe']:.4f}, ATE error: {results['standard']['ate_error']:.4f}")

    # Save
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(args.out_dir, 'ite_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Evaluation complete. Results saved to {args.out_dir}/ite_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ITE on Variant MNIST")
    parser.add_argument('--ckpt_factorized', type=str, required=True)
    parser.add_argument('--ckpt_standard', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='results/ite')
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--n_test', type=int, default=2000)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--upstream_dim', type=int, default=0)
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--tab_dim', type=int, default=64)
    parser.add_argument('--num_sites', type=int, default=4)
    args = parser.parse_args()

    main(args)