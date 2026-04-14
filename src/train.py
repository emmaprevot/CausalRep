# src/train.py
"""
Training entrypoint — focused losses for the desired embedding properties.

Key losses (each tied to one of your original characteristics):
1. Shared patient info across modalities → cross-modal contrastive on z_up
2. Causal quantities (PO framework)      → structural g loss + outcome on z_disease only
3. Invariant to non-relevant interventions → orthogonality (z_up ⊥ z_disease) + site adversarial on z_disease
4. Sensitive to meaningful interventions  → correlation + direction losses (z_up change must move z_disease → y)

We removed z_obs everywhere and use ONLY z_disease for outcome prediction.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm

from src.models import FactorizedRepModel, MonolithicRepModel, orthogonality_loss, StandardMultiModalModel
from src.data.variant_mnist import VariantMNIST, ToyVariantMNISTLoader

# -----------------------
# Utilities
# -----------------------
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)

def info_nce(f1, f2, temp=0.5):
    sim = F.cosine_similarity(f1.unsqueeze(1), f2.unsqueeze(0), dim=2) / temp
    labels = torch.arange(f1.size(0), device=f1.device)
    return F.cross_entropy(sim, labels)


# -----------------------
# Dataset
# -----------------------
def get_dataloaders(cfg: Dict[str, Any], use_variant_mnist: bool = True):
    batch_size = cfg.get('batch_size', 128)
    if use_variant_mnist:
        ds_train = VariantMNIST(root=cfg.get('data_root', 'data'),
                                split='train', n_samples=cfg.get('n_train_samples', 20000),
                                rng_seed=cfg.get('seed', 42),
                                d_up=cfg.get('d_up', 4),
                                upstream_dim=cfg.get('upstream_dim', 0),
                                alpha=cfg.get('treatment_alpha', 1.0),
                                noise_std=cfg.get('noise_std', 0.1))
        ds_val = VariantMNIST(root=cfg.get('data_root', 'data'),
                              split='test', n_samples=cfg.get('n_val_samples', 4000),
                              rng_seed=cfg.get('seed', 42) + 1,
                              d_up=cfg.get('d_up', 4),
                              upstream_dim=cfg.get('upstream_dim', 0),
                              alpha=cfg.get('treatment_alpha', 1.0),
                              noise_std=cfg.get('noise_std', 0.1))

        train_ds = ToyVariantMNISTLoader(ds_train, tab_dim=cfg.get('tab_dim', 64),
                                         site_count=cfg.get('num_sites', 4),
                                         include_upstream=True, include_treatment=True)
        val_ds = ToyVariantMNISTLoader(ds_val, tab_dim=cfg.get('tab_dim', 64),
                                       site_count=cfg.get('num_sites', 4),
                                       include_upstream=True, include_treatment=True)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        return train_loader, val_loader
    else:
        raise NotImplementedError("Implement real data loader here")


# -----------------------
# Training Loop
# -----------------------
def train(cfg: Dict[str, Any], resume: str = None, use_variant_mnist: bool = True):
    device = cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg.get('seed', 42))

    train_loader, val_loader = get_dataloaders(cfg, use_variant_mnist)

    model_type = cfg.get('model_type', 'factorized').lower()

    # Model
    if model_type == 'factorized':
        model = FactorizedRepModel(
            tab_in=cfg.get('tab_dim', 64),
            img_ch=3,
            feat_img=cfg.get('feat_img', 512),
            feat_tab=cfg.get('feat_tab', 64),
            z_dim=cfg.get('z_dim', 64),
            num_sites=cfg.get('num_sites', 4)
        )
    elif model_type == 'monolithic':
        model = MonolithicRepModel(
            tab_in=cfg.get('tab_dim', 64),
            img_ch=3,
            feat_img=cfg.get('feat_img', 512),
            feat_tab=cfg.get('feat_tab', 64),
            z_block_dim=cfg.get('z_dim', 64),
            num_sites=cfg.get('num_sites', 4)
        )
    elif model_type == 'standard':          # ← NEW
        model = StandardMultiModalModel(
            tab_in=cfg.get('tab_dim', 64),
            img_ch=3,
            feat_img=cfg.get('feat_img', 512),
            feat_tab=cfg.get('feat_tab', 64),
            z_dim=cfg.get('z_dim', 64),
            num_sites=cfg.get('num_sites', 4)
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get('lr', 1e-4))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.get('lr_step', 20), gamma=0.5)

    # Loss weights
    lambda_g = float(cfg.get('lambda_g', 400.0))
    lambda_ortho = float(cfg.get('lambda_ortho', 0.5))
    lambda_site_adv = float(cfg.get('lambda_site_adv', 2.0))
    lambda_corr = float(cfg.get('lambda_corr', 1.0))
    lambda_dir = float(cfg.get('lambda_dir', 1.0))
    lambda_contrast = float(cfg.get('lambda_contrast', 0.3))

    # === Create run directory for saving ===
    base_ckpt_dir = Path(cfg.get('ckpt_dir', 'ckpts'))  # default 'ckpts'
    run_dir = base_ckpt_dir 
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints and metrics will be saved to: {run_dir.absolute()}")

    for epoch in range(cfg.get('epochs', 50)):
        model.train()
        epoch_losses = {'total': [], 'out': [], 'g': [], 'ortho': [], 'site_adv': [],
                        'corr': [], 'dir': [], 'contrast': [], 'var_pred': [], 'recon_g': [], 'contrast_pert': []}

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch in pbar:
            img, tab, y, site, U, T, ite = batch
            img = img.to(device)
            tab = tab.to(device)
            y = y.to(device)
            site = site.to(device).long()

            out = model(img=img, tab=tab, grl_lambda=lambda_site_adv)

            loss_out = F.mse_loss(out['y_hat'], y)  #MSE between predicted ŷ and true y (main supervised objective)

            loss_site_adv = F.cross_entropy(out['site_dis_logits'], site) # Adversarial cross-entropy on site prediction from z_disease (or φ) → invariance to scanner/site


            # Core losses always present (fair comparison on shared info + invariance)
            total_loss = loss_out + lambda_site_adv * loss_site_adv

            epoch_losses['out'].append(loss_out.item())
            epoch_losses['site_adv'].append(loss_site_adv.item())

            # === Structured-only losses (your innovation) ===
            if model_type in ['factorized', 'monolithic']:
                loss_g = F.mse_loss(out['z_disease_pred'], out['z_disease']) # MSE( g(z_up), z_disease ) → forces z_up to causally determine z_disease
                loss_ortho = orthogonality_loss(out['z_up'], out['z_disease']) # Orthogonality penalty between z_up and z_disease → selective invariance

                z_dis_mean = out['z_disease'].mean(dim=1)
                corr = torch.corrcoef(torch.stack([z_dis_mean, y]))[0, 1]
                loss_corr = -corr.clamp(-1.0, 1.0) # Negative correlation(z_disease_mean, y) → pushes disease rep to be predictive of outcome

                z_up_high = out['z_up'] + 0.3 * out['z_up'].std(dim=1, keepdim=True)
                z_up_low  = out['z_up'] - 0.3 * out['z_up'].std(dim=1, keepdim=True)
                y_high = model.outcome_head(model.g(z_up_high)).squeeze(-1)
                y_low  = model.outcome_head(model.g(z_up_low)).squeeze(-1)
                loss_dir = F.relu(y_low - y_high).mean() # ReLU(y_low - y_high) after intervening up/down on z_up → directionality/sensitivity

                loss_contrast = info_nce(out['z_up'], out['z_disease_pred']) #InfoNCE between z_up and g(z_up) → shared patient info across modalities

                total_loss += (lambda_g * loss_g +
                            lambda_ortho * loss_ortho +
                            lambda_corr * loss_corr +
                            lambda_dir * loss_dir +
                            lambda_contrast * loss_contrast)
                
                # 1. Variance preservation on predicted z_disease (prevent collapse)
                var_zd_pred = torch.var(out['z_disease_pred'], dim=0).mean() + 1e-8
                loss_var_pred = -var_zd_pred * cfg.get('lambda_var_pred', 10.0)
                total_loss += loss_var_pred

                # 2. Reconstruction-like loss (force g(z_up) close to actual z_disease but with variance)
                loss_recon_g = F.mse_loss(out['z_disease_pred'], out['z_disease']) * cfg.get('lambda_recon_g', 0.5)
                total_loss += loss_recon_g

                # Contrastive between original and slightly perturbed z_disease
                z_up_pert = out['z_up'] + cfg.get('lambda_perturb', 0.12) * torch.randn_like(out['z_up'])
                z_d_pert = model.g(z_up_pert)
                loss_contrast_pert = info_nce(out['z_disease_pred'], z_d_pert) * cfg.get('lambda_contrast_pert', 0.6)

                total_loss += loss_contrast_pert
                

                epoch_losses['g'].append(loss_g.item())
                epoch_losses['ortho'].append(loss_ortho.item())
                epoch_losses['corr'].append(loss_corr.item())
                epoch_losses['dir'].append(loss_dir.item())
                epoch_losses['contrast'].append(loss_contrast.item())
                epoch_losses['var_pred'].append(loss_var_pred.item())
                epoch_losses['recon_g'].append(loss_recon_g.item())
                epoch_losses['contrast_pert'].append(loss_contrast_pert.item())
                    
            # For standard model: 
            if model_type == 'standard':
                pass

            epoch_losses['total'].append(total_loss.item())

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            pbar.set_postfix({k: f"{np.mean(v):.4f}" for k, v in epoch_losses.items()})

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                img, tab, y, site, _, _, _ = batch
                img = img.to(device)
                tab = tab.to(device)
                y = y.to(device)
                out = model(img=img, tab=tab, grl_lambda=0.0)
                val_loss += F.mse_loss(out['y_hat'], y).item()
        val_loss /= len(val_loader)

        # === SAVE CHECKPOINT AND METRICS ===
        ckpt_path = run_dir / f"ckpt_epoch{epoch}.pth"
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optim_state': optimizer.state_dict(),
            'cfg': cfg,
        }, ckpt_path)

        metrics = {
            'epoch': epoch,
            'train_total': float(np.mean(epoch_losses['total'])),
            'val_out': float(val_loss),
            'g': float(np.mean(epoch_losses['g'])),
            'ortho': float(np.mean(epoch_losses['ortho'])),
            'corr': float(np.mean(epoch_losses['corr'])),
            'var_pred': float(np.mean(epoch_losses['var_pred'])),
            'recon_g': float(np.mean(epoch_losses['recon_g'])),
            'contrast_pert': float(np.mean(epoch_losses['contrast_pert']))
        }
        metrics_path = run_dir / f"metrics_epoch{epoch}.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        print(f"Epoch {epoch+1:3d} | train_total={metrics['train_total']:.4f} "
              f"| val_out={metrics['val_out']:.4f} | g={metrics['g']:.4f} "
              f"| ortho={metrics['ortho']:.4f} | corr={metrics['corr']:.4f} "
              f"| saved to {ckpt_path}")
        
        print(f"  var_pred={np.mean(epoch_losses['var_pred']):.4f}  recon_g={np.mean(epoch_losses['recon_g']):.4f}  contrast_pert={np.mean(epoch_losses['contrast_pert']):.4f}")

    print(f"Training finished! All checkpoints and metrics saved in: {run_dir}")


# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--use_variant_mnist', action='store_true')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cfg['use_variant_mnist'] = args.use_variant_mnist
    train(cfg, use_variant_mnist=args.use_variant_mnist)