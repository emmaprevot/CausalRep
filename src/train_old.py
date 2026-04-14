# src/train.py
"""
Training entrypoint for the factorized representation project.

Usage examples:
  # Variant MNIST demo
  python -m src.train --config configs/default.yaml --use_variant_mnist

  # Specify a config file and run
  python -m src.train --config configs/my_experiment.yaml --use_variant_mnist

Notes:
 - This script expects `src.models` and `src.data.variant_mnist` to be present.
 - To plug a real dataset (ADNI/UKB/NO.MS), implement a loader that returns
   (img_tensor, tab_tensor, y_tensor, site_tensor) in `get_dataset`.
"""

import os
import json
import time
import random
import argparse
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
import time
from pathlib import Path
import uuid

# local imports (ensure pythonpath includes repo root or run via `python -m src.train`)
from src.models_old import FactorizedRepModel, orthogonality_loss, MonolithicRepModel
from src.data.variant_mnist import VariantMNIST, ToyVariantMNISTLoader

# Optional: wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except Exception:
    WANDB_AVAILABLE = False

# -----------------------
# Utilities
# -----------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def save_checkpoint(state: dict, ckpt_dir: str, epoch: int):
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    path = Path(ckpt_dir) / f"ckpt_epoch{epoch}.pth"
    torch.save(state, str(path))
    return str(path)

def load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model_state'])
    if optimizer is not None and 'optim_state' in ckpt:
        optimizer.load_state_dict(ckpt['optim_state'])
    return ckpt

def info_nce(f1, f2, temp=0.5):
    sim = F.cosine_similarity(f1.unsqueeze(1), f2.unsqueeze(0), dim=2) / temp
    labels = torch.arange(f1.size(0), device=f1.device)
    return F.cross_entropy(sim, labels)

# -----------------------
# Dataset / DataLoader selector
# -----------------------

    

def get_dataloaders(cfg: Dict[str, Any], use_variant_mnist: bool = False):
    """
    Returns train_loader, val_loader
    For now: variant_mnist demo or placeholder for user to plug real datasets.
    """

    print("Preparing dataloaders...")
    batch_size = cfg.get('batch_size', 128)
    data_root = cfg.get('data_root', 'data')

    if use_variant_mnist:
        print("Using VariantMNIST synthetic demo dataset.")
        n_train = int(cfg.get('n_train_samples', 10000))
        n_val = int(cfg.get('n_val_samples', 2000))
        rng_seed = int(cfg.get('rng_seed', 0))
        # dataset params (can be overridden in cfg)
        d_up = int(cfg.get('d_up', 4))
        upstream_dim = int(cfg.get('upstream_dim', 0))
        alpha = float(cfg.get('treatment_alpha', 1.0))
        noise_std = float(cfg.get('noise_std', 0.1))
        use_flat_tab = bool(cfg.get('use_flat_tab', False))

        ds_train = VariantMNIST(root=data_root, split='train', n_samples=n_train, rng_seed=rng_seed,
                                d_up=d_up, upstream_dim=upstream_dim, alpha=alpha, noise_std=noise_std)
        ds_val   = VariantMNIST(root=data_root, split='test',  n_samples=n_val, rng_seed=(rng_seed+1),
                                d_up=d_up, upstream_dim=upstream_dim, alpha=alpha, noise_std=noise_std)

        # ToyVariantMNISTLoader: if use_flat_tab True, tab comes from fashion patch (legacy).
        # Otherwise default tab is [U, site] (length = d_up + 1).
        train_ds = ToyVariantMNISTLoader(
            ds_train,
            tab_dim=int(cfg.get('tab_dim', 64)),
            site_count=int(cfg.get('num_sites', 4)),
            use_flat_tab=use_flat_tab,
            include_upstream=True
        )
        val_ds = ToyVariantMNISTLoader(
            ds_val,
            tab_dim=int(cfg.get('tab_dim', 64)),
            site_count=int(cfg.get('num_sites', 4)),
            use_flat_tab=use_flat_tab,
            include_upstream=True
        )

        print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

        # pin_memory only when using CUDA (avoid warnings on CPU/MPS)
        device = cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        pin_memory = True if ('cuda' in device.lower()) else False
        num_workers = int(cfg.get('num_workers', 4)) if pin_memory else int(cfg.get('num_workers', 0))

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=max(0, int(cfg.get('val_num_workers', 2))), pin_memory=pin_memory)

        print("Dataloaders ready.")
        return train_loader, val_loader
    else:
        raise NotImplementedError("No real dataset loader implemented in this script. "
                                  "Please implement a loader for ADNI/UKB/NO.MS that returns "
                                  "(img_tensor, tab_tensor, y_tensor, site_tensor).")

# -----------------------
# Metrics / Evaluation
# -----------------------
def compute_site_accuracy(logits: torch.Tensor, site_labels: torch.Tensor) -> float:
    print("Computing site accuracy...")
    preds = logits.argmax(dim=1)
    correct = (preds == site_labels).float().mean().item()
    return float(correct)

def evaluate_model(model: nn.Module, dataloader: DataLoader, device: str):
    print("Evaluating model...")
    model.eval()
    losses = []
    site_acc_obs = []
    site_acc_dis = []
    with torch.no_grad():
        for batch in dataloader:
            # batch expected: (img_colored, tab_flat, y, site)
            print("Processing batch...")
            img, tab, y, site = batch
            img = img.to(device); tab = tab.to(device); y = y.to(device); site = site.to(device).long()
            out = model(img=img, tab=tab, grl_lambda=1.0)
            # outcome loss (MSE as generic)
            loss_out = nn.functional.mse_loss(out['y_hat'], y)
            losses.append(float(loss_out.item()))
            # site acc
            acc_obs = compute_site_accuracy(out['site_obs_logits'].cpu(), site.cpu())
            acc_dis = compute_site_accuracy(out['site_dis_logits'].cpu(), site.cpu())
            site_acc_obs.append(acc_obs); site_acc_dis.append(acc_dis)
            print(f"Batch done. Loss: {loss_out.item():.4f}, Site Acc Obs: {acc_obs:.3f}, Site Acc Dis: {acc_dis:.3f}")
    stats = {
        'val_loss_out': float(np.mean(losses)),
        'site_acc_obs': float(np.mean(site_acc_obs)),
        'site_acc_dis': float(np.mean(site_acc_dis))
    }
    return stats

# -----------------------
# Training loop
# -----------------------
def train(cfg: Dict[str, Any], resume: Optional[str] = None, use_variant_mnist: bool = False):
    device = cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    seed = int(cfg.get('seed', 42))
    set_seed(seed)

    print(f"Using device: {device}, seed: {seed}")

    # dataloaders
    train_loader, val_loader = get_dataloaders(cfg, use_variant_mnist=use_variant_mnist)

    print(f"Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")

    # model
    # --- determine tab_dim dynamically from one batch sample to avoid mismatch with dataset ---
    # get one batch from train_loader to inspect tab dimension (safe because DataLoader created above)
    try:
        sample_batch = next(iter(train_loader))
        # batch layout: (img, tab, y, site) in default training mode
        sample_tab = sample_batch[1]
        inferred_tab_dim = int(sample_tab.shape[1]) if sample_tab.ndim == 2 else int(sample_tab.numel())
    except Exception:
        # fallback to config or default
        inferred_tab_dim = int(cfg.get('tab_dim', cfg.get('feat_tab', 64)))

    print(f"Inferred tab_dim from dataset: {inferred_tab_dim}")
    tab_dim = inferred_tab_dim

    #tab_dim = int(cfg.get('tab_dim', cfg.get('feat_tab', 128)))
    model_type = cfg.get('model_type', 'factorized').lower().strip()

    if model_type == 'factorized':
        model = FactorizedRepModel(tab_in=tab_dim,
                               img_ch=3,
                               feat_img=int(cfg.get('feat_img', 512)),
                               feat_tab=int(cfg.get('feat_tab', tab_dim)),  # internal feature dim can equal tab_dim or be different
                               z_dim=int(cfg.get('z_dim', 64)),
                               num_sites=int(cfg.get('num_sites', 4)))
    elif model_type == 'monolithic':
        # monolithic: set z_block_dim to be same as factorized z_dim so total capacity matches
        z_block = int(cfg.get('z_dim', 64))
        model = MonolithicRepModel(tab_in=tab_dim,
                                   img_ch=3,
                                   feat_img=int(cfg.get('feat_img', 512)),
                                   feat_tab=int(cfg.get('feat_tab', 128)),
                                   z_block_dim=z_block,
                                   num_sites=int(cfg.get('num_sites', 4)))
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    

    model.to(device)

    print("Model initialized.")

    # optimizer
    lr = cfg.get('lr', 1e-3)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.get('lr_step', 20), gamma=0.5)

    print("Optimizer and scheduler set.")

    start_epoch = 0
    if resume:
        ckpt = load_checkpoint(resume, model, optimizer)
        start_epoch = ckpt.get('epoch', 0) + 1
        print(f"Resumed from {resume} at epoch {start_epoch}")

    print("Starting training loop...")
    # optional wandb
    use_wandb = cfg.get('use_wandb', False) and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(project=cfg.get('wandb_project', 'rep-causal-rep'), config=cfg)
        wandb.watch(model, log='gradients', log_freq=100)

    print("Wandb initialized:", use_wandb)

    # --- add near top of train(), after cfg and before training loop ---
    base_ckpt_dir = Path(cfg.get('ckpt_dir', 'ckpts'))

    # build a descriptive run id: modeltype_seed_timestamp-uuidshort
    model_type = cfg.get('model_type', 'factorized')
    run_id = f"{model_type}"

    # create run directory
    run_dir = base_ckpt_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # override ckpt_dir for downstream code to use
    ckpt_dir = str(run_dir)

    print(f"Checkpoints and metrics will be stored in: {ckpt_dir}")

    num_epochs = int(cfg.get('epochs', 10))
    lambda_g = float(cfg.get('lambda_g', 1.0))
    lambda_ortho = float(cfg.get('lambda_ortho', 1.0))
    lambda_site_adv = float(cfg.get('lambda_site_adv', 1.0))

    print("Starting training", {"device": device, "epochs": num_epochs, "lr": lr})
    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_losses = []
        epoch_out_losses = []
        epoch_g_losses = []
        epoch_ortho_losses = []
        epoch_site_pos_losses = []
        epoch_site_adv_losses = []
        epoch_corr_losses = []
        epoch_corr_g_losses = []
        epoch_dir_losses = []
        epoch_contrast_g_losses = []
        epoch_spars_up_losses = []
        epoch_u_losses = []
        epoch_spars_g_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", ncols=120)
        for batch in pbar:
            img, tab, y, site = batch
            img = img.to(device); tab = tab.to(device); y = y.to(device); site = site.to(device).long()
            out = model(img=img, tab=tab, grl_lambda=lambda_site_adv)

            
            z_dis_mean = out['z_disease'].mean(dim=1)  # (B,)
            corr_dis_y = torch.corrcoef(torch.stack([z_dis_mean, y]))[0, 1]
            z_dis_pred_mean = out['z_disease_pred'].mean(dim=1)
            corr_g_y = torch.corrcoef(torch.stack([z_dis_pred_mean, y]))[0, 1]

            # losses
            loss_out = nn.functional.mse_loss(out['y_hat'], y)
            loss_site_pos = nn.functional.cross_entropy(out['site_obs_logits'], site)
            # adversarial site loss: cross-entropy on site_dis_logits (GRL flips grads)
            loss_site_adv = nn.functional.cross_entropy(out['site_dis_logits'], site)
            loss_g = nn.functional.mse_loss(out['z_disease_pred'], out['z_disease'])
            loss_ortho = orthogonality_loss(out['z_disease'], out['z_obs']) + orthogonality_loss(out['z_disease'], out['z_up'])
            # Encourage z_disease to positively correlate with y
            loss_corr = -0.5 * corr_dis_y.clamp(-1.0, 1.0)  # push toward +1.0
            loss_corr_g = -0.3 * corr_g_y.clamp(-1.0, 1.0)

            # Direction: high z_up → high z_disease → high y (mediated)
            z_up_std = out['z_up'].std(dim=1, keepdim=True)
            z_up_high = out['z_up'] + 0.5 * z_up_std
            z_up_low = out['z_up'] - 0.5 * z_up_std
            z_dis_high = model.g(z_up_high)
            z_dis_low = model.g(z_up_low)
            y_high_med = model.outcome_head(torch.cat([z_dis_high, z_up_high * 0], dim=1)).squeeze()  # mediated only
            y_low_med = model.outcome_head(torch.cat([z_dis_low, z_up_low * 0], dim=1)).squeeze()
            loss_dir = F.relu(y_low_med - y_high_med).mean()  # penalize inversion

            # Simple InfoNCE 
            z_dis_pred_mean = out['z_disease_pred'].mean(dim=1).unsqueeze(1)
            y_norm = y.unsqueeze(1) / (y.std() + 1e-5)
            loss_contrast_g = info_nce(z_dis_pred_mean, y_norm)

            loss_spars_up = 0.0
            for name, p in model.outcome_head.named_parameters():
                if 'weight' in name:
                    p_up = p[:, model.z_dim:]  # z_up slice
                    loss_spars_up += p_up.abs().sum()

            loss_spars_g = sum(p.abs().sum() for p in model.g.parameters())

            # Aux upstream reconstruction (if U in batch)
            if len(batch) >= 5:  # (img, tab, y, site, U, ...)
                U = batch[4].to(device)
                u_hat = model.z_up_head(out['z_up'])
                loss_u = F.mse_loss(u_hat, U)
            else:
                loss_u = torch.tensor(0.0, device=device)

            # total (weights configurable)
            total_loss = loss_out + 0.5 * loss_site_pos + lambda_site_adv * loss_site_adv + lambda_g * loss_g + lambda_ortho * loss_ortho + loss_corr + loss_corr_g + 1.0 * loss_dir + 0.4 * loss_contrast_g + 0.05 * loss_spars_up + 0.5 * loss_u + 0.01 * loss_spars_g

            print("Computed losses:", {
                "total_loss": total_loss.item(),
                "loss_out": loss_out.item(),
                "loss_site_pos": loss_site_pos.item(),
                "loss_site_adv": loss_site_adv.item(),
                "loss_g": loss_g.item(),
                "loss_ortho": loss_ortho.item(),
                'loss_corr': loss_corr.item(),
                'loss_corr_g': loss_corr_g.item(),
                'loss_dir': loss_dir.item(),
                'loss_contrast_g': loss_contrast_g.item(),
                'loss_spars_up': loss_spars_up.item(),
                'loss_u': loss_u.item(),
                'loss_spars_g': loss_spars_g.item()
            })

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_losses.append(float(total_loss.item()))
            epoch_out_losses.append(float(loss_out.item()))
            epoch_g_losses.append(float(loss_g.item()))
            epoch_ortho_losses.append(float(loss_ortho.item()))
            epoch_site_pos_losses.append(float(loss_site_pos.item()))
            epoch_site_adv_losses.append(float(loss_site_adv.item()))
            epoch_corr_losses.append(float(loss_corr.item()))   
            epoch_corr_g_losses.append(float(loss_corr_g.item()))
            epoch_dir_losses.append(float(loss_dir.item()))
            epoch_contrast_g_losses.append(float(loss_contrast_g.item()))
            epoch_spars_up_losses.append(float(loss_spars_up.item()))
            epoch_u_losses.append(float(loss_u.item()))
            epoch_spars_g_losses.append(float(loss_spars_g.item()))

            pbar.set_postfix({
                'tot': f"{np.mean(epoch_losses):.4f}",
                'out': f"{np.mean(epoch_out_losses):.4f}",
                'g': f"{np.mean(epoch_g_losses):.4f}",
                'ortho': f"{np.mean(epoch_ortho_losses):.4f}",
                'corr': f"{np.mean(epoch_corr_losses):.4f}",
                'dir': f"{np.mean(epoch_dir_losses):.4f}",
                'contrast_g': f"{np.mean(epoch_contrast_g_losses):.4f}",
                'spars_up': f"{np.mean(epoch_spars_up_losses):.4f}",
                'spars_g': f"{np.mean(epoch_spars_g_losses):.4f}",
                'u': f"{np.mean(epoch_u_losses):.4f}"
            })

        scheduler.step()

        # validation / diagnostics
        val_stats = evaluate_model(model, val_loader, device=device)
        metrics = {
            'epoch': epoch,
            'train_loss': float(np.mean(epoch_losses)),
            'train_out_loss': float(np.mean(epoch_out_losses)),
            'train_g_loss': float(np.mean(epoch_g_losses)),
            'train_ortho_loss': float(np.mean(epoch_ortho_losses)),
            'train_corr_loss': float(np.mean(epoch_corr_losses)),
            'train_dir_loss': float(np.mean(epoch_dir_losses)),
            'train_contrast_g_loss': float(np.mean(epoch_contrast_g_losses)),
            'train_spars_up_loss': float(np.mean(epoch_spars_up_losses)),
            'train_spars_g_loss': float(np.mean(epoch_spars_g_losses)),
            'train_u_loss': float(np.mean(epoch_u_losses)),
            'val_loss_out': val_stats['val_loss_out'],
            'val_site_acc_obs': val_stats['site_acc_obs'],
            'val_site_acc_dis': val_stats['site_acc_dis'],
            'lr': float(optimizer.param_groups[0]['lr'])
        }

        # save checkpoint
        ckpt_path = save_checkpoint({'model_state': model.state_dict(),
                                     'optim_state': optimizer.state_dict(),
                                     'cfg': cfg,
                                     'epoch': epoch}, ckpt_dir, epoch)
        metrics['ckpt_path'] = ckpt_path

        print("Saved checkpoint to", ckpt_path)
        # save metrics json
        metrics_path = Path(ckpt_dir) / f"metrics_epoch{epoch}.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        # wandb log
        if use_wandb:
            wandb.log(metrics)

        # print summary
        print(f"Epoch {epoch+1} summary: train_loss={metrics['train_loss']:.4f}, val_loss_out={metrics['val_loss_out']:.4f}, val_site_obs_acc={metrics['val_site_acc_obs']:.3f}, val_site_dis_acc={metrics['val_site_acc_dis']:.3f}")

    print("Training complete. Checkpoints saved to", ckpt_dir)
    if use_wandb:
        wandb.finish()

# -----------------------
# CLI
# -----------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='YAML config path')
    parser.add_argument('--use_variant_mnist', action='store_true', help='Run demo on VariantMNIST synthetic dataset')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    return parser.parse_args()

def load_config(path: str) -> Dict[str, Any]:
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg

if __name__ == "__main__":
    print("Starting training script")
    args = parse_args()
    print("Loading config from", args.config)
    cfg = load_config(args.config)
    # override config flag if passed
    cfg['use_variant_mnist'] = args.use_variant_mnist
    try:
        print("Beginning training with config:", cfg)
        train(cfg, resume=args.resume, use_variant_mnist=args.use_variant_mnist)
    except NotImplementedError as e:
        print("Dataset loader not implemented for chosen configuration. Details:", str(e))
        raise