"""
Counterfactual intervention experiment for factorized vs standard models.

Usage:
    python -m src.counterfactuals \
        --ckpt ckpts/2heads_factorized/ckpt_epoch49.pth \
        --model_type factorized \
        --multi_dim --mediation_test --out_dir results/2heads/factorized
"""

import argparse
import os
from pathlib import Path
import json
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.data.variant_mnist import VariantMNIST, ToyVariantMNISTLoader
from src.models import FactorizedRepModel, MonolithicRepModel, StandardMultiModalModel

import math


# -----------------------
# Model loading
# -----------------------
def load_model(ckpt_path: str, model_type: str, tab_dim: int, device: str = "cpu", **model_kwargs):
    ckpt = torch.load(ckpt_path, map_location=device)
    saved_cfg = ckpt.get('cfg', {})

    # Force-read critical dims from checkpoint
    z_dim_actual = saved_cfg.get('z_dim', model_kwargs.get('z_dim', 64))
    tab_in_actual = saved_cfg.get('tab_dim', saved_cfg.get('tab_in', tab_dim))
    if tab_in_actual is None:
        tab_in_actual = 64

    if z_dim_actual != model_kwargs.get('z_dim', 64):
        print(f"Warning: Using saved z_dim={z_dim_actual} instead of passed {model_kwargs.get('z_dim')}")

    model_type = model_type.lower()

    if model_type == "factorized":
        model = FactorizedRepModel(
            tab_in=tab_in_actual,
            img_ch=model_kwargs.get('img_ch', 3),
            feat_img=saved_cfg.get('feat_img', model_kwargs.get('feat_img', 512)),
            feat_tab=saved_cfg.get('feat_tab', model_kwargs.get('feat_tab', 64)),
            z_dim=z_dim_actual,                  # ← use saved value!
            num_sites=saved_cfg.get('num_sites', model_kwargs.get('num_sites', 4))
        )
    elif model_type == "monolithic":
        model = MonolithicRepModel(
            tab_in=tab_in_actual,
            img_ch=model_kwargs.get('img_ch', 3),
            feat_img=saved_cfg.get('feat_img', model_kwargs.get('feat_img', 512)),
            feat_tab=saved_cfg.get('feat_tab', model_kwargs.get('feat_tab', 64)),
            z_block_dim=saved_cfg.get('z_dim', model_kwargs.get('z_dim', 64)),
            num_sites=saved_cfg.get('num_sites', model_kwargs.get('num_sites', 4))
        )
    elif model_type == "standard":
        model = StandardMultiModalModel(
            tab_in=tab_in_actual,
            img_ch=model_kwargs.get('img_ch', 3),
            feat_img=saved_cfg.get('feat_img', model_kwargs.get('feat_img', 512)),
            feat_tab=saved_cfg.get('feat_tab', model_kwargs.get('feat_tab', 64)),
            z_dim=z_dim_actual,                  # ← use saved value!
            num_sites=saved_cfg.get('num_sites', model_kwargs.get('num_sites', 4))
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()
    return model


# -----------------------
# Utilities
# -----------------------
def get_sample_batch(loader: DataLoader, n_samples: int) -> List[Tuple]:
    collected = []
    for batch in loader:
        img_b, tab_b, y_b, site_b, *_ = batch  # ignore extra fields
        B = img_b.shape[0]
        for i in range(B):
            collected.append((img_b[i:i+1], tab_b[i:i+1], y_b[i:i+1], site_b[i:i+1]))
            if len(collected) >= n_samples:
                return collected
    return collected


def select_top_upstream_dims(model: torch.nn.Module,
                             samples: List[Tuple],
                             delta_frac: float = 0.1,
                             top_k: int = 3,
                             device: str = "cpu",
                             model_type: str = "factorized") -> np.ndarray:
    probe_n = min(20, len(samples),)
    zups = []
    for i in range(probe_n):
        img, tab, y, site = samples[i]
        with torch.no_grad():
            out = model(img=img.to(device), tab=tab.to(device), grl_lambda=0.0)
            z_up = out['z_up'].detach().cpu().numpy()[0]
            zups.append(z_up)
    zups = np.stack(zups, axis=0)
    stds = np.std(zups, axis=0) + 1e-12
    d_up = zups.shape[1]

    sensitivities = np.zeros(d_up, dtype=float)
    for dim in range(d_up):
        delta = float(delta_frac * stds[dim])
        if delta == 0.0:
            continue
        diffs = []
        for i in range(probe_n):
            img, tab, y, site = samples[i]
            with torch.no_grad():
                out = model(img=img.to(device), tab=tab.to(device), grl_lambda=0.0)
                z_up_orig = out['z_up'].detach().cpu()
                z_up_eps = z_up_orig.clone()
                z_up_eps[0, dim] += delta

                if hasattr(model, 'g') and model_type != "standard":
                    z_disease_eps = model.g(z_up_eps.to(device)).detach().cpu()
                else:
                    z_disease_eps = z_up_eps  # standard model intervenes on phi

                z_disease_orig = out['z_disease'].detach().cpu()
                diffs.append(float(torch.norm(z_disease_eps - z_disease_orig).item()))
        sensitivities[dim] = float(np.mean(diffs))

    idxs = np.argsort(-sensitivities)[:top_k]
    return idxs


# -----------------------
# Core CF computation
# -----------------------
def compute_cf_curves(model: torch.nn.Module,
                      samples: List[Tuple],
                      upstream_index: int = None,
                      eps_grid: np.ndarray = None,
                      device: str = "cpu",
                      multi_dim: bool = False,
                      mask: str = None,
                      model_type: str = "factorized") -> Dict[str, Any]:

    device = device or "cpu"
    n_samples = len(samples)

    # Get actual z_dim from the loaded model (this is the source of truth)
    z_dim = model.z_dim if hasattr(model, 'z_dim') else 64
    print(f"Using z_dim = {z_dim} from loaded model")

    # Collect stats
    z_up_list = []
    z_disease_list = []
    y_hat_list = []
    y_true_list = []

    with torch.no_grad():
        for (img, tab, y, site) in samples:
            out = model(img=img.to(device), tab=tab.to(device), grl_lambda=0.0)
            z_up_list.append(out['z_up'].detach().cpu().numpy()[0])
            z_disease_list.append(out['z_disease'].detach().cpu().numpy()[0])
            y_hat_list.append(float(out['y_hat'].detach().cpu().numpy()[0]))
            y_true_list.append(float(y.detach().cpu().numpy()[0]))

    z_up_arr = np.stack(z_up_list, axis=0)
    d_up = z_up_arr.shape[1]
    print(f"Actual d_up from data: {d_up} (should match z_dim={z_dim})")

    # Select dims
    if upstream_index is None:
        selected_dims = select_top_upstream_dims(model, samples, top_k=3, device=device)
    else:
        selected_dims = np.array([upstream_index] if isinstance(upstream_index, int) else upstream_index)

    # eps grids (scale by actual std)
    stds = np.std(z_up_arr, axis=0) + 1e-12
    eps_grids = []
    for dim in selected_dims:
        s = float(stds[dim])
        grid = np.linspace(-3.0 * s, 3.0 * s, 25)
        eps_grids.append(grid)

    results = {'dims': selected_dims.tolist(), 'eps_grids': [g.tolist() for g in eps_grids], 'samples': []}

    for si, (img, tab, y, site) in enumerate(samples):
        img = img.to(device)
        tab = tab.to(device)
        base_z_up = z_up_arr[si].copy()
        base_z_disease = z_disease_list[si].copy()
        base_yhat = y_hat_list[si]

        per_sample = {'y_true': y_true_list[si], 'base_yhat': base_yhat, 'dims': []}
        per_sample['z_up'] = base_z_up.tolist()
        per_sample['z_disease'] = base_z_disease.tolist()

        for dim_idx, dim in enumerate(selected_dims):
            grid = eps_grids[dim_idx]
            y_cf_list = []
            norm_disease_list = []
            causal_gain_list = []

            for eps in grid:
                z_up_cf = base_z_up.copy()
                if multi_dim:
                    for d in selected_dims:
                        z_up_cf[d] += float(eps)
                else:
                    z_up_cf[dim] += float(eps)

                z_up_cf_t = torch.from_numpy(z_up_cf).unsqueeze(0).to(device).float()

                with torch.no_grad():
                    if hasattr(model, 'g') and model_type != "standard":
                        z_disease_cf_t = model.g(z_up_cf_t)
                    else:
                        z_disease_cf_t = z_up_cf_t

                    # Masking (if requested)
                    # mask='z_disease': ablate disease signal (tests direct path bypassing z_disease → should be ~0)
                    # mask='z_up': freeze z_disease at factual value (blocks z_up→g→z_disease transmission → causal gain ~0)
                    if mask == 'z_disease':
                        z_disease_cf_t = torch.zeros_like(z_disease_cf_t)
                    elif mask == 'z_up':
                        z_disease_cf_t = torch.from_numpy(base_z_disease.copy()).unsqueeze(0).to(device).float()

                    # Outcome prediction — use correct input size
                    if model_type == "standard":
                        # Standard model: outcome_head takes phi (z_dim)
                        y_cf_t = model.outcome_head(z_disease_cf_t)
                    else:
                        # Factorized: outcome_head takes z_disease (z_dim)
                        # We do NOT concat z_up anymore — this was the bug!
                        y_cf_t = model.outcome_head(z_disease_cf_t)

                    y_cf = float(y_cf_t.squeeze(-1).detach().cpu().numpy()[0])

                    z_disease_cf = z_disease_cf_t.detach().cpu().numpy()[0]
                    disease_norm_change = float(np.linalg.norm(z_disease_cf - base_z_disease) + 1e-6)
                    causal_gain = float((y_cf - base_yhat) / (disease_norm_change + 1e-8))

                y_cf_list.append(y_cf)
                norm_disease_list.append(disease_norm_change)
                causal_gain_list.append(causal_gain)

            # Summaries
            y_cf_arr = np.array(y_cf_list)
            norm_disease_arr = np.array(norm_disease_list)

            slope_eps = np.polyfit(grid, y_cf_arr, 1)[0] if len(grid) >= 2 else float('nan')
            slope_per_disease = np.polyfit(norm_disease_arr, y_cf_arr, 1)[0] if np.any(norm_disease_arr > 1e-12) else float('nan')

            per_dim = {
                'dim': int(dim),
                'eps_grid': grid.tolist(),
                'y_cf': y_cf_list,
                'disease_norm_change': norm_disease_list,
                'causal_gain_list': causal_gain_list,
                'slope_eps': float(slope_eps),
                'slope_per_disease': float(slope_per_disease),
                'mean_abs_causal_gain': float(np.mean(np.abs(causal_gain_list))),
                'smoothness': float(np.mean(np.abs(np.diff(y_cf_arr, n=2)))) if len(y_cf_arr) >= 3 else 0.0
            }
            per_sample['dims'].append(per_dim)

        results['samples'].append(per_sample)

    return results


# -----------------------
# Summary & Plotting (unchanged)
# -----------------------
def summarize_cf_results(cf_results: Dict[str, Any]) -> Dict[str, float]:
    samples = cf_results['samples']
    all_cg = []
    slope_per_disease_list = []
    monotonic_counts = []
    smooths = []
    for s in samples:
        for d in s['dims']:
            cg = np.array(d['causal_gain_list'])
            all_cg.extend(np.abs(cg).tolist())
            yarr = np.array(d['y_cf'])
            diffs = np.diff(yarr)
            tol = 1e-6
            monotonic = (np.all(diffs >= -tol) or np.all(diffs <= tol))
            monotonic_counts.append(1 if monotonic else 0)
            slope_per_d = d.get('slope_per_disease', float('nan'))
            if not math.isnan(slope_per_d):
                slope_per_disease_list.append(slope_per_d)
            smooths.append(d.get('smoothness', 0.0))

    metrics = {
        'n_samples': len(samples),
        'n_dims_tested': len(cf_results.get('dims', [])),
        'mean_abs_causal_gain': float(np.mean(all_cg)) if all_cg else 0.0,
        'median_abs_causal_gain': float(np.median(all_cg)) if all_cg else 0.0,
        'fraction_monotonic_eps': float(np.mean(monotonic_counts)) if monotonic_counts else 0.0,
        'mean_slope_per_disease': float(np.mean(slope_per_disease_list)) if slope_per_disease_list else float('nan'),
        'slope_variance': float(np.var(slope_per_disease_list)) if slope_per_disease_list else float('nan'),
        'mean_smoothness': float(np.mean(smooths)) if smooths else 0.0
    }
    return metrics


def plot_cf_sample(y_true: float, eps: np.ndarray, y_cf: np.ndarray, out_path: str, title: str = ""):
    plt.figure()
    plt.plot(eps, y_cf, marker='o')
    plt.axhline(y_true, color='k', linestyle='--', alpha=0.6, label='true y')
    plt.xlabel('epsilon (intervention)')
    plt.ylabel('predicted y_cf')
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# -----------------------
# CLI
# -----------------------
def main(args):
    device = args.device
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model_type} from {args.ckpt}")
    model = load_model(
        ckpt_path=args.ckpt,
        model_type=args.model_type,
        tab_dim=args.tab_dim,
        device=device,
        img_ch=args.img_ch,
        feat_img=args.feat_img,
        feat_tab=args.feat_tab,
        z_dim=args.z_dim,
        num_sites=args.num_sites
    )

    ds = VariantMNIST(root=args.data_root, split='test', n_samples=args.data_n_samples, rng_seed=args.seed)
    loader = DataLoader(ToyVariantMNISTLoader(ds, tab_dim=args.tab_dim, site_count=args.num_sites),
                        batch_size=args.batch_size, shuffle=False, num_workers=0)

    samples = get_sample_batch(loader, args.n_individuals)

    eps_grid = np.linspace(args.eps_min, args.eps_max, args.n_eps)

    top_dims = select_top_upstream_dims(model, samples, top_k=args.top_k, device=device, model_type=args.model_type.lower())
    print("Top sensitive upstream dims:", top_dims)

    print("Computing counterfactuals...")
    cf_results = compute_cf_curves(
        model, samples,
        upstream_index=args.upstream_index,
        eps_grid=eps_grid,
        device=device,
        multi_dim=args.multi_dim,
        mask=None,
        model_type=args.model_type.lower()
    )

    metrics = summarize_cf_results(cf_results)
    print("CF metrics:", metrics)

    # Save
    json.dump(metrics, open(os.path.join(args.out_dir, f"cf_metrics_{args.model_type}.json"), "w"), indent=2)
    json.dump(cf_results, open(os.path.join(args.out_dir, f"cf_results_{args.model_type}.json"), "w"), indent=2)

    if args.mediation_test:
        print("Running mediation test...")
        cf_direct = compute_cf_curves(model, samples, upstream_index=int(top_dims[0]), eps_grid=eps_grid,
                                      device=device, mask='z_disease', model_type=args.model_type.lower())
        cf_mediated = compute_cf_curves(model, samples, upstream_index=int(top_dims[0]), eps_grid=eps_grid,
                                        device=device, mask='z_up', model_type=args.model_type.lower())

        m_direct = summarize_cf_results(cf_direct)
        m_mediated = summarize_cf_results(cf_mediated)
        mediation_ratio = m_mediated['mean_abs_causal_gain'] / metrics['mean_abs_causal_gain'] if metrics['mean_abs_causal_gain'] != 0 else 0

        print(f"Direct (mask z_disease) mean_abs_gain: {m_direct['mean_abs_causal_gain']:.4f}")
        print(f"Mediated (mask z_up) mean_abs_gain: {m_mediated['mean_abs_causal_gain']:.4f}")
        print(f"Mediation ratio (mediated / total): {mediation_ratio:.4f}")

    # Plotting
    for i, s in enumerate(cf_results['samples']):
        for d_idx, d in enumerate(s['dims']):
            eps_used = np.array(d['eps_grid'])
            ycf = np.array(d['y_cf'])
            title = f"{args.model_type} sample {i} dim{d['dim']} gain={d['mean_abs_causal_gain']:.3f}"
            out_path = os.path.join(args.out_dir, f"sample_{i:02d}_dim{d['dim']}.png")
            plot_cf_sample(s['y_true'], eps_used, ycf, out_path, title)

    print(f"Done. Results saved to {args.out_dir}")


    # === DIAGNOSTICS - add this block ===
    print("\n=== DIAGNOSTIC SUMMARY ===")
    print(f"Number of samples: {len(cf_results['samples'])}")
    print("First sample's results:", cf_results['samples'][0])
    z_disease_all = np.array([s['z_disease'] for s in cf_results['samples']])  # shape (n_samples, z_dim)
    z_up_all = np.array([s['z_up'] for s in cf_results['samples']])

    print(f"z_disease std per dim: {np.std(z_disease_all, axis=0)}")
    print(f"Mean std(z_disease): {np.mean(np.std(z_disease_all, axis=0)):.4f}")
    print(f"Mean std(z_up): {np.mean(np.std(z_up_all, axis=0)):.4f}")

    # Check actual change in z_disease for the top dim with larger ε
    top_dim = top_dims[0]
    delta_large = 1.0  # try larger perturbation
    changes = []
    for si in range(min(20, len(samples))):
        z_up_base = z_up_all[si].copy()
        z_up_pert = z_up_base.copy()
        z_up_pert[top_dim] += delta_large
        z_up_pert_t = torch.from_numpy(z_up_pert).unsqueeze(0).to(device).float()
        with torch.no_grad():
            zd_base = model.g(torch.from_numpy(z_up_base).unsqueeze(0).to(device).float())
            zd_pert = model.g(z_up_pert_t)
            change = torch.norm(zd_pert - zd_base).item()
            changes.append(change)
    print(f"Avg z_disease change with ε={delta_large} on top dim: {np.mean(changes):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--model_type', type=str, default='factorized', help='factorized | standard')
    parser.add_argument('--tab_dim', type=int, default=64)
    parser.add_argument('--img_ch', type=int, default=3)
    parser.add_argument('--feat_img', type=int, default=512)
    parser.add_argument('--feat_tab', type=int, default=64)
    parser.add_argument('--z_dim', type=int, default=None, help='Embedding dim (should match training)')
    parser.add_argument('--num_sites', type=int, default=4)
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--data_n_samples', type=int, default=2000)
    parser.add_argument('--n_individuals', type=int, default=12)
    parser.add_argument('--upstream_index', type=int, default=None)
    parser.add_argument('--n_eps', type=int, default=25)
    parser.add_argument('--eps_min', type=float, default=-3.0)
    parser.add_argument('--eps_max', type=float, default=3.0)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--out_dir', type=str, default='results/cf')
    parser.add_argument('--mediation_test', action='store_true')
    parser.add_argument('--multi_dim', action='store_true')
    parser.add_argument('--top_k', type=int, default=3)
    args = parser.parse_args()

    main(args)